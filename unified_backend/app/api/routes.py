"""
REST API Routes
===============

Provides HTTP endpoints for:
- Audio file upload and detection
- Model status and health checks
- Configuration management
- Batch processing

All endpoints follow REST best practices and return JSON responses.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import tempfile
import os
import time
import uuid
import logging

from ..ml.inference import InferenceEngine
from ..core.audio_processor import AudioProcessor
from ..core.audio_chunker import AudioChunker
from ..core.decision_engine import DecisionEngine
from ..config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["detection"])


# ========================
# Request/Response Models
# ========================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    model_loaded: bool
    device: str
    version: str


class DetectionResult(BaseModel):
    """Single detection result."""
    is_fake: bool
    probability: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: str
    latency_ms: float


class ChunkResult(BaseModel):
    """Result for a single audio chunk."""
    chunk_index: int
    start_time: float
    end_time: float
    probability: float
    label: str


class FileDetectionResponse(BaseModel):
    """Response for file-based detection."""
    request_id: str
    filename: str
    duration_seconds: float
    
    # Overall result
    final_prediction: str
    final_probability: float
    final_confidence: float
    
    # Chunk-level results
    chunk_count: int
    chunks: List[ChunkResult]
    
    # Processing info
    processing_time_ms: float
    model_device: str


class ConfigResponse(BaseModel):
    """Configuration response."""
    audio: Dict[str, Any]
    model: Dict[str, Any]
    inference: Dict[str, Any]


class StatsResponse(BaseModel):
    """Inference statistics response."""
    total_predictions: int
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p95_latency_ms: Optional[float]
    device: str
    model_loaded: bool


# ========================
# Endpoints
# ========================

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns the current status of the API and model.
    Use this to verify the service is running and the model is loaded.
    """
    try:
        engine = InferenceEngine()
        
        return HealthResponse(
            status="healthy",
            model_loaded=engine.is_model_loaded(),
            device=engine.device,
            version="1.0.0"
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            device="unknown",
            version="1.0.0"
        )


@router.get("/config", response_model=ConfigResponse)
async def get_config():
    """
    Get current configuration.
    
    Returns all configuration parameters for audio processing,
    model settings, and inference options.
    """
    return ConfigResponse(
        audio={
            "sample_rate": settings.audio.SAMPLE_RATE,
            "chunk_duration": settings.audio.CHUNK_DURATION,
            "overlap_duration": settings.audio.OVERLAP_DURATION,
            "chunk_samples": settings.audio.chunk_samples,
        },
        model={
            "wav2vec2_model": settings.model.WAV2VEC2_MODEL,
            "freeze_backbone": settings.model.FREEZE_BACKBONE,
            "classifier_hidden_dim": settings.model.CLASSIFIER_HIDDEN_DIM,
            "detection_threshold": settings.model.DETECTION_THRESHOLD,
        },
        inference={
            "device": settings.inference.DEVICE,
            "max_latency_ms": settings.inference.MAX_LATENCY_MS,
            "smoothing_alpha": settings.inference.SMOOTHING_ALPHA,
        }
    )


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get inference statistics.
    
    Returns performance metrics including latency statistics
    and prediction counts.
    """
    engine = InferenceEngine()
    stats = engine.get_stats()
    
    return StatsResponse(**stats)


@router.post("/detect", response_model=FileDetectionResponse)
async def detect_audio_file(
    file: UploadFile = File(..., description="Audio file (WAV, MP3, FLAC, OGG)"),
    threshold: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Custom detection threshold (0-1)"
    )
):
    """
    Detect deepfake in uploaded audio file.
    
    Processes the entire audio file in overlapping chunks and returns
    both chunk-level and aggregate predictions.
    
    Supported formats: WAV, MP3, FLAC, OGG
    Maximum file size: 50MB
    Maximum duration: 5 minutes
    
    The response includes:
    - Overall prediction (REAL/FAKE) with confidence
    - Chunk-by-chunk predictions with timestamps
    - Processing time and device info
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    
    logger.info(f"[{request_id}] Processing file: {file.filename}")
    
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    allowed_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    ext = os.path.splitext(file.filename)[1].lower()
    
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed: {allowed_extensions}"
        )
    
    # Save to temp file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = await file.read()
            
            # Check file size
            if len(content) > settings.server.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Maximum: {settings.server.MAX_UPLOAD_SIZE_MB}MB"
                )
            
            tmp.write(content)
            tmp_path = tmp.name
        
        # Process audio
        processor = AudioProcessor()
        audio = processor.load_file(tmp_path)
        
        # Validate audio
        is_valid, error_msg = processor.validate_audio(audio)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Calculate duration
        duration = len(audio) / settings.audio.SAMPLE_RATE
        
        # Check duration limit (5 minutes)
        if duration > 300:
            raise HTTPException(
                status_code=400,
                detail="Audio too long. Maximum duration: 5 minutes"
            )
        
        logger.info(f"[{request_id}] Audio loaded: {duration:.2f}s")
        
        # Chunk audio
        chunker = AudioChunker()
        chunks = list(chunker.chunk_audio(audio))
        timestamps = chunker.get_chunk_timestamps(len(audio))
        
        logger.info(f"[{request_id}] Split into {len(chunks)} chunks")
        
        # Run inference
        engine = InferenceEngine()
        decision_engine = DecisionEngine(threshold=threshold)
        
        chunk_results = []
        
        for i, (chunk, (start_ts, end_ts)) in enumerate(zip(chunks, timestamps)):
            # Predict
            result = engine.predict(chunk, threshold=threshold)
            
            # Update decision engine
            decision = decision_engine.process(result['probability'])
            
            chunk_results.append(ChunkResult(
                chunk_index=i,
                start_time=start_ts,
                end_time=end_ts,
                probability=result['probability'],
                label=result['label']
            ))
        
        # Get final decision
        summary = decision_engine.get_summary()
        
        processing_time = (time.time() - start_time) * 1000
        
        logger.info(
            f"[{request_id}] Complete: {summary['final_state']} "
            f"({summary['final_probability']:.2f}) in {processing_time:.0f}ms"
        )
        
        return FileDetectionResponse(
            request_id=request_id,
            filename=file.filename,
            duration_seconds=duration,
            final_prediction=summary['final_state'],
            final_probability=summary['final_probability'],
            final_confidence=2 * abs(summary['final_probability'] - 0.5),
            chunk_count=len(chunks),
            chunks=chunk_results,
            processing_time_ms=processing_time,
            model_device=engine.device
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Error processing file: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp file
        if 'tmp_path' in locals():
            try:
                os.unlink(tmp_path)
            except:
                pass


@router.post("/detect/quick", response_model=DetectionResult)
async def quick_detect(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0)
):
    """
    Quick detection for short audio clips.
    
    Processes the audio as a single chunk (up to 3 seconds).
    For longer audio, use the /detect endpoint.
    
    Maximum duration: 5 seconds
    """
    request_id = str(uuid.uuid4())[:8]
    
    try:
        # Read and process audio
        content = await file.read()
        
        processor = AudioProcessor()
        audio = processor.process_bytes(content, format='wav')
        
        # Check duration
        duration = len(audio) / settings.audio.SAMPLE_RATE
        if duration > 5:
            raise HTTPException(
                status_code=400,
                detail="Audio too long for quick detection. Maximum: 5 seconds"
            )
        
        # Run inference
        engine = InferenceEngine()
        result = engine.predict(audio, threshold=threshold)
        
        return DetectionResult(
            is_fake=result['is_fake'],
            probability=result['probability'],
            confidence=result['confidence'],
            label=result['label'],
            latency_ms=result['latency_ms']
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Quick detect error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/warmup")
async def warmup_model():
    """
    Warm up the model.
    
    Loads the model and runs a dummy inference to ensure
    it's ready for low-latency predictions.
    
    Call this on startup to avoid cold start latency.
    """
    try:
        engine = InferenceEngine()
        
        # Force model load if not already loaded
        _ = engine.model
        
        return {
            "status": "ready",
            "model_loaded": True,
            "device": engine.device
        }
        
    except Exception as e:
        logger.error(f"Warmup failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/cache")
async def clear_cache():
    """
    Clear model cache and free memory.
    
    Use this to release GPU/CPU memory when not actively
    processing requests.
    """
    try:
        engine = InferenceEngine()
        engine.unload_model()
        
        return {"status": "cleared", "model_loaded": False}
        
    except Exception as e:
        logger.error(f"Cache clear failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
