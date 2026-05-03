"""
Inference Engine for Real-Time Deepfake Detection
==================================================

Provides high-level inference interface with:
- Model loading and management
- Streaming inference support
- Prediction smoothing
- Performance monitoring

Design Philosophy:
-----------------
This engine is designed for production use with emphasis on:
1. Low latency (<400ms per chunk)
2. Memory efficiency
3. Thread safety
4. Graceful error handling
"""

import torch
import time
import threading
from typing import Optional, Dict, Any, Union, List
from pathlib import Path
import numpy as np
import logging
from collections import deque

from .model import DeepfakeDetector
from ..config import settings, get_device

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    Production-ready inference engine for deepfake detection.
    
    Features:
    ---------
    - Lazy model loading (load on first use)
    - Thread-safe inference
    - Prediction smoothing with EMA
    - Performance monitoring
    - Automatic device selection
    
    Usage:
    ------
    ```python
    engine = InferenceEngine()
    
    # Single prediction
    result = engine.predict(audio_chunk)
    print(f"Fake probability: {result['probability']:.2f}")
    
    # Streaming predictions
    for chunk in audio_stream:
        result = engine.predict_streaming(chunk)
        print(f"Smoothed: {result['smoothed_probability']:.2f}")
    ```
    
    Thread Safety:
    -------------
    The engine uses a lock to ensure thread-safe model access.
    Multiple threads can safely call predict() concurrently.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        """Singleton pattern for memory efficiency."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        threshold: Optional[float] = None,
        smoothing_alpha: Optional[float] = None
    ):
        # Skip re-initialization if already initialized
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        self.model_path = model_path
        self.device = device or get_device()
        self.threshold = threshold or settings.model.DETECTION_THRESHOLD
        self.smoothing_alpha = smoothing_alpha or settings.inference.SMOOTHING_ALPHA
        
        # Model (lazy loaded)
        self._model: Optional[DeepfakeDetector] = None
        self._model_lock = threading.Lock()
        
        # Smoothing state
        self._smoothed_prob = 0.5
        self._prediction_history: deque = deque(maxlen=10)
        
        # Performance tracking
        self._inference_times: deque = deque(maxlen=100)
        self._total_predictions = 0
        
        self._initialized = True
        logger.info(f"InferenceEngine initialized (device={self.device})")
    
    @property
    def model(self) -> DeepfakeDetector:
        """Lazy load model on first access."""
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._load_model()
        return self._model
    
    def _load_model(self):
        """
        Load the deepfake detection model.
        
        Priority:
        1. Local pre-trained model from PRETRAINED_MODEL_PATH (if exists)
        2. Custom trained model from model_path (if exists)
        3. HuggingFace pre-trained model (MelodyMachine/Deepfake-audio-detection)
        4. Fresh untrained model (fallback)
        """
        logger.info("Loading deepfake detection model...")
        start_time = time.time()
        
        try:
            # Priority 1: Load from local pre-trained path
            local_model_path = getattr(settings.model, 'PRETRAINED_MODEL_PATH', None)
            if local_model_path and Path(local_model_path).exists():
                from .pretrained import load_pretrained_model
                self._model, self._feature_extractor = load_pretrained_model(
                    model_name=local_model_path,
                    device=self.device
                )
                self._use_pretrained_hf = True
                logger.info(f"Loaded pre-trained model from LOCAL path: {local_model_path}")
            # Priority 2: Load custom trained model if available
            elif self.model_path and Path(self.model_path).exists():
                self._model = DeepfakeDetector.from_pretrained(self.model_path)
                self._use_pretrained_hf = False
                logger.info(f"Loaded custom trained model from: {self.model_path}")
            else:
                # Priority 3: Try loading pre-trained HuggingFace model
                try:
                    from .pretrained import load_pretrained_model
                    self._model, self._feature_extractor = load_pretrained_model(
                        device=self.device
                    )
                    self._use_pretrained_hf = True
                    logger.info("Loaded pre-trained HuggingFace model: MelodyMachine/Deepfake-audio-detection")
                except Exception as hf_error:
                    # Priority 4: Fall back to untrained model
                    logger.warning(f"Could not load HuggingFace model: {hf_error}")
                    self._model = DeepfakeDetector()
                    self._use_pretrained_hf = False
                    logger.warning("Using untrained classifier head (predictions will be random)")
            
            # Move to device and set eval mode
            self._model.to(self.device)
            self._model.eval()
            
            # Warm up the model
            self._warmup()
            
            load_time = time.time() - start_time
            logger.info(f"Model loaded successfully in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _warmup(self):
        """Warm up the model with a dummy inference."""
        logger.info("Warming up model...")
        dummy_audio = torch.randn(1, settings.audio.chunk_samples).to(self.device)
        
        with torch.no_grad():
            _ = self._model(dummy_audio)
        
        logger.info("Model warmup complete")
    
    def predict(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Make a single prediction on an audio chunk.
        
        Args:
            audio: Audio waveform [B, T] or [T] at 16kHz
            threshold: Optional custom threshold
            
        Returns:
            Dictionary containing:
                - probability: Fake probability [0, 1]
                - is_fake: Boolean classification
                - confidence: Prediction confidence [0, 1]
                - label: 'FAKE' or 'REAL'
                - latency_ms: Inference time in milliseconds
        """
        threshold = threshold or self.threshold
        
        # Convert to tensor if needed
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio).float()
        
        # Ensure batch dimension
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        # Run inference with timing
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model(audio)
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Extract results
        probability = outputs['probability'].squeeze().item()
        is_fake = probability > threshold
        confidence = abs(probability - 0.5) * 2
        
        # Update tracking
        self._inference_times.append(latency_ms)
        self._total_predictions += 1
        
        return {
            'probability': probability,
            'is_fake': is_fake,
            'confidence': confidence,
            'label': 'FAKE' if is_fake else 'REAL',
            'threshold': threshold,
            'latency_ms': latency_ms
        }
    
    def predict_streaming(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        threshold: Optional[float] = None,
        reset_smoothing: bool = False
    ) -> Dict[str, Any]:
        """
        Make a prediction with temporal smoothing for streaming.
        
        Uses exponential moving average to smooth predictions
        across consecutive audio chunks.
        
        Args:
            audio: Audio chunk at 16kHz
            threshold: Optional custom threshold
            reset_smoothing: Reset smoothing state
            
        Returns:
            Dictionary containing:
                - probability: Raw probability
                - smoothed_probability: EMA-smoothed probability
                - is_fake: Classification using smoothed prob
                - confidence: Smoothed confidence
                - label: 'FAKE' or 'REAL'
        """
        if reset_smoothing:
            self.reset_smoothing()
        
        # Get raw prediction
        result = self.predict(audio, threshold)
        
        # Apply exponential moving average
        alpha = self.smoothing_alpha
        self._smoothed_prob = alpha * result['probability'] + (1 - alpha) * self._smoothed_prob
        
        # Store in history
        self._prediction_history.append(result['probability'])
        
        # Compute smoothed classification
        threshold = threshold or self.threshold
        smoothed_is_fake = self._smoothed_prob > threshold
        smoothed_confidence = abs(self._smoothed_prob - 0.5) * 2
        
        return {
            'probability': result['probability'],
            'smoothed_probability': self._smoothed_prob,
            'is_fake': smoothed_is_fake,
            'confidence': smoothed_confidence,
            'label': 'FAKE' if smoothed_is_fake else 'REAL',
            'threshold': threshold,
            'latency_ms': result['latency_ms'],
            'history': list(self._prediction_history)
        }
    
    def predict_batch(
        self,
        audio_batch: List[Union[torch.Tensor, np.ndarray]],
        threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Make predictions on a batch of audio samples.
        
        Args:
            audio_batch: List of audio waveforms
            threshold: Optional custom threshold
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for audio in audio_batch:
            result = self.predict(audio, threshold)
            results.append(result)
        return results
    
    def reset_smoothing(self):
        """Reset the smoothing state for new streaming session."""
        self._smoothed_prob = 0.5
        self._prediction_history.clear()
        logger.debug("Smoothing state reset")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get inference statistics.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self._inference_times:
            return {
                'total_predictions': 0,
                'avg_latency_ms': 0,
                'min_latency_ms': 0,
                'max_latency_ms': 0
            }
        
        latencies = list(self._inference_times)
        
        return {
            'total_predictions': self._total_predictions,
            'avg_latency_ms': np.mean(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'p95_latency_ms': np.percentile(latencies, 95),
            'device': self.device,
            'model_loaded': self._model is not None
        }
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
    
    def unload_model(self):
        """Unload model to free memory."""
        with self._model_lock:
            if self._model is not None:
                del self._model
                self._model = None
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                logger.info("Model unloaded")


class StreamingSession:
    """
    Manages a streaming inference session.
    
    Handles:
    - Session state management
    - Audio buffering
    - Continuous prediction with smoothing
    - Session metrics
    """
    
    def __init__(
        self,
        engine: InferenceEngine,
        session_id: str,
        smoothing_alpha: float = 0.7
    ):
        self.engine = engine
        self.session_id = session_id
        self.smoothing_alpha = smoothing_alpha
        
        self.start_time = time.time()
        self.chunk_count = 0
        self.predictions: List[Dict[str, Any]] = []
        
        # Reset engine smoothing for new session
        self.engine.reset_smoothing()
        
        logger.info(f"Streaming session started: {session_id}")
    
    def process_chunk(self, audio: Union[torch.Tensor, np.ndarray]) -> Dict[str, Any]:
        """
        Process an audio chunk.
        
        Args:
            audio: Audio chunk at 16kHz
            
        Returns:
            Prediction result
        """
        result = self.engine.predict_streaming(audio)
        result['session_id'] = self.session_id
        result['chunk_number'] = self.chunk_count
        result['session_duration'] = time.time() - self.start_time
        
        self.predictions.append(result)
        self.chunk_count += 1
        
        return result
    
    def get_summary(self) -> Dict[str, Any]:
        """Get session summary statistics."""
        if not self.predictions:
            return {'session_id': self.session_id, 'chunks_processed': 0}
        
        probabilities = [p['probability'] for p in self.predictions]
        
        return {
            'session_id': self.session_id,
            'duration_seconds': time.time() - self.start_time,
            'chunks_processed': self.chunk_count,
            'avg_probability': np.mean(probabilities),
            'max_probability': np.max(probabilities),
            'min_probability': np.min(probabilities),
            'final_label': self.predictions[-1]['label'] if self.predictions else None,
            'avg_latency_ms': np.mean([p['latency_ms'] for p in self.predictions])
        }
    
    def close(self):
        """Close the session."""
        summary = self.get_summary()
        logger.info(f"Streaming session closed: {self.session_id}")
        logger.info(f"  Duration: {summary['duration_seconds']:.1f}s")
        logger.info(f"  Chunks: {summary['chunks_processed']}")
        logger.info(f"  Final: {summary.get('final_label', 'N/A')}")
        return summary
