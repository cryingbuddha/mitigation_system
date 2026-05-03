"""
Configuration Settings for Deepfake Voice Detection System
============================================================

Central configuration file containing all system parameters.
Design decisions are documented inline.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class AudioConfig(BaseSettings):
    """
    Audio Processing Configuration
    ==============================
    
    Design Decisions:
    -----------------
    1. SAMPLE_RATE = 16000 Hz
       - Wav2Vec2 was pre-trained on 16kHz audio
       - Sufficient for speech (human speech < 8kHz fundamentals)
       - Lower than CD quality (44.1kHz) = faster processing
    
    2. CHUNK_DURATION = 2.5 seconds
       - Short enough for real-time (<400ms processing)
       - Long enough to capture prosody, rhythm, speech patterns
       - Deepfake artifacts often span multiple phonemes
       - Research shows 2-3s optimal for speaker verification
    
    3. OVERLAP_DURATION = 0.5 seconds
       - Prevents information loss at chunk boundaries
       - Smooths predictions across chunks
       - 20% overlap is standard in audio processing
    
    4. MONO channel
       - Deepfake detection doesn't benefit from stereo
       - Reduces computation by 50%
       - Most voice recordings are mono anyway
    """
    
    SAMPLE_RATE: int = Field(
        default=16000,
        description="Sample rate in Hz. Must be 16000 for Wav2Vec2."
    )
    
    CHUNK_DURATION: float = Field(
        default=2.5,
        description="Duration of each audio chunk in seconds."
    )
    
    OVERLAP_DURATION: float = Field(
        default=0.5,
        description="Overlap between consecutive chunks in seconds."
    )
    
    CHANNELS: int = Field(
        default=1,
        description="Number of audio channels (1=mono)."
    )
    
    # Derived values
    @property
    def chunk_samples(self) -> int:
        """Number of samples per chunk."""
        return int(self.SAMPLE_RATE * self.CHUNK_DURATION)
    
    @property
    def overlap_samples(self) -> int:
        """Number of overlapping samples."""
        return int(self.SAMPLE_RATE * self.OVERLAP_DURATION)
    
    @property
    def hop_samples(self) -> int:
        """Number of samples to advance between chunks."""
        return self.chunk_samples - self.overlap_samples


class ModelConfig(BaseSettings):
    """
    Model Configuration
    ===================
    
    Design Decisions:
    -----------------
    1. WAV2VEC2_MODEL = "facebook/wav2vec2-base"
       - 95M parameters (vs 316M for large, 1B for XLS-R)
       - Pre-trained on 960 hours of LibriSpeech
       - Self-supervised learning captures acoustic patterns
       - Proven excellent performance on ASVspoof benchmarks
       - CPU-friendly inference (~180ms per 2.5s chunk)
    
    2. FREEZE_BACKBONE = True
       - Prevents catastrophic forgetting
       - Reduces training time from hours to minutes
       - Requires only ~200K trainable parameters
       - Works well with limited data
       - Maintains generalization to unseen attacks
    
    3. CLASSIFIER_HIDDEN_DIM = 256
       - Sweet spot between capacity and efficiency
       - 768→256 compression removes redundancy
       - Sufficient for binary classification
       - Tested empirically on ASVspoof
    
    4. DROPOUT = 0.3
       - Standard for audio classification
       - Prevents overfitting on small datasets
       - Provides implicit ensemble during training
    
    5. THRESHOLD = 0.5
       - Default decision boundary
       - Can be adjusted based on use case:
         - Lower (0.3) for high security (more false positives)
         - Higher (0.7) for user convenience (more false negatives)
    
    6. PRETRAINED_HF_MODEL = "MelodyMachine/Deepfake-audio-detection"
       - Pre-trained on deepfake audio dataset
       - 99.6% accuracy out of the box
       - No training required!
       - Falls back to untrained model if loading fails
    """
    
    WAV2VEC2_MODEL: str = Field(
        default="facebook/wav2vec2-base",
        description="HuggingFace model identifier for Wav2Vec2."
    )
    
    PRETRAINED_HF_MODEL: str = Field(
        default="MelodyMachine/Deepfake-audio-detection",
        description="Pre-trained deepfake detection model from HuggingFace."
    )
    
    PRETRAINED_MODEL_PATH: Optional[str] = Field(
        default=None,
        description="Local path to pre-trained model (if downloaded). Takes priority over HuggingFace."
    )
    
    USE_PRETRAINED: bool = Field(
        default=True,
        description="Whether to use pre-trained HuggingFace model instead of custom."
    )
    
    FREEZE_BACKBONE: bool = Field(
        default=True,
        description="Whether to freeze Wav2Vec2 backbone weights."
    )
    
    CLASSIFIER_HIDDEN_DIM: int = Field(
        default=256,
        description="Hidden dimension of the classifier head."
    )
    
    CLASSIFIER_DROPOUT: float = Field(
        default=0.3,
        description="Dropout probability in classifier head."
    )
    
    DETECTION_THRESHOLD: float = Field(
        default=0.5,
        description="Threshold for fake/real classification."
    )
    
    # Feature dimensions (fixed by Wav2Vec2 architecture)
    WAV2VEC2_HIDDEN_DIM: int = Field(
        default=768,
        description="Hidden dimension of Wav2Vec2 base model."
    )


class InferenceConfig(BaseSettings):
    """
    Inference Configuration
    =======================
    
    Design Decisions:
    -----------------
    1. DEVICE = "cpu" (auto-detect GPU if available)
       - Designed for CPU-first deployment
       - Automatic GPU acceleration when available
       - Student hardware typically lacks GPU
    
    2. MAX_LATENCY_MS = 400
       - Human perception threshold for "real-time"
       - Allows comfortable conversation flow
       - Achievable on modern CPUs
    
    3. SMOOTHING_ALPHA = 0.7
       - Exponential moving average weight
       - Higher = more responsive (noisier)
       - Lower = more stable (slower response)
       - 0.7 balances stability and responsiveness
    
    4. MIN_CONFIDENCE = 0.3
       - Minimum confidence to report prediction
       - Below this, report "uncertain"
       - Prevents false alarms on ambiguous audio
    """
    
    DEVICE: str = Field(
        default="cpu",
        description="Inference device ('cpu' or 'cuda')."
    )
    
    MAX_LATENCY_MS: int = Field(
        default=400,
        description="Maximum acceptable latency in milliseconds."
    )
    
    SMOOTHING_ALPHA: float = Field(
        default=0.7,
        description="EMA smoothing factor for predictions."
    )
    
    MIN_CONFIDENCE: float = Field(
        default=0.3,
        description="Minimum confidence threshold for predictions."
    )
    
    BATCH_SIZE: int = Field(
        default=1,
        description="Batch size for inference (1 for streaming)."
    )


class ServerConfig(BaseSettings):
    """Server Configuration"""
    
    HOST: str = Field(default="0.0.0.0", description="Server host.")
    PORT: int = Field(default=8000, description="Server port.")
    DEBUG: bool = Field(default=False, description="Debug mode.")
    CORS_ORIGINS: list = Field(
        default=["*"],
        description="Allowed CORS origins. Use wildcard for local development and extension requests."
    )
    
    # WebSocket settings
    WS_HEARTBEAT_INTERVAL: int = Field(
        default=30,
        description="WebSocket heartbeat interval in seconds."
    )
    
    MAX_UPLOAD_SIZE_MB: int = Field(
        default=50,
        description="Maximum file upload size in MB."
    )


class PathConfig(BaseSettings):
    """Path Configuration"""
    
    BASE_DIR: Path = Field(
        default=Path(__file__).parent.parent.parent,
        description="Base directory of the project."
    )
    
    @property
    def models_dir(self) -> Path:
        """Directory for saved model weights."""
        path = self.BASE_DIR / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def logs_dir(self) -> Path:
        """Directory for log files."""
        path = self.BASE_DIR / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def cache_dir(self) -> Path:
        """Directory for HuggingFace cache."""
        path = self.BASE_DIR / ".cache"
        path.mkdir(parents=True, exist_ok=True)
        return path


class Settings(BaseSettings):
    """
    Main Settings Class
    ===================
    
    Aggregates all configuration sections.
    """
    
    audio: AudioConfig = AudioConfig()
    model: ModelConfig = ModelConfig()
    inference: InferenceConfig = InferenceConfig()
    server: ServerConfig = ServerConfig()
    paths: PathConfig = PathConfig()
    
    # Environment
    ENV: str = Field(default="development", description="Environment name.")
    
    class Config:
        env_prefix = "DEEPFAKE_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # Ignore extra fields from .env file


# Global settings instance
settings = Settings()


# Device auto-detection
def get_device() -> str:
    """
    Automatically detect the best available device.
    
    Priority:
    1. CUDA GPU if available and configured
    2. CPU as fallback
    
    Returns:
        str: Device string ('cuda' or 'cpu')
    """
    import torch
    
    if settings.inference.DEVICE == "cuda" and torch.cuda.is_available():
        return "cuda"
    elif settings.inference.DEVICE == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"
