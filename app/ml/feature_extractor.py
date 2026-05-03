"""
Wav2Vec2 Feature Extractor Wrapper
===================================

Provides a clean interface for extracting features from audio
using the frozen Wav2Vec2 backbone.

This module handles:
- Model loading and caching
- Audio preprocessing for Wav2Vec2
- Efficient batch processing
- Memory-efficient inference
"""

import torch
import torch.nn as nn
from typing import Optional, Union, List
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import numpy as np
import logging

from ..config import settings, get_device

logger = logging.getLogger(__name__)


class Wav2Vec2FeatureExtractor(nn.Module):
    """
    Feature extractor using frozen Wav2Vec2 backbone.
    
    This class provides an efficient interface for extracting
    acoustic features from audio waveforms.
    
    Features:
    ---------
    - Automatic model downloading and caching
    - CPU/GPU device management
    - Batch processing support
    - Memory-efficient inference (no gradient computation)
    
    Usage:
    ------
    ```python
    extractor = Wav2Vec2FeatureExtractor()
    
    # Extract features from audio
    audio = torch.randn(1, 16000 * 3)  # 3 seconds
    features = extractor(audio)  # [1, T, 768]
    
    # Get pooled features
    pooled = extractor.extract_pooled(audio)  # [1, 768]
    ```
    
    Memory:
    -------
    - Model size: ~360MB
    - Runtime memory: ~500MB for typical chunk sizes
    """
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        use_fp16: bool = False
    ):
        super().__init__()
        
        self.model_name = model_name or settings.model.WAV2VEC2_MODEL
        self.device = device or get_device()
        self.use_fp16 = use_fp16 and self.device == 'cuda'
        
        logger.info(f"Initializing Wav2Vec2FeatureExtractor")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  FP16: {self.use_fp16}")
        
        # Load model
        self.model = Wav2Vec2Model.from_pretrained(
            self.model_name,
            cache_dir=str(settings.paths.cache_dir)
        )
        
        # Load processor for proper input handling
        self.processor = Wav2Vec2Processor.from_pretrained(
            self.model_name,
            cache_dir=str(settings.paths.cache_dir)
        )
        
        # Freeze all parameters
        self._freeze()
        
        # Move to device
        self.model.to(self.device)
        
        # Convert to FP16 if specified
        if self.use_fp16:
            self.model.half()
        
        # Set to eval mode
        self.model.eval()
        
        # Store config
        self.hidden_size = self.model.config.hidden_size
        self.sample_rate = 16000
        
        logger.info(f"  Hidden size: {self.hidden_size}")
        logger.info(f"  Sample rate: {self.sample_rate}")
    
    def _freeze(self):
        """Freeze all model parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def forward(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        attention_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False
    ) -> torch.Tensor:
        """
        Extract features from audio.
        
        Args:
            audio: Audio waveform [B, T] or [T] at 16kHz
            attention_mask: Optional mask for padded sequences
            return_all_layers: Return all transformer layers
            
        Returns:
            features: Frame-level embeddings [B, T', 768]
                     or list of [B, T', 768] if return_all_layers
        """
        # Convert numpy to tensor if needed
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio).float()
        
        # Ensure batch dimension
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        if self.use_fp16:
            audio = audio.half()
        
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Forward pass
        outputs = self.model(
            input_values=audio,
            attention_mask=attention_mask,
            output_hidden_states=return_all_layers,
            return_dict=True
        )
        
        if return_all_layers:
            return outputs.hidden_states
        
        return outputs.last_hidden_state
    
    @torch.no_grad()
    def extract_pooled(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        pooling: str = 'mean'
    ) -> torch.Tensor:
        """
        Extract pooled features from audio.
        
        Args:
            audio: Audio waveform [B, T] or [T]
            pooling: Pooling method ('mean', 'max', 'first', 'last')
            
        Returns:
            features: Pooled embeddings [B, 768]
        """
        frame_features = self.forward(audio)
        
        if pooling == 'mean':
            return frame_features.mean(dim=1)
        elif pooling == 'max':
            return frame_features.max(dim=1)[0]
        elif pooling == 'first':
            return frame_features[:, 0, :]
        elif pooling == 'last':
            return frame_features[:, -1, :]
        else:
            raise ValueError(f"Unknown pooling method: {pooling}")
    
    def preprocess(
        self,
        audio: Union[np.ndarray, List[np.ndarray]],
        sampling_rate: int = 16000
    ) -> torch.Tensor:
        """
        Preprocess audio using Wav2Vec2 processor.
        
        Args:
            audio: Audio waveform(s)
            sampling_rate: Input sample rate
            
        Returns:
            Preprocessed audio tensor
        """
        processed = self.processor(
            audio,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True
        )
        
        return processed.input_values
    
    def get_output_length(self, input_length: int) -> int:
        """
        Calculate output sequence length for given input length.
        
        Wav2Vec2 CNN feature extractor downsamples by factor of ~320.
        
        Args:
            input_length: Number of input audio samples
            
        Returns:
            Number of output frames
        """
        # Wav2Vec2 base uses 7 conv layers with specific strides
        # Total downsample factor is approximately 320
        return input_length // 320
    
    def get_receptive_field(self) -> int:
        """
        Get receptive field of the CNN feature extractor.
        
        Returns:
            Receptive field in samples (~400 samples = 25ms at 16kHz)
        """
        # Approximate receptive field for wav2vec2-base
        return 400


class CachedFeatureExtractor:
    """
    Feature extractor with caching for repeated inference.
    
    Useful when processing the same audio multiple times
    (e.g., during development or debugging).
    """
    
    def __init__(self, extractor: Wav2Vec2FeatureExtractor, max_cache_size: int = 100):
        self.extractor = extractor
        self.cache = {}
        self.max_cache_size = max_cache_size
    
    def _hash_audio(self, audio: torch.Tensor) -> str:
        """Create a hash of the audio tensor."""
        return str(hash(audio.numpy().tobytes()))
    
    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract features with caching."""
        key = self._hash_audio(audio)
        
        if key in self.cache:
            return self.cache[key]
        
        features = self.extractor(audio)
        
        # Add to cache, removing oldest if full
        if len(self.cache) >= self.max_cache_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[key] = features
        return features
    
    def clear_cache(self):
        """Clear the feature cache."""
        self.cache.clear()
