"""
Pre-trained Model Loader for Deepfake Detection
=================================================

This module provides integration with pre-trained models from HuggingFace Hub.

Supported Models:
----------------
1. MelodyMachine/Deepfake-audio-detection (RECOMMENDED)
   - Base: facebook/wav2vec2-base
   - Accuracy: 99.6%
   - Input: 16kHz mono audio
   
2. Hemgg/Deepfake-audio-detection
   - Base: facebook/wav2vec2-base  
   - Accuracy: 95.5%
   
3. Custom trained model from ./models/deepfake_detector.pt

Usage:
------
```python
from app.ml.pretrained import load_pretrained_model

# Load the best available model
model, processor = load_pretrained_model()

# Use for inference
result = model(audio_input)
```
"""

import torch
import torch.nn as nn
from transformers import (
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2FeatureExtractor,
    pipeline
)
from typing import Tuple, Optional, Dict, Any, Union
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Pre-trained models ranked by quality
PRETRAINED_MODELS = [
    {
        "name": "MelodyMachine/Deepfake-audio-detection",
        "accuracy": 0.996,
        "description": "Best performing model, wav2vec2-base fine-tuned"
    },
    {
        "name": "Hemgg/Deepfake-audio-detection", 
        "accuracy": 0.955,
        "description": "Good baseline model, wav2vec2-base fine-tuned"
    },
]


class PretrainedDeepfakeDetector(nn.Module):
    """
    Wrapper for HuggingFace pre-trained deepfake detection models.
    
    This wrapper provides a consistent interface that matches our
    custom DeepfakeDetector, allowing seamless integration.
    """
    
    def __init__(
        self,
        model_name_or_path: str = "MelodyMachine/Deepfake-audio-detection",
        device: str = "cpu"
    ):
        super().__init__()
        
        self.model_name = model_name_or_path
        self.device_str = device
        
        # Check if it's a local path or HuggingFace model name
        local_path = Path(model_name_or_path)
        is_local = local_path.exists() and local_path.is_dir()
        
        if is_local:
            logger.info(f"Loading pre-trained model from LOCAL path: {model_name_or_path}")
        else:
            logger.info(f"Loading pre-trained model from HuggingFace: {model_name_or_path}")
        
        # Load model and feature extractor
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name_or_path)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name_or_path)
        
        # Get label mapping
        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        
        # Determine which label is "fake/spoof"
        self._setup_label_mapping()
        
        logger.info(f"Model loaded successfully. Labels: {self.id2label}")
    
    def _setup_label_mapping(self):
        """
        Figure out which label corresponds to fake/spoof.
        Different models may use different label conventions.
        """
        # Common patterns for "fake" label
        fake_patterns = ["fake", "spoof", "synthetic", "1", "deepfake"]
        real_patterns = ["real", "bonafide", "genuine", "0", "human"]
        
        self.fake_label_id = None
        self.real_label_id = None
        
        for label_id, label_name in self.id2label.items():
            label_lower = str(label_name).lower()
            
            if any(p in label_lower for p in fake_patterns):
                self.fake_label_id = int(label_id)
            elif any(p in label_lower for p in real_patterns):
                self.real_label_id = int(label_id)
        
        # Default fallback: assume label 1 is fake, 0 is real
        if self.fake_label_id is None:
            self.fake_label_id = 1
        if self.real_label_id is None:
            self.real_label_id = 0
            
        logger.info(f"Label mapping - Fake: {self.fake_label_id}, Real: {self.real_label_id}")
    
    def preprocess(self, audio: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Preprocess audio for the model.
        
        Args:
            audio: Raw audio waveform at 16kHz
            
        Returns:
            Preprocessed tensor ready for model input
        """
        if isinstance(audio, torch.Tensor):
            audio = audio.numpy()
        
        # Ensure 1D
        if audio.ndim > 1:
            audio = audio.squeeze()
        
        # Use HuggingFace feature extractor
        inputs = self.feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        
        return inputs.input_values
    
    def forward(
        self, 
        audio: Union[torch.Tensor, np.ndarray],
        return_dict: bool = True
    ) -> Dict[str, Any]:
        """
        Run inference on audio.
        
        Args:
            audio: Audio tensor [B, T] or [T] at 16kHz
            return_dict: Whether to return dict (always True for compatibility)
            
        Returns:
            Dictionary with probability, label, logits
        """
        # Handle numpy input
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio).float()
        
        # Ensure correct shape
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(next(self.parameters()).device)
        
        # Get model outputs
        with torch.no_grad():
            outputs = self.model(audio)
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        
        # Get fake probability
        fake_prob = probs[:, self.fake_label_id]
        
        # Get predictions
        predictions = torch.argmax(logits, dim=-1)
        is_fake = predictions == self.fake_label_id
        
        # Confidence is distance from 0.5
        confidence = torch.abs(fake_prob - 0.5) * 2
        
        return {
            "probability": fake_prob,
            "is_fake": is_fake,
            "confidence": confidence,
            "logits": logits,
            "label": "spoof" if is_fake[0].item() else "bonafide"
        }
    
    def to(self, device):
        """Move model to device."""
        self.model = self.model.to(device)
        self.device_str = str(device)
        return self


def load_pretrained_model(
    model_name: Optional[str] = None,
    device: str = "cpu",
    fallback_to_custom: bool = True,
    custom_model_path: Optional[str] = None
) -> Tuple[PretrainedDeepfakeDetector, Wav2Vec2FeatureExtractor]:
    """
    Load the best available pre-trained model.
    
    Args:
        model_name: Specific HuggingFace model name. If None, uses best available.
        device: Device to load model on ("cpu" or "cuda")
        fallback_to_custom: If True, falls back to custom model if HF fails
        custom_model_path: Path to custom model checkpoint
        
    Returns:
        Tuple of (model, feature_extractor)
    """
    
    # Try loading specified model
    if model_name:
        try:
            model = PretrainedDeepfakeDetector(model_name, device)
            model.to(device)
            model.eval()
            return model, model.feature_extractor
        except Exception as e:
            logger.warning(f"Failed to load {model_name}: {e}")
    
    # Try loading from ranked list
    for model_info in PRETRAINED_MODELS:
        try:
            logger.info(f"Trying model: {model_info['name']} (accuracy: {model_info['accuracy']:.1%})")
            model = PretrainedDeepfakeDetector(model_info["name"], device)
            model.to(device)
            model.eval()
            logger.info(f"Successfully loaded: {model_info['name']}")
            return model, model.feature_extractor
        except Exception as e:
            logger.warning(f"Failed to load {model_info['name']}: {e}")
            continue
    
    # Fallback to custom model if available
    if fallback_to_custom and custom_model_path:
        from .model import DeepfakeDetector
        if Path(custom_model_path).exists():
            logger.info(f"Loading custom model from {custom_model_path}")
            model = DeepfakeDetector.from_pretrained(custom_model_path)
            model.to(device)
            model.eval()
            # Create a simple feature extractor
            from .feature_extractor import FeatureExtractor
            return model, FeatureExtractor()
    
    raise RuntimeError("Failed to load any deepfake detection model")


def create_inference_pipeline(
    model_name: str = "MelodyMachine/Deepfake-audio-detection",
    device: int = -1  # -1 for CPU, 0+ for GPU
) -> Any:
    """
    Create a simple inference pipeline using HuggingFace.
    
    This is the simplest way to use the model - just pass audio!
    
    Args:
        model_name: HuggingFace model identifier
        device: Device index (-1 for CPU)
        
    Returns:
        HuggingFace pipeline for audio classification
        
    Usage:
        pipe = create_inference_pipeline()
        result = pipe("audio.wav")
        # result = [{'label': 'fake', 'score': 0.95}, ...]
    """
    return pipeline(
        "audio-classification",
        model=model_name,
        device=device
    )


# Quick test function
def test_pretrained_model():
    """Test the pretrained model with dummy audio."""
    print("Testing pretrained deepfake detection model...")
    
    # Load model
    model, processor = load_pretrained_model(device="cpu")
    
    # Create dummy audio (2.5 seconds at 16kHz)
    dummy_audio = np.random.randn(40000).astype(np.float32)
    
    # Run inference
    result = model(dummy_audio)
    
    print(f"Fake probability: {result['probability'].item():.4f}")
    print(f"Label: {result['label']}")
    print(f"Confidence: {result['confidence'].item():.4f}")
    
    print("✓ Model test passed!")
    return result


if __name__ == "__main__":
    test_pretrained_model()
