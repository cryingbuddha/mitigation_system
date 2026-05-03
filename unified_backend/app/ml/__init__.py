"""
Machine Learning Module
=======================

Contains the deepfake detection model architecture and inference engine.

Supports both:
1. Custom trained models (from ./models/deepfake_detector.pt)
2. Pre-trained HuggingFace models (MelodyMachine/Deepfake-audio-detection)
"""

from .model import DeepfakeDetector, ClassifierHead
from .inference import InferenceEngine
from .feature_extractor import Wav2Vec2FeatureExtractor
from .pretrained import (
    PretrainedDeepfakeDetector,
    load_pretrained_model,
    create_inference_pipeline
)

__all__ = [
    "DeepfakeDetector",
    "ClassifierHead", 
    "InferenceEngine",
    "Wav2Vec2FeatureExtractor",
    "PretrainedDeepfakeDetector",
    "load_pretrained_model",
    "create_inference_pipeline"
]
