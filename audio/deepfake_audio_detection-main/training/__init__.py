"""
Training Module for Deepfake Voice Detection
=============================================

Components:
- dataset: ASVspoof 2019 LA dataset loader
- train: Training script for classifier head
- evaluate: Evaluation metrics (EER, ROC, DET curves)

Usage:
    python train.py --data_dir /path/to/ASVspoof2019 --output_dir ./checkpoints
"""

from .dataset import ASVspoofDataset, AudioTransforms
from .evaluate import compute_metrics, compute_eer, compute_min_dcf
from .train import Trainer

__all__ = [
    'ASVspoofDataset',
    'AudioTransforms', 
    'compute_metrics',
    'compute_eer',
    'compute_min_dcf',
    'Trainer'
]
