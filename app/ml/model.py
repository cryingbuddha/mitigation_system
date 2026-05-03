"""
Deepfake Detection Model Architecture
======================================

This module defines the complete model architecture for deepfake voice detection.

Architecture Overview:
---------------------
┌─────────────────────────────────────────────────────────────────┐
│                    DeepfakeDetector                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │           Wav2Vec2FeatureExtractor (FROZEN)               │  │
│  │  • facebook/wav2vec2-base                                 │  │
│  │  • 95M parameters (all frozen)                            │  │
│  │  • Input: Raw audio waveform [B, T]                       │  │
│  │  • Output: Frame embeddings [B, T', 768]                  │  │
│  └───────────────────────────────────────────────────────────┘  │
│                              │                                   │
│                              ▼                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              AttentionPooling                              │  │
│  │  • Learns to weight important frames                      │  │
│  │  • Input: [B, T', 768]                                    │  │
│  │  • Output: [B, 768]                                       │  │
│  └───────────────────────────────────────────────────────────┘  │
│                              │                                   │
│                              ▼                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              ClassifierHead (TRAINABLE)                    │  │
│  │  • Linear(768 → 256) + ReLU + Dropout(0.3)               │  │
│  │  • Linear(256 → 1) + Sigmoid                              │  │
│  │  • ~200K trainable parameters                             │  │
│  │  • Output: Fake probability [B, 1]                        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

Why This Architecture?
---------------------
1. FROZEN BACKBONE:
   - Wav2Vec2 learned rich acoustic representations from 960h of speech
   - These representations generalize well to spoofing detection
   - Freezing prevents catastrophic forgetting
   - Dramatically reduces training time and compute requirements
   - Works well even with small training datasets

2. ATTENTION POOLING:
   - Not all frames are equally important for detection
   - Deepfake artifacts may be localized (e.g., unnatural transitions)
   - Attention learns to focus on discriminative regions
   - More effective than simple mean pooling

3. LIGHTWEIGHT CLASSIFIER:
   - Single hidden layer is sufficient for binary classification
   - Pre-extracted features are already highly discriminative
   - Dropout prevents overfitting on ASVspoof
   - Minimal parameters = fast inference

4. SIGMOID OUTPUT:
   - Provides probability interpretation
   - Easy threshold adjustment for different use cases
   - Compatible with BCE loss during training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
from transformers import Wav2Vec2Model, Wav2Vec2Config
import logging

from ..config import settings

logger = logging.getLogger(__name__)


class AttentionPooling(nn.Module):
    """
    Attention-based temporal pooling layer.
    
    Instead of simple mean pooling, this learns to weight frames
    based on their importance for classification.
    
    Why Attention Pooling?
    ----------------------
    - Deepfake artifacts may be localized in time
    - Some frames (speech transitions, fricatives) are more informative
    - Attention weights provide interpretability
    - Empirically outperforms mean/max pooling
    
    Architecture:
    ------------
    Input:  [B, T, D] - Sequence of frame embeddings
    
    Query = Linear(D → D)
    Keys  = Linear(D → D)  
    
    Attention = softmax(Query · Keys^T / sqrt(D))
    Output = Attention · Values
    
    Output: [B, D] - Single utterance embedding
    """
    
    def __init__(self, hidden_dim: int = 768):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Learnable query vector for attention
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        
        # Temperature for attention sharpness
        self.temperature = nn.Parameter(torch.sqrt(torch.tensor(hidden_dim, dtype=torch.float32)))
        
    def forward(
        self, 
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention pooling.
        
        Args:
            hidden_states: Frame embeddings [B, T, D]
            attention_mask: Optional mask [B, T] (1 = valid, 0 = pad)
            
        Returns:
            pooled: Utterance embedding [B, D]
            attention_weights: Attention distribution [B, T]
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Compute queries and keys
        queries = self.query(hidden_states)  # [B, T, D]
        keys = self.key(hidden_states)  # [B, T, D]
        
        # Compute attention scores
        # We use mean query as the "utterance query"
        utterance_query = queries.mean(dim=1, keepdim=True)  # [B, 1, D]
        
        attention_scores = torch.bmm(utterance_query, keys.transpose(1, 2))  # [B, 1, T]
        attention_scores = attention_scores / self.temperature
        
        # Apply mask if provided
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1)  # [B, 1, T]
            attention_scores = attention_scores.masked_fill(
                attention_mask == 0, 
                float('-inf')
            )
        
        # Softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)  # [B, 1, T]
        
        # Weighted sum of hidden states
        pooled = torch.bmm(attention_weights, hidden_states)  # [B, 1, D]
        pooled = pooled.squeeze(1)  # [B, D]
        
        return pooled, attention_weights.squeeze(1)


class ClassifierHead(nn.Module):
    """
    Lightweight classifier head for binary deepfake detection.
    
    Architecture:
    ------------
    Linear(768 → 256) → ReLU → Dropout(0.3) → Linear(256 → 1) → Sigmoid
    
    Why This Design?
    ----------------
    1. SINGLE HIDDEN LAYER:
       - Wav2Vec2 features are already high-level and discriminative
       - More layers don't significantly improve performance
       - Simpler = faster inference and less overfitting
    
    2. HIDDEN DIM = 256:
       - Compresses 768-dim to 256-dim (3x reduction)
       - Removes redundancy while preserving discriminative info
       - Sweet spot found empirically on ASVspoof
    
    3. RELU ACTIVATION:
       - Simple, fast, proven effective
       - No vanishing gradient issues
       - Introduces necessary non-linearity
    
    4. DROPOUT = 0.3:
       - Standard rate for audio classification
       - Prevents overfitting on limited ASVspoof data
       - Acts as implicit ensemble during training
    
    5. SIGMOID OUTPUT:
       - Natural probability interpretation [0, 1]
       - 0 = definitely real, 1 = definitely fake
       - Threshold adjustable for precision/recall trade-off
    
    Parameters Count:
    ----------------
    - Linear1: 768 * 256 + 256 = 196,864
    - Linear2: 256 * 1 + 1 = 257
    - Total: ~197K trainable parameters
    """
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Classifier layers
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with Xavier/Glorot initialization."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through classifier.
        
        Args:
            features: Utterance embeddings [B, 768]
            
        Returns:
            logits: Raw classification scores [B, 1]
        """
        return self.classifier(features)


class DeepfakeDetector(nn.Module):
    """
    Complete Deepfake Voice Detection Model.
    
    Combines:
    1. Frozen Wav2Vec2 backbone for feature extraction
    2. Attention pooling for temporal aggregation
    3. Lightweight classifier head for detection
    
    Usage:
    ------
    ```python
    model = DeepfakeDetector()
    
    # For training (classifier head only)
    model.train()
    probs = model(audio_waveform)
    loss = criterion(probs, labels)
    
    # For inference
    model.eval()
    with torch.no_grad():
        probs = model(audio_waveform)
        is_fake = probs > 0.5
    ```
    
    Memory Footprint:
    ----------------
    - Wav2Vec2 base: ~360MB
    - Classifier head: ~1MB
    - Total runtime: ~500-800MB
    """
    
    def __init__(
        self,
        wav2vec2_model: str = None,
        freeze_backbone: bool = None,
        hidden_dim: int = None,
        dropout: float = None,
        pretrained_classifier: Optional[str] = None
    ):
        super().__init__()
        
        # Use config defaults if not specified
        wav2vec2_model = wav2vec2_model or settings.model.WAV2VEC2_MODEL
        freeze_backbone = freeze_backbone if freeze_backbone is not None else settings.model.FREEZE_BACKBONE
        hidden_dim = hidden_dim or settings.model.CLASSIFIER_HIDDEN_DIM
        dropout = dropout if dropout is not None else settings.model.CLASSIFIER_DROPOUT
        
        self.config = {
            "wav2vec2_model": wav2vec2_model,
            "freeze_backbone": freeze_backbone,
            "hidden_dim": hidden_dim,
            "dropout": dropout
        }
        
        logger.info(f"Initializing DeepfakeDetector with config: {self.config}")
        
        # Load Wav2Vec2 backbone
        logger.info(f"Loading Wav2Vec2 model: {wav2vec2_model}")
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(
            wav2vec2_model,
            cache_dir=str(settings.paths.cache_dir)
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            logger.info("Freezing Wav2Vec2 backbone weights")
            self._freeze_backbone()
        
        # Get hidden dimension from Wav2Vec2 config
        self.feature_dim = self.wav2vec2.config.hidden_size  # 768 for base
        
        # Attention pooling layer
        self.attention_pooling = AttentionPooling(self.feature_dim)
        
        # Classifier head
        self.classifier = ClassifierHead(
            input_dim=self.feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Load pretrained classifier if provided
        if pretrained_classifier:
            self._load_classifier(pretrained_classifier)
        
        # Log parameter counts
        self._log_parameters()
    
    def _freeze_backbone(self):
        """Freeze all Wav2Vec2 parameters."""
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        
        # Also freeze feature extractor if it exists
        if hasattr(self.wav2vec2, 'feature_extractor'):
            for param in self.wav2vec2.feature_extractor.parameters():
                param.requires_grad = False
    
    def _load_classifier(self, path: str):
        """Load pretrained classifier weights."""
        logger.info(f"Loading pretrained classifier from: {path}")
        state_dict = torch.load(path, map_location='cpu')
        
        # Handle different save formats
        if 'classifier' in state_dict:
            self.classifier.load_state_dict(state_dict['classifier'])
            if 'attention_pooling' in state_dict:
                self.attention_pooling.load_state_dict(state_dict['attention_pooling'])
        else:
            # Assume it's just the classifier state dict
            self.classifier.load_state_dict(state_dict)
    
    def _log_parameters(self):
        """Log parameter counts for debugging."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        logger.info(f"Model Parameter Summary:")
        logger.info(f"  Total parameters: {total_params:,}")
        logger.info(f"  Trainable parameters: {trainable_params:,}")
        logger.info(f"  Frozen parameters: {frozen_params:,}")
        logger.info(f"  Trainable ratio: {trainable_params/total_params*100:.2f}%")
    
    def extract_features(
        self, 
        audio: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Extract features from audio using frozen Wav2Vec2.
        
        Args:
            audio: Raw audio waveform [B, T] at 16kHz
            attention_mask: Optional mask for padded sequences [B, T]
            
        Returns:
            features: Frame-level embeddings [B, T', 768]
        """
        # Get Wav2Vec2 outputs
        outputs = self.wav2vec2(
            input_values=audio,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        return outputs.last_hidden_state
    
    def forward(
        self,
        audio: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for deepfake detection.
        
        Args:
            audio: Raw audio waveform [B, T] at 16kHz
            attention_mask: Optional mask for padded sequences [B, T]
            return_features: Whether to return intermediate features
            
        Returns:
            Dictionary containing:
                - probability: Fake probability [B, 1]
                - logits: Raw classification logits [B, 1]
                - attention_weights: Temporal attention [B, T'] (optional)
                - features: Utterance embeddings [B, 768] (optional)
        """
        # Extract frame-level features from Wav2Vec2
        frame_features = self.extract_features(audio, attention_mask)
        
        # Compute attention mask for pooling
        # Wav2Vec2 downsamples by factor of ~320, need to adjust mask
        if attention_mask is not None:
            # Approximate: output length ≈ input_length / 320
            output_length = frame_features.shape[1]
            pooling_mask = attention_mask[:, :output_length * 320:320]
            if pooling_mask.shape[1] < output_length:
                # Pad mask if needed
                pad = torch.ones(
                    pooling_mask.shape[0], 
                    output_length - pooling_mask.shape[1],
                    device=pooling_mask.device
                )
                pooling_mask = torch.cat([pooling_mask, pad], dim=1)
            pooling_mask = pooling_mask[:, :output_length]
        else:
            pooling_mask = None
        
        # Pool frame features to utterance embedding
        utterance_features, attention_weights = self.attention_pooling(
            frame_features, 
            pooling_mask
        )
        
        # Classify
        logits = self.classifier(utterance_features)
        probability = torch.sigmoid(logits)
        
        # Build output dictionary
        output = {
            'probability': probability,
            'logits': logits,
            'attention_weights': attention_weights
        }
        
        if return_features:
            output['frame_features'] = frame_features
            output['utterance_features'] = utterance_features
        
        return output
    
    def predict(
        self, 
        audio: torch.Tensor,
        threshold: float = None
    ) -> Dict[str, Any]:
        """
        Make a prediction on audio input.
        
        Args:
            audio: Raw audio waveform [B, T] or [T]
            threshold: Classification threshold (default from config)
            
        Returns:
            Dictionary with prediction results
        """
        threshold = threshold or settings.model.DETECTION_THRESHOLD
        
        # Ensure batch dimension
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Run inference
        self.eval()
        with torch.no_grad():
            outputs = self.forward(audio)
        
        probability = outputs['probability'].squeeze().item()
        is_fake = probability > threshold
        confidence = abs(probability - 0.5) * 2  # Scale to [0, 1]
        
        return {
            'is_fake': is_fake,
            'probability': probability,
            'confidence': confidence,
            'label': 'FAKE' if is_fake else 'REAL',
            'threshold': threshold
        }
    
    def save_classifier(self, path: str):
        """Save only the trainable classifier components."""
        state_dict = {
            'classifier': self.classifier.state_dict(),
            'attention_pooling': self.attention_pooling.state_dict(),
            'config': self.config
        }
        torch.save(state_dict, path)
        logger.info(f"Saved classifier to: {path}")
    
    @classmethod
    def from_pretrained(cls, classifier_path: str, **kwargs) -> 'DeepfakeDetector':
        """
        Load a pretrained model.
        
        Args:
            classifier_path: Path to saved classifier weights
            **kwargs: Additional arguments for model initialization
            
        Returns:
            Loaded DeepfakeDetector model
        """
        return cls(pretrained_classifier=classifier_path, **kwargs)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Returns:
        Dictionary with parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }
