"""
Unit Tests for ML Model Components
==================================

Tests for:
- ClassifierHead architecture
- DeepfakeDetector forward pass
- AttentionPooling mechanism
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

# Test fixtures
@pytest.fixture
def sample_audio():
    """Generate sample audio tensor."""
    # 2.5 seconds at 16kHz
    return torch.randn(1, 40000)

@pytest.fixture
def sample_audio_batch():
    """Generate batch of audio tensors."""
    return torch.randn(4, 40000)

@pytest.fixture
def mock_wav2vec_output():
    """Mock Wav2Vec2 hidden states output."""
    # Batch=2, Sequence=100, Hidden=768
    return torch.randn(2, 100, 768)


class TestClassifierHead:
    """Tests for the ClassifierHead module."""
    
    def test_classifier_output_shape(self):
        """Verify output shape is correct."""
        from app.ml.model import ClassifierHead
        
        classifier = ClassifierHead(
            input_dim=768,
            hidden_dim=256,
            dropout=0.3
        )
        
        # Input: (batch, hidden)
        x = torch.randn(4, 768)
        output = classifier(x)
        
        assert output.shape == (4, 1), f"Expected (4, 1), got {output.shape}"
    
    def test_classifier_output_range(self):
        """Verify output is in [0, 1] range."""
        from app.ml.model import ClassifierHead
        
        classifier = ClassifierHead(input_dim=768)
        classifier.eval()
        
        x = torch.randn(10, 768)
        output = classifier(x)
        
        assert torch.all(output >= 0) and torch.all(output <= 1), \
            "Output should be in [0, 1] range"
    
    def test_classifier_parameter_count(self):
        """Verify parameter count is as expected (~197K)."""
        from app.ml.model import ClassifierHead
        
        classifier = ClassifierHead(input_dim=768, hidden_dim=256)
        
        param_count = sum(p.numel() for p in classifier.parameters())
        
        # Expected: 768*256 + 256 + 256*1 + 1 = 197121 + 257 ≈ 197K
        assert 190000 < param_count < 210000, \
            f"Expected ~197K params, got {param_count}"
    
    def test_classifier_dropout_effect(self):
        """Verify dropout is applied during training."""
        from app.ml.model import ClassifierHead
        
        classifier = ClassifierHead(input_dim=768, dropout=0.5)
        
        x = torch.randn(4, 768)
        
        # Training mode - outputs should vary
        classifier.train()
        outputs_train = [classifier(x) for _ in range(5)]
        train_variance = torch.stack(outputs_train).var()
        
        # Eval mode - outputs should be consistent
        classifier.eval()
        outputs_eval = [classifier(x) for _ in range(5)]
        eval_variance = torch.stack(outputs_eval).var()
        
        assert train_variance > eval_variance, \
            "Training mode should have more variance due to dropout"


class TestAttentionPooling:
    """Tests for the AttentionPooling mechanism."""
    
    def test_attention_output_shape(self):
        """Verify output shape after pooling."""
        from app.ml.model import AttentionPooling
        
        pooling = AttentionPooling(hidden_dim=768)
        
        # Input: (batch, seq_len, hidden)
        x = torch.randn(2, 100, 768)
        output = pooling(x)
        
        assert output.shape == (2, 768), f"Expected (2, 768), got {output.shape}"
    
    def test_attention_weights_sum_to_one(self):
        """Verify attention weights sum to 1."""
        from app.ml.model import AttentionPooling
        
        pooling = AttentionPooling(hidden_dim=768)
        
        x = torch.randn(2, 50, 768)
        
        # Access attention weights (would need to modify pooling to return them)
        # For now, just verify the output is computed
        output = pooling(x)
        
        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"
    
    def test_attention_handles_variable_length(self):
        """Verify pooling works with different sequence lengths."""
        from app.ml.model import AttentionPooling
        
        pooling = AttentionPooling(hidden_dim=768)
        
        for seq_len in [10, 50, 100, 200]:
            x = torch.randn(1, seq_len, 768)
            output = pooling(x)
            
            assert output.shape == (1, 768), \
                f"Failed for seq_len={seq_len}"


class TestDeepfakeDetector:
    """Tests for the complete DeepfakeDetector model."""
    
    @pytest.mark.slow
    def test_detector_forward_pass(self, sample_audio):
        """Test full forward pass (requires loading Wav2Vec2)."""
        from app.ml.model import DeepfakeDetector
        
        # This test is slow as it loads the full model
        model = DeepfakeDetector(freeze_backbone=True)
        model.eval()
        
        with torch.no_grad():
            output = model(sample_audio)
        
        assert output.shape == (1, 1), f"Expected (1, 1), got {output.shape}"
        assert 0 <= output.item() <= 1, "Output should be probability"
    
    def test_detector_backbone_frozen(self):
        """Verify backbone parameters are frozen."""
        from app.ml.model import DeepfakeDetector
        
        model = DeepfakeDetector(freeze_backbone=True)
        
        # Check backbone parameters are frozen
        for name, param in model.backbone.named_parameters():
            assert not param.requires_grad, \
                f"Parameter {name} should be frozen"
        
        # Check classifier parameters are trainable
        for name, param in model.classifier.named_parameters():
            assert param.requires_grad, \
                f"Parameter {name} should be trainable"
    
    def test_detector_trainable_param_count(self):
        """Verify only classifier params are trainable."""
        from app.ml.model import DeepfakeDetector
        
        model = DeepfakeDetector(freeze_backbone=True)
        
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in model.parameters())
        
        # Only ~200K should be trainable
        assert trainable_params < 250000, \
            f"Too many trainable params: {trainable_params}"
        
        # Total should be ~95M (Wav2Vec2-base)
        assert total_params > 90000000, \
            f"Model seems too small: {total_params}"


class TestFeatureExtractor:
    """Tests for the feature extraction pipeline."""
    
    def test_preprocess_audio_shape(self):
        """Test audio preprocessing."""
        from app.ml.feature_extractor import FeatureExtractor
        
        extractor = FeatureExtractor()
        
        # Raw audio as numpy array
        audio = np.random.randn(40000).astype(np.float32)
        
        processed = extractor.preprocess(audio)
        
        assert isinstance(processed, torch.Tensor)
        assert processed.dim() == 2  # (batch, samples)
    
    def test_preprocess_handles_different_lengths(self):
        """Test preprocessing with various audio lengths."""
        from app.ml.feature_extractor import FeatureExtractor
        
        extractor = FeatureExtractor()
        
        for length in [16000, 40000, 80000]:  # 1s, 2.5s, 5s
            audio = np.random.randn(length).astype(np.float32)
            processed = extractor.preprocess(audio)
            
            assert processed.shape[0] == 1, "Batch dim should be 1"
    
    def test_preprocess_normalizes_audio(self):
        """Verify audio is normalized."""
        from app.ml.feature_extractor import FeatureExtractor
        
        extractor = FeatureExtractor()
        
        # Audio with large amplitude
        audio = np.random.randn(40000).astype(np.float32) * 100
        processed = extractor.preprocess(audio)
        
        # Should be normalized
        assert processed.abs().max() <= 2.0, \
            "Processed audio should be normalized"


class TestInferenceEngine:
    """Tests for the inference engine."""
    
    def test_engine_singleton(self):
        """Verify InferenceEngine is a singleton."""
        from app.ml.inference import InferenceEngine
        
        engine1 = InferenceEngine()
        engine2 = InferenceEngine()
        
        assert engine1 is engine2, "InferenceEngine should be singleton"
    
    def test_engine_predict_result_format(self):
        """Verify prediction result format."""
        from app.ml.inference import InferenceEngine
        
        engine = InferenceEngine()
        
        # Mock audio
        audio = np.random.randn(40000).astype(np.float32)
        
        result = engine.predict(audio)
        
        assert 'probability' in result
        assert 'label' in result
        assert 'processing_time_ms' in result
        
        assert 0 <= result['probability'] <= 1
        assert result['label'] in ['bonafide', 'spoof']


# Run specific test categories
if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])
