"""
Unit Tests for Audio Processing Components
==========================================

Tests for:
- AudioProcessor (resampling, normalization)
- AudioChunker (streaming chunking)
- DecisionEngine (EMA smoothing, hysteresis)
"""

import pytest
import numpy as np
from typing import List


class TestAudioProcessor:
    """Tests for the AudioProcessor class."""
    
    def test_resample_to_target_rate(self):
        """Test audio resampling."""
        from app.core.audio_processor import AudioProcessor
        
        processor = AudioProcessor(sample_rate=16000)
        
        # 48kHz audio (common input rate)
        audio = np.random.randn(48000).astype(np.float32)  # 1 second
        
        resampled = processor.resample(audio, original_sr=48000)
        
        # Should be 16000 samples (1 second at 16kHz)
        assert len(resampled) == 16000, \
            f"Expected 16000 samples, got {len(resampled)}"
    
    def test_stereo_to_mono_conversion(self):
        """Test stereo to mono conversion."""
        from app.core.audio_processor import AudioProcessor
        
        processor = AudioProcessor()
        
        # Stereo audio (2 channels)
        stereo = np.random.randn(2, 16000).astype(np.float32)
        
        mono = processor.to_mono(stereo)
        
        assert mono.ndim == 1, "Output should be 1D"
        assert len(mono) == 16000, "Length should match"
    
    def test_normalize_audio(self):
        """Test audio normalization."""
        from app.core.audio_processor import AudioProcessor
        
        processor = AudioProcessor()
        
        # Audio with large amplitude
        audio = np.random.randn(16000).astype(np.float32) * 10
        
        normalized = processor.normalize(audio)
        
        # Peak should be close to 1
        assert 0.9 <= np.abs(normalized).max() <= 1.0, \
            "Normalized audio should have peak near 1"
    
    def test_normalize_silent_audio(self):
        """Test normalization of silent audio."""
        from app.core.audio_processor import AudioProcessor
        
        processor = AudioProcessor()
        
        # Silent audio
        audio = np.zeros(16000, dtype=np.float32)
        
        normalized = processor.normalize(audio)
        
        # Should handle without error
        assert not np.isnan(normalized).any(), "Should not produce NaN"
    
    def test_preprocess_pipeline(self):
        """Test complete preprocessing pipeline."""
        from app.core.audio_processor import AudioProcessor
        
        processor = AudioProcessor(sample_rate=16000)
        
        # 48kHz stereo audio
        audio = np.random.randn(2, 48000).astype(np.float32)
        
        processed = processor.process(audio, original_sr=48000)
        
        assert processed.ndim == 1, "Should be mono"
        assert len(processed) == 16000, "Should be resampled to 16kHz"


class TestAudioChunker:
    """Tests for the AudioChunker class."""
    
    def test_chunk_size_calculation(self):
        """Verify chunk size is calculated correctly."""
        from app.core.audio_chunker import AudioChunker
        
        chunker = AudioChunker(
            sample_rate=16000,
            chunk_duration_s=2.5,
            overlap_s=0.5
        )
        
        assert chunker.chunk_samples == 40000, \
            f"Expected 40000 samples, got {chunker.chunk_samples}"
        assert chunker.hop_samples == 32000, \
            f"Expected 32000 hop, got {chunker.hop_samples}"
    
    def test_chunk_audio_basic(self):
        """Test basic audio chunking."""
        from app.core.audio_chunker import AudioChunker
        
        chunker = AudioChunker(
            sample_rate=16000,
            chunk_duration_s=1.0,
            overlap_s=0.0  # No overlap for simple test
        )
        
        # 5 seconds of audio
        audio = np.random.randn(80000).astype(np.float32)
        
        chunks = chunker.chunk(audio)
        
        assert len(chunks) == 5, f"Expected 5 chunks, got {len(chunks)}"
        assert all(len(c) == 16000 for c in chunks), \
            "All chunks should be 16000 samples"
    
    def test_chunk_with_overlap(self):
        """Test chunking with overlap."""
        from app.core.audio_chunker import AudioChunker
        
        chunker = AudioChunker(
            sample_rate=16000,
            chunk_duration_s=1.0,
            overlap_s=0.5  # 50% overlap
        )
        
        # 2 seconds of audio
        audio = np.random.randn(32000).astype(np.float32)
        
        chunks = chunker.chunk(audio)
        
        # With 1s chunks, 0.5s overlap, 2s audio: should get 3 chunks
        # Positions: 0-1s, 0.5-1.5s, 1-2s
        assert len(chunks) == 3, f"Expected 3 chunks, got {len(chunks)}"
    
    def test_short_audio_padding(self):
        """Test handling of audio shorter than chunk size."""
        from app.core.audio_chunker import AudioChunker
        
        chunker = AudioChunker(
            sample_rate=16000,
            chunk_duration_s=2.5
        )
        
        # 1 second of audio (shorter than 2.5s chunk)
        audio = np.random.randn(16000).astype(np.float32)
        
        chunks = chunker.chunk(audio, pad_last=True)
        
        assert len(chunks) == 1, "Should produce 1 padded chunk"
        assert len(chunks[0]) == 40000, "Chunk should be padded to full size"


class TestStreamingChunker:
    """Tests for the StreamingChunker class."""
    
    def test_streaming_chunk_accumulation(self):
        """Test accumulating data for streaming."""
        from app.core.audio_chunker import StreamingChunker
        
        chunker = StreamingChunker(
            sample_rate=16000,
            chunk_duration_s=1.0,
            overlap_s=0.0
        )
        
        # Add data in small pieces
        chunks_emitted = []
        for _ in range(10):
            small_chunk = np.random.randn(4000).astype(np.float32)  # 0.25s
            chunk = chunker.add_data(small_chunk)
            if chunk is not None:
                chunks_emitted.append(chunk)
        
        # Should emit 2 chunks (10 * 0.25s = 2.5s, enough for 2 full chunks)
        assert len(chunks_emitted) == 2, \
            f"Expected 2 chunks, got {len(chunks_emitted)}"
    
    def test_streaming_reset(self):
        """Test buffer reset."""
        from app.core.audio_chunker import StreamingChunker
        
        chunker = StreamingChunker(
            sample_rate=16000,
            chunk_duration_s=1.0
        )
        
        # Add some data
        chunker.add_data(np.random.randn(8000).astype(np.float32))
        
        assert len(chunker.buffer) > 0, "Buffer should have data"
        
        chunker.reset()
        
        assert len(chunker.buffer) == 0, "Buffer should be empty after reset"


class TestDecisionEngine:
    """Tests for the DecisionEngine class."""
    
    def test_ema_smoothing(self):
        """Test EMA smoothing of predictions."""
        from app.core.decision_engine import DecisionEngine
        
        engine = DecisionEngine(ema_alpha=0.3)
        
        # Simulate noisy predictions
        predictions = [0.2, 0.8, 0.3, 0.7, 0.4]
        
        smoothed = []
        for p in predictions:
            result = engine.update(p)
            smoothed.append(result['smoothed_probability'])
        
        # Smoothed values should be less volatile
        original_variance = np.var(predictions)
        smoothed_variance = np.var(smoothed)
        
        assert smoothed_variance < original_variance, \
            "EMA should reduce variance"
    
    def test_hysteresis_prevents_oscillation(self):
        """Test hysteresis prevents rapid label changes."""
        from app.core.decision_engine import DecisionEngine
        
        engine = DecisionEngine(
            threshold=0.5,
            hysteresis_margin=0.1,
            ema_alpha=1.0  # No smoothing to isolate hysteresis effect
        )
        
        # Predictions oscillating around threshold
        predictions = [0.48, 0.52, 0.49, 0.51, 0.48]
        
        labels = []
        for p in predictions:
            result = engine.update(p)
            labels.append(result['label'])
        
        # With hysteresis, labels should not flip every time
        label_changes = sum(1 for i in range(1, len(labels)) if labels[i] != labels[i-1])
        
        assert label_changes < len(predictions) - 1, \
            "Hysteresis should prevent oscillation"
    
    def test_decision_result_format(self):
        """Test decision result contains expected fields."""
        from app.core.decision_engine import DecisionEngine
        
        engine = DecisionEngine()
        
        result = engine.update(0.7)
        
        assert 'raw_probability' in result
        assert 'smoothed_probability' in result
        assert 'label' in result
        assert 'confidence' in result
        assert 'stable' in result
    
    def test_reset_clears_history(self):
        """Test reset clears EMA history."""
        from app.core.decision_engine import DecisionEngine
        
        engine = DecisionEngine(ema_alpha=0.3)
        
        # Build up history
        for _ in range(10):
            engine.update(0.9)
        
        engine.reset()
        
        # After reset, first prediction should not be smoothed
        result = engine.update(0.1)
        
        # Should be close to raw value (no history to smooth with)
        assert abs(result['smoothed_probability'] - 0.1) < 0.01, \
            "After reset, should not smooth"


class TestAudioChunkerEdgeCases:
    """Edge case tests for audio chunking."""
    
    def test_empty_audio(self):
        """Test handling of empty audio."""
        from app.core.audio_chunker import AudioChunker
        
        chunker = AudioChunker()
        
        audio = np.array([], dtype=np.float32)
        chunks = chunker.chunk(audio)
        
        assert len(chunks) == 0, "Empty audio should produce no chunks"
    
    def test_very_long_audio(self):
        """Test handling of very long audio."""
        from app.core.audio_chunker import AudioChunker
        
        chunker = AudioChunker(
            sample_rate=16000,
            chunk_duration_s=1.0,
            overlap_s=0.0
        )
        
        # 60 seconds of audio
        audio = np.random.randn(960000).astype(np.float32)
        
        chunks = chunker.chunk(audio)
        
        assert len(chunks) == 60, "Should produce 60 chunks"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
