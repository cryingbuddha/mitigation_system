"""
Test Configuration and Fixtures
================================

Shared fixtures and configuration for all tests.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "backend"))


# ---------------------------------------------------------------------------
# Audio Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_rate():
    """Standard sample rate."""
    return 16000


@pytest.fixture
def sample_audio_1s(sample_rate):
    """1 second of random audio."""
    return np.random.randn(sample_rate).astype(np.float32)


@pytest.fixture
def sample_audio_2_5s(sample_rate):
    """2.5 seconds of random audio (one chunk)."""
    return np.random.randn(int(sample_rate * 2.5)).astype(np.float32)


@pytest.fixture
def sample_audio_10s(sample_rate):
    """10 seconds of random audio (multiple chunks)."""
    return np.random.randn(sample_rate * 10).astype(np.float32)


@pytest.fixture
def stereo_audio(sample_rate):
    """Stereo audio (2 channels)."""
    return np.random.randn(2, sample_rate * 2).astype(np.float32)


@pytest.fixture
def silent_audio(sample_rate):
    """Silent audio."""
    return np.zeros(sample_rate * 2, dtype=np.float32)


# ---------------------------------------------------------------------------
# Model Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_model_output():
    """Mock model prediction output."""
    return {
        'probability': 0.3,
        'label': 'bonafide',
        'processing_time_ms': 45.2,
        'confidence': 0.7
    }


# ---------------------------------------------------------------------------
# Test Markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "requires_model: marks tests that require the trained model"
    )


# ---------------------------------------------------------------------------
# Test Settings
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def test_config():
    """Test configuration."""
    return {
        'sample_rate': 16000,
        'chunk_duration': 2.5,
        'overlap': 0.5,
        'threshold': 0.5,
        'test_timeout': 30.0
    }
