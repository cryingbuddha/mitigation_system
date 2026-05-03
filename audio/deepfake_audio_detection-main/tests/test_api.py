"""
API Integration Tests
=====================

Tests for:
- REST API endpoints
- WebSocket connection handling
- Request/response validation
"""

import pytest
from fastapi.testclient import TestClient
from fastapi.websockets import WebSocket
import numpy as np
import io
import wave
from unittest.mock import patch, MagicMock


# Create test audio file
def create_test_wav(duration_s: float = 2.5, sample_rate: int = 16000) -> bytes:
    """Create a test WAV file in memory."""
    samples = int(duration_s * sample_rate)
    audio = (np.random.randn(samples) * 32767).astype(np.int16)
    
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio.tobytes())
    
    buffer.seek(0)
    return buffer.read()


@pytest.fixture
def client():
    """Create FastAPI test client."""
    from app.main import app
    return TestClient(app)


@pytest.fixture
def mock_inference_engine():
    """Mock the inference engine to avoid loading the model."""
    with patch('app.ml.inference.InferenceEngine') as mock:
        instance = mock.return_value
        instance.predict.return_value = {
            'probability': 0.3,
            'label': 'bonafide',
            'processing_time_ms': 50.0
        }
        yield instance


class TestHealthEndpoint:
    """Tests for health check endpoint."""
    
    def test_health_check(self, client):
        """Test health endpoint returns OK."""
        response = client.get("/health")
        
        assert response.status_code == 200
        
        data = response.json()
        assert data['status'] == 'healthy'
    
    def test_health_includes_version(self, client):
        """Test health endpoint includes version info."""
        response = client.get("/health")
        
        data = response.json()
        assert 'version' in data


class TestPredictEndpoint:
    """Tests for the /api/predict endpoint."""
    
    def test_predict_valid_audio(self, client, mock_inference_engine):
        """Test prediction with valid audio file."""
        audio_data = create_test_wav()
        
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", audio_data, "audio/wav")}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert 'probability' in data
        assert 'label' in data
        assert 0 <= data['probability'] <= 1
    
    def test_predict_invalid_file_type(self, client):
        """Test prediction rejects non-audio files."""
        response = client.post(
            "/api/predict",
            files={"file": ("test.txt", b"not audio", "text/plain")}
        )
        
        assert response.status_code == 400
    
    def test_predict_empty_file(self, client):
        """Test prediction handles empty file."""
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", b"", "audio/wav")}
        )
        
        assert response.status_code in [400, 422]
    
    def test_predict_large_file_rejected(self, client):
        """Test prediction rejects files over size limit."""
        # Create 20MB file (above typical 10MB limit)
        large_audio = b"0" * (20 * 1024 * 1024)
        
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", large_audio, "audio/wav")}
        )
        
        assert response.status_code in [400, 413]
    
    def test_predict_response_format(self, client, mock_inference_engine):
        """Test prediction response has expected structure."""
        audio_data = create_test_wav()
        
        response = client.post(
            "/api/predict",
            files={"file": ("test.wav", audio_data, "audio/wav")}
        )
        
        data = response.json()
        
        # Required fields
        assert 'probability' in data
        assert 'label' in data
        
        # Type checks
        assert isinstance(data['probability'], (int, float))
        assert data['label'] in ['bonafide', 'spoof']


class TestModelsEndpoint:
    """Tests for the /api/models endpoint."""
    
    def test_list_models(self, client):
        """Test listing available models."""
        response = client.get("/api/models")
        
        assert response.status_code == 200
        
        data = response.json()
        assert 'models' in data
        assert isinstance(data['models'], list)


class TestWebSocketConnection:
    """Tests for WebSocket streaming endpoint."""
    
    def test_websocket_connect(self, client, mock_inference_engine):
        """Test WebSocket connection establishment."""
        with client.websocket_connect("/ws/stream") as websocket:
            # Send ping
            websocket.send_json({"type": "ping"})
            
            response = websocket.receive_json()
            assert response.get('type') == 'pong'
    
    def test_websocket_audio_streaming(self, client, mock_inference_engine):
        """Test streaming audio over WebSocket."""
        with client.websocket_connect("/ws/stream") as websocket:
            # Send audio chunk
            audio_chunk = np.random.randn(4000).astype(np.float32)
            websocket.send_bytes(audio_chunk.tobytes())
            
            # Should receive prediction or acknowledgment
            response = websocket.receive_json()
            assert response is not None
    
    def test_websocket_start_stop_session(self, client, mock_inference_engine):
        """Test session start/stop commands."""
        with client.websocket_connect("/ws/stream") as websocket:
            # Start session
            websocket.send_json({"type": "start"})
            start_response = websocket.receive_json()
            assert start_response.get('type') == 'session_started'
            
            # Stop session
            websocket.send_json({"type": "stop"})
            stop_response = websocket.receive_json()
            assert stop_response.get('type') == 'session_stopped'
    
    def test_websocket_invalid_message(self, client):
        """Test handling of invalid WebSocket messages."""
        with client.websocket_connect("/ws/stream") as websocket:
            # Send invalid JSON
            websocket.send_text("not valid json")
            
            response = websocket.receive_json()
            assert response.get('type') == 'error'


class TestCORS:
    """Tests for CORS configuration."""
    
    def test_cors_headers_present(self, client):
        """Test CORS headers are present."""
        response = client.options(
            "/api/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST"
            }
        )
        
        # Should have CORS headers
        assert 'access-control-allow-origin' in response.headers


class TestRateLimiting:
    """Tests for rate limiting (if implemented)."""
    
    @pytest.mark.skip(reason="Rate limiting may not be implemented")
    def test_rate_limit_enforced(self, client):
        """Test rate limiting is enforced."""
        audio_data = create_test_wav()
        
        # Make many rapid requests
        responses = []
        for _ in range(100):
            response = client.post(
                "/api/predict",
                files={"file": ("test.wav", audio_data, "audio/wav")}
            )
            responses.append(response)
        
        # Some should be rate limited
        rate_limited = [r for r in responses if r.status_code == 429]
        assert len(rate_limited) > 0, "Rate limiting should kick in"


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_404_not_found(self, client):
        """Test 404 for unknown endpoints."""
        response = client.get("/api/unknown_endpoint")
        
        assert response.status_code == 404
    
    def test_405_method_not_allowed(self, client):
        """Test 405 for wrong HTTP method."""
        response = client.get("/api/predict")  # Should be POST
        
        assert response.status_code == 405
    
    def test_error_response_format(self, client):
        """Test error responses have consistent format."""
        response = client.get("/api/unknown")
        
        data = response.json()
        assert 'detail' in data or 'error' in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
