"""
WebSocket Handler for Real-Time Audio Streaming
================================================

Provides real-time deepfake detection over WebSocket.

Protocol:
---------
1. Client connects to /ws/stream
2. Client sends audio chunks as binary messages
3. Server responds with JSON predictions
4. Client can send control messages (JSON) for session management

Message Types:
-------------
Client → Server:
  - Binary: Raw audio data (float32, 16kHz, mono)
  - JSON: Control messages {"type": "start|stop|reset", ...}

Server → Client:
  - JSON: Predictions {"probability": 0.85, "label": "FAKE", ...}
  - JSON: Status messages {"type": "connected|error", ...}

Design Decisions:
----------------
1. Binary audio for efficiency (no base64 encoding overhead)
2. JSON responses for easy parsing in frontend
3. Session-based state management for streaming
4. Heartbeat mechanism for connection health
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from starlette.websockets import WebSocketState
import asyncio
import json
import time
import uuid
import numpy as np
import logging
from typing import Optional, Dict, Any

from ..ml.inference import InferenceEngine, StreamingSession
from ..core.audio_processor import AudioProcessor
from ..core.audio_chunker import StreamingChunker
from ..core.decision_engine import DecisionEngine
from ..config import settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])


class WebSocketSession:
    """
    Manages a single WebSocket streaming session.
    
    Handles:
    - Audio buffering and chunking
    - Streaming inference
    - State management
    - Performance tracking
    """
    
    def __init__(
        self,
        websocket: WebSocket,
        session_id: str,
        sample_rate: int = 16000,
        threshold: float = None
    ):
        self.websocket = websocket
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.threshold = threshold or settings.model.DETECTION_THRESHOLD
        
        # Components
        self.processor = AudioProcessor()
        self.chunker = StreamingChunker()
        self.decision_engine = DecisionEngine(threshold=self.threshold)
        self.inference_engine = InferenceEngine()
        
        # State
        self.is_active = True
        self.start_time = time.time()
        self.chunks_processed = 0
        self.bytes_received = 0
        
        logger.info(f"[{session_id}] WebSocket session created")
    
    async def send_json(self, data: Dict[str, Any]):
        """Send JSON message to client."""
        if self.websocket.client_state == WebSocketState.CONNECTED:
            await self.websocket.send_json(data)
    
    async def send_error(self, message: str):
        """Send error message to client."""
        await self.send_json({
            "type": "error",
            "message": message,
            "session_id": self.session_id
        })
    
    async def process_audio(self, audio_bytes: bytes) -> Dict[str, Any]:
        """
        Process incoming audio bytes.
        
        Args:
            audio_bytes: Raw audio data
            
        Returns:
            Processing result or None if no complete chunk
        """
        self.bytes_received += len(audio_bytes)
        
        try:
            # Convert bytes to numpy (float32 format expected)
            audio = np.frombuffer(audio_bytes, dtype=np.float32)
            
            # Add to chunker and get complete chunks
            chunks = self.chunker.add_audio(audio)
            
            if not chunks:
                return None
            
            results = []
            
            for chunk in chunks:
                # Run inference
                prediction = self.inference_engine.predict_streaming(chunk)
                
                # Update decision engine
                decision = self.decision_engine.process(prediction['probability'])
                
                self.chunks_processed += 1
                
                result = {
                    "type": "prediction",
                    "session_id": self.session_id,
                    "chunk_number": self.chunks_processed,
                    "probability": round(prediction['probability'], 4),
                    "smoothed_probability": round(prediction['smoothed_probability'], 4),
                    "label": decision['label'],
                    "confidence": round(decision['confidence'], 4),
                    "latency_ms": round(prediction['latency_ms'], 2),
                    "timestamp": time.time()
                }
                
                results.append(result)
            
            # Return last result (or aggregate if needed)
            return results[-1] if len(results) == 1 else {
                "type": "batch_prediction",
                "session_id": self.session_id,
                "predictions": results,
                "count": len(results)
            }
            
        except Exception as e:
            logger.error(f"[{self.session_id}] Error processing audio: {e}")
            return {
                "type": "error",
                "message": str(e),
                "session_id": self.session_id
            }
    
    async def handle_control_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle control messages from client.
        
        Supported types:
        - reset: Reset streaming state
        - stop: End session
        - status: Get session status
        - config: Update configuration
        """
        msg_type = message.get("type", "unknown")
        
        if msg_type == "reset":
            self.chunker.reset()
            self.decision_engine.reset()
            self.inference_engine.reset_smoothing()
            self.chunks_processed = 0
            
            return {
                "type": "reset_complete",
                "session_id": self.session_id
            }
            
        elif msg_type == "stop":
            self.is_active = False
            return await self.get_summary()
            
        elif msg_type == "status":
            return {
                "type": "status",
                "session_id": self.session_id,
                "is_active": self.is_active,
                "chunks_processed": self.chunks_processed,
                "bytes_received": self.bytes_received,
                "duration": time.time() - self.start_time,
                "buffer_duration": self.chunker.buffer_duration
            }
            
        elif msg_type == "config":
            # Update threshold if provided
            if "threshold" in message:
                self.threshold = message["threshold"]
                self.decision_engine.threshold = self.threshold
            
            return {
                "type": "config_updated",
                "session_id": self.session_id,
                "threshold": self.threshold
            }
            
        else:
            return {
                "type": "error",
                "message": f"Unknown message type: {msg_type}",
                "session_id": self.session_id
            }
    
    async def get_summary(self) -> Dict[str, Any]:
        """Get session summary."""
        decision_summary = self.decision_engine.get_summary()
        
        return {
            "type": "session_summary",
            "session_id": self.session_id,
            "duration": time.time() - self.start_time,
            "chunks_processed": self.chunks_processed,
            "bytes_received": self.bytes_received,
            "final_prediction": decision_summary.get("final_state", "UNKNOWN"),
            "final_probability": decision_summary.get("final_probability", 0.5),
            "avg_probability": decision_summary.get("avg_probability", 0.5),
            "stability": decision_summary.get("stability", 1.0)
        }
    
    async def flush_and_predict(self) -> Optional[Dict[str, Any]]:
        """Flush remaining audio and get final prediction."""
        final_chunk = self.chunker.flush()
        
        if final_chunk is not None and len(final_chunk) > 0:
            prediction = self.inference_engine.predict(final_chunk)
            decision = self.decision_engine.process(prediction['probability'])
            
            return {
                "type": "final_prediction",
                "session_id": self.session_id,
                "probability": round(prediction['probability'], 4),
                "label": decision['label'],
                "confidence": round(decision['confidence'], 4)
            }
        
        return None


@router.websocket("/ws/stream")
async def websocket_stream(
    websocket: WebSocket,
    sample_rate: int = Query(default=16000),
    threshold: Optional[float] = Query(default=None)
):
    """
    WebSocket endpoint for real-time audio streaming.
    
    Usage:
    ------
    1. Connect to ws://host:port/ws/stream
    2. Send audio as binary messages (float32, 16kHz, mono)
    3. Receive JSON predictions
    
    Query Parameters:
    ----------------
    - sample_rate: Input audio sample rate (default: 16000)
    - threshold: Detection threshold 0-1 (default: 0.5)
    
    Client Example (JavaScript):
    ---------------------------
    ```javascript
    const ws = new WebSocket('ws://localhost:8000/ws/stream');
    
    ws.onmessage = (event) => {
        const result = JSON.parse(event.data);
        console.log(`${result.label}: ${result.probability}`);
    };
    
    // Send audio chunks from microphone
    navigator.mediaDevices.getUserMedia({ audio: true })
        .then(stream => {
            const audioContext = new AudioContext({ sampleRate: 16000 });
            const source = audioContext.createMediaStreamSource(stream);
            const processor = audioContext.createScriptProcessor(4096, 1, 1);
            
            processor.onaudioprocess = (e) => {
                const audioData = e.inputBuffer.getChannelData(0);
                ws.send(audioData.buffer);
            };
            
            source.connect(processor);
            processor.connect(audioContext.destination);
        });
    ```
    """
    session_id = str(uuid.uuid4())[:8]
    
    # Accept connection
    await websocket.accept()
    logger.info(f"[{session_id}] WebSocket connected")
    
    # Create session
    session = WebSocketSession(
        websocket=websocket,
        session_id=session_id,
        sample_rate=sample_rate,
        threshold=threshold
    )
    
    # Send connection confirmation
    await session.send_json({
        "type": "connected",
        "session_id": session_id,
        "config": {
            "sample_rate": sample_rate,
            "chunk_duration": settings.audio.CHUNK_DURATION,
            "threshold": session.threshold
        }
    })
    
    try:
        while session.is_active:
            try:
                # Receive message (with timeout for heartbeat)
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=settings.server.WS_HEARTBEAT_INTERVAL
                )
                
                if message["type"] == "websocket.disconnect":
                    break
                
                if "bytes" in message:
                    # Binary audio data
                    result = await session.process_audio(message["bytes"])
                    if result:
                        await session.send_json(result)
                        
                elif "text" in message:
                    # JSON control message
                    try:
                        control_msg = json.loads(message["text"])
                        result = await session.handle_control_message(control_msg)
                        await session.send_json(result)
                    except json.JSONDecodeError:
                        await session.send_error("Invalid JSON message")
                        
            except asyncio.TimeoutError:
                # Send heartbeat
                await session.send_json({
                    "type": "heartbeat",
                    "session_id": session_id,
                    "timestamp": time.time()
                })
                
    except WebSocketDisconnect:
        logger.info(f"[{session_id}] WebSocket disconnected by client")
    except Exception as e:
        logger.error(f"[{session_id}] WebSocket error: {e}")
        try:
            await session.send_error(str(e))
        except:
            pass
    finally:
        # Flush and get final prediction
        try:
            final = await session.flush_and_predict()
            if final:
                await session.send_json(final)
            
            # Send session summary
            summary = await session.get_summary()
            await session.send_json(summary)
        except:
            pass
        
        logger.info(f"[{session_id}] Session ended: {session.chunks_processed} chunks processed")


@router.websocket("/ws/simple")
async def websocket_simple(websocket: WebSocket):
    """
    Simplified WebSocket endpoint for basic testing.
    
    Accepts base64-encoded audio in JSON messages.
    Useful for testing without binary WebSocket support.
    """
    import base64
    
    session_id = str(uuid.uuid4())[:8]
    await websocket.accept()
    
    processor = AudioProcessor()
    engine = InferenceEngine()
    
    await websocket.send_json({
        "type": "connected",
        "session_id": session_id
    })
    
    try:
        while True:
            data = await websocket.receive_json()
            
            if data.get("type") == "audio":
                # Decode base64 audio
                audio_b64 = data.get("audio", "")
                audio_bytes = base64.b64decode(audio_b64)
                audio = np.frombuffer(audio_bytes, dtype=np.float32)
                
                # Run inference
                result = engine.predict(audio)
                
                await websocket.send_json({
                    "type": "prediction",
                    "probability": round(result['probability'], 4),
                    "label": result['label'],
                    "latency_ms": round(result['latency_ms'], 2)
                })
                
            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                
    except WebSocketDisconnect:
        logger.info(f"[{session_id}] Simple WebSocket disconnected")


# Connection manager for multiple clients
class ConnectionManager:
    """
    Manages multiple WebSocket connections.
    
    Useful for broadcasting and monitoring active connections.
    """
    
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
    
    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[session_id] = websocket
    
    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
    
    async def broadcast(self, message: Dict[str, Any]):
        for websocket in self.active_connections.values():
            await websocket.send_json(message)
    
    @property
    def connection_count(self) -> int:
        return len(self.active_connections)


# Global connection manager
connection_manager = ConnectionManager()
