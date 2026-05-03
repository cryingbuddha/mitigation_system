"""
Audio Chunking Module
=====================

Handles segmentation of audio streams into overlapping chunks
for real-time inference.

Design Decisions:
----------------
1. CHUNK DURATION = 2.5 seconds
   - Long enough to capture speech patterns and prosody
   - Short enough for real-time processing (<400ms latency)
   - Optimal for Wav2Vec2 which was trained on similar lengths

2. OVERLAP = 0.5 seconds (20%)
   - Prevents information loss at chunk boundaries
   - Smooths predictions across chunks
   - Standard practice in audio processing

3. SLIDING WINDOW approach
   - Enables continuous streaming inference
   - Buffer management for memory efficiency
"""

import numpy as np
import torch
from typing import Iterator, Optional, List, Union, Tuple
from collections import deque
import logging

from ..config import settings

logger = logging.getLogger(__name__)


class AudioChunker:
    """
    Splits audio into overlapping chunks for batch processing.
    
    Usage:
    ------
    ```python
    chunker = AudioChunker(chunk_duration=2.5, overlap_duration=0.5)
    
    # Process a complete audio file
    for chunk in chunker.chunk_audio(audio):
        prediction = model.predict(chunk)
    ```
    """
    
    def __init__(
        self,
        chunk_duration: float = None,
        overlap_duration: float = None,
        sample_rate: int = None,
        min_chunk_ratio: float = 0.5
    ):
        """
        Initialize AudioChunker.
        
        Args:
            chunk_duration: Duration of each chunk in seconds
            overlap_duration: Overlap between chunks in seconds
            sample_rate: Audio sample rate in Hz
            min_chunk_ratio: Minimum chunk length ratio to include
        """
        self.sample_rate = sample_rate or settings.audio.SAMPLE_RATE
        self.chunk_duration = chunk_duration or settings.audio.CHUNK_DURATION
        self.overlap_duration = overlap_duration or settings.audio.OVERLAP_DURATION
        self.min_chunk_ratio = min_chunk_ratio
        
        # Calculate sample counts
        self.chunk_samples = int(self.sample_rate * self.chunk_duration)
        self.overlap_samples = int(self.sample_rate * self.overlap_duration)
        self.hop_samples = self.chunk_samples - self.overlap_samples
        
        logger.debug(
            f"AudioChunker initialized: "
            f"chunk={self.chunk_samples} samples ({self.chunk_duration}s), "
            f"overlap={self.overlap_samples} samples ({self.overlap_duration}s), "
            f"hop={self.hop_samples} samples"
        )
    
    def chunk_audio(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        pad_last: bool = True
    ) -> Iterator[torch.Tensor]:
        """
        Split audio into overlapping chunks.
        
        Args:
            audio: Audio waveform [samples]
            pad_last: Pad the last chunk if shorter than chunk_size
            
        Yields:
            Audio chunks of shape [chunk_samples]
        """
        # Convert to numpy for easier slicing
        if isinstance(audio, torch.Tensor):
            audio = audio.numpy()
        
        audio_length = len(audio)
        
        # Calculate number of chunks
        if audio_length < self.chunk_samples:
            # Single short chunk
            if pad_last:
                padded = np.zeros(self.chunk_samples, dtype=np.float32)
                padded[:audio_length] = audio
                yield torch.from_numpy(padded)
            else:
                yield torch.from_numpy(audio.astype(np.float32))
            return
        
        # Generate chunks with overlap
        position = 0
        while position < audio_length:
            end = position + self.chunk_samples
            
            if end <= audio_length:
                # Full chunk
                chunk = audio[position:end]
                yield torch.from_numpy(chunk.astype(np.float32))
            else:
                # Last partial chunk
                remaining = audio_length - position
                
                if remaining >= self.chunk_samples * self.min_chunk_ratio:
                    if pad_last:
                        padded = np.zeros(self.chunk_samples, dtype=np.float32)
                        padded[:remaining] = audio[position:]
                        yield torch.from_numpy(padded)
                    else:
                        yield torch.from_numpy(audio[position:].astype(np.float32))
            
            position += self.hop_samples
    
    def chunk_audio_batch(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        batch_size: int = None
    ) -> Iterator[torch.Tensor]:
        """
        Split audio into batches of chunks.
        
        Useful for batch inference on GPU.
        
        Args:
            audio: Audio waveform
            batch_size: Number of chunks per batch
            
        Yields:
            Batch of chunks [batch_size, chunk_samples]
        """
        batch_size = batch_size or settings.inference.BATCH_SIZE
        
        chunks = list(self.chunk_audio(audio))
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            yield torch.stack(batch)
    
    def get_chunk_count(self, audio_length: int) -> int:
        """Calculate number of chunks for given audio length."""
        if audio_length < self.chunk_samples:
            return 1
        
        return 1 + (audio_length - self.chunk_samples) // self.hop_samples + 1
    
    def get_chunk_timestamps(
        self,
        audio_length: int
    ) -> List[Tuple[float, float]]:
        """
        Get start and end timestamps for each chunk.
        
        Args:
            audio_length: Total audio length in samples
            
        Returns:
            List of (start_time, end_time) tuples in seconds
        """
        timestamps = []
        position = 0
        
        while position < audio_length:
            end = min(position + self.chunk_samples, audio_length)
            
            start_time = position / self.sample_rate
            end_time = end / self.sample_rate
            
            timestamps.append((start_time, end_time))
            
            position += self.hop_samples
            
            if end == audio_length:
                break
        
        return timestamps


class StreamingChunker:
    """
    Real-time audio chunker for streaming inference.
    
    Maintains an internal buffer and emits complete chunks
    as audio arrives.
    
    Usage:
    ------
    ```python
    chunker = StreamingChunker()
    
    # Simulate streaming audio
    for incoming_audio in audio_stream:
        chunks = chunker.add_audio(incoming_audio)
        for chunk in chunks:
            prediction = model.predict(chunk)
    
    # Get any remaining audio
    final_chunk = chunker.flush()
    ```
    
    Thread Safety:
    -------------
    Not thread-safe. Use with locking in multi-threaded scenarios.
    """
    
    def __init__(
        self,
        chunk_duration: float = None,
        overlap_duration: float = None,
        sample_rate: int = None
    ):
        """
        Initialize StreamingChunker.
        
        Args:
            chunk_duration: Duration of each chunk in seconds
            overlap_duration: Overlap between chunks in seconds
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate or settings.audio.SAMPLE_RATE
        self.chunk_duration = chunk_duration or settings.audio.CHUNK_DURATION
        self.overlap_duration = overlap_duration or settings.audio.OVERLAP_DURATION
        
        # Calculate sample counts
        self.chunk_samples = int(self.sample_rate * self.chunk_duration)
        self.overlap_samples = int(self.sample_rate * self.overlap_duration)
        self.hop_samples = self.chunk_samples - self.overlap_samples
        
        # Internal buffer
        self._buffer = deque()
        self._buffer_samples = 0
        
        # Tracking
        self._chunks_emitted = 0
        self._total_samples = 0
        
        logger.debug(
            f"StreamingChunker initialized: "
            f"chunk={self.chunk_samples}, hop={self.hop_samples}"
        )
    
    def add_audio(
        self,
        audio: Union[torch.Tensor, np.ndarray, bytes]
    ) -> List[torch.Tensor]:
        """
        Add audio to the buffer and return any complete chunks.
        
        Args:
            audio: Incoming audio samples or bytes
            
        Returns:
            List of complete chunks ready for inference
        """
        # Convert input to numpy array
        if isinstance(audio, bytes):
            audio = np.frombuffer(audio, dtype=np.float32)
        elif isinstance(audio, torch.Tensor):
            audio = audio.numpy()
        
        audio = audio.astype(np.float32)
        
        # Add to buffer
        self._buffer.append(audio)
        self._buffer_samples += len(audio)
        self._total_samples += len(audio)
        
        # Extract complete chunks
        chunks = []
        
        while self._buffer_samples >= self.chunk_samples:
            chunk = self._extract_chunk()
            chunks.append(chunk)
            self._chunks_emitted += 1
        
        return chunks
    
    def _extract_chunk(self) -> torch.Tensor:
        """Extract a complete chunk from the buffer."""
        # Concatenate buffer segments
        buffer_array = np.concatenate(list(self._buffer))
        
        # Extract chunk
        chunk = buffer_array[:self.chunk_samples].copy()
        
        # Keep overlap for next chunk
        remaining = buffer_array[self.hop_samples:]
        
        # Reset buffer
        self._buffer.clear()
        if len(remaining) > 0:
            self._buffer.append(remaining)
        self._buffer_samples = len(remaining)
        
        return torch.from_numpy(chunk)
    
    def flush(self, pad: bool = True) -> Optional[torch.Tensor]:
        """
        Flush remaining audio in buffer.
        
        Args:
            pad: Pad to full chunk size if needed
            
        Returns:
            Remaining audio as a chunk, or None if buffer empty
        """
        if self._buffer_samples == 0:
            return None
        
        # Concatenate remaining buffer
        buffer_array = np.concatenate(list(self._buffer))
        
        if pad and len(buffer_array) < self.chunk_samples:
            # Pad to full chunk size
            padded = np.zeros(self.chunk_samples, dtype=np.float32)
            padded[:len(buffer_array)] = buffer_array
            buffer_array = padded
        
        # Clear buffer
        self._buffer.clear()
        self._buffer_samples = 0
        
        return torch.from_numpy(buffer_array.astype(np.float32))
    
    def reset(self):
        """Reset the chunker state."""
        self._buffer.clear()
        self._buffer_samples = 0
        self._chunks_emitted = 0
        self._total_samples = 0
        logger.debug("StreamingChunker reset")
    
    @property
    def buffer_duration(self) -> float:
        """Current buffer duration in seconds."""
        return self._buffer_samples / self.sample_rate
    
    @property
    def total_duration(self) -> float:
        """Total audio duration processed in seconds."""
        return self._total_samples / self.sample_rate
    
    @property
    def chunks_emitted(self) -> int:
        """Number of chunks emitted so far."""
        return self._chunks_emitted
    
    def get_stats(self) -> dict:
        """Get chunker statistics."""
        return {
            'buffer_samples': self._buffer_samples,
            'buffer_duration': self.buffer_duration,
            'total_samples': self._total_samples,
            'total_duration': self.total_duration,
            'chunks_emitted': self._chunks_emitted
        }


class RingBufferChunker:
    """
    Memory-efficient chunker using a ring buffer.
    
    Better for long-running streaming sessions where
    deque-based approach might fragment memory.
    """
    
    def __init__(
        self,
        chunk_samples: int = None,
        hop_samples: int = None,
        max_buffer_seconds: float = 10.0,
        sample_rate: int = None
    ):
        self.sample_rate = sample_rate or settings.audio.SAMPLE_RATE
        self.chunk_samples = chunk_samples or settings.audio.chunk_samples
        self.hop_samples = hop_samples or settings.audio.hop_samples
        
        # Pre-allocate ring buffer
        max_samples = int(max_buffer_seconds * self.sample_rate)
        self._buffer = np.zeros(max_samples, dtype=np.float32)
        self._write_pos = 0
        self._read_pos = 0
        self._size = 0
        self._capacity = max_samples
    
    def add_audio(self, audio: np.ndarray) -> List[torch.Tensor]:
        """Add audio and return complete chunks."""
        chunks = []
        
        # Write to ring buffer
        for sample in audio:
            self._buffer[self._write_pos] = sample
            self._write_pos = (self._write_pos + 1) % self._capacity
            self._size = min(self._size + 1, self._capacity)
        
        # Extract complete chunks
        while self._size >= self.chunk_samples:
            chunk = self._extract_chunk()
            chunks.append(chunk)
        
        return chunks
    
    def _extract_chunk(self) -> torch.Tensor:
        """Extract chunk from ring buffer."""
        chunk = np.zeros(self.chunk_samples, dtype=np.float32)
        
        for i in range(self.chunk_samples):
            pos = (self._read_pos + i) % self._capacity
            chunk[i] = self._buffer[pos]
        
        # Advance read position by hop
        self._read_pos = (self._read_pos + self.hop_samples) % self._capacity
        self._size -= self.hop_samples
        
        return torch.from_numpy(chunk)
    
    def reset(self):
        """Reset buffer state."""
        self._write_pos = 0
        self._read_pos = 0
        self._size = 0
