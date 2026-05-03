"""
Audio Preprocessing Module
==========================

Handles all audio preprocessing required for deepfake detection:
- Resampling to 16kHz
- Normalization
- Format conversion
- Noise handling

Design Philosophy:
-----------------
1. CONSISTENCY: Wav2Vec2 expects 16kHz mono audio normalized to [-1, 1]
2. EFFICIENCY: Minimal processing for real-time use
3. ROBUSTNESS: Handle various input formats gracefully
"""

import numpy as np
import torch
from typing import Union, Tuple, Optional
from pathlib import Path
import io
import logging
from scipy import signal
from scipy.io import wavfile

from ..config import settings

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Audio preprocessing for deepfake detection.
    
    Handles:
    - Format conversion (bytes, file, numpy, torch)
    - Resampling to 16kHz
    - Mono conversion
    - Amplitude normalization
    - DC offset removal
    
    Usage:
    ------
    ```python
    processor = AudioProcessor()
    
    # From file
    audio = processor.load_file("speech.wav")
    
    # From bytes (e.g., from WebSocket)
    audio = processor.process_bytes(audio_bytes)
    
    # Preprocess any audio
    audio = processor.preprocess(raw_audio, sample_rate=44100)
    ```
    
    All outputs are:
    - torch.Tensor of shape [N_samples]
    - Normalized to [-1, 1]
    - 16kHz sample rate
    - Mono channel
    """
    
    def __init__(
        self,
        target_sample_rate: int = None,
        normalize: bool = True,
        remove_dc: bool = True,
        pre_emphasis: bool = False,
        pre_emphasis_coef: float = 0.97
    ):
        self.target_sample_rate = target_sample_rate or settings.audio.SAMPLE_RATE
        self.normalize = normalize
        self.remove_dc = remove_dc
        self.pre_emphasis = pre_emphasis
        self.pre_emphasis_coef = pre_emphasis_coef
        
        logger.debug(f"AudioProcessor initialized (target_sr={self.target_sample_rate})")
    
    def load_file(self, file_path: Union[str, Path]) -> torch.Tensor:
        """
        Load and preprocess audio from file.
        
        Supports: WAV, MP3, FLAC, OGG (via soundfile/librosa)
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Preprocessed audio tensor [N_samples]
        """
        import soundfile as sf
        
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Try soundfile first (supports WAV, FLAC, OGG)
        try:
            audio, sample_rate = sf.read(str(file_path), dtype='float32')
            waveform = torch.from_numpy(audio)
            
            # Handle stereo - soundfile returns (samples, channels)
            if waveform.dim() == 2:
                waveform = waveform.T  # Convert to (channels, samples)
            else:
                waveform = waveform.unsqueeze(0)  # Add channel dim
                
        except Exception as sf_error:
            # Fallback to librosa for MP3 and other formats
            try:
                import librosa
                audio, sample_rate = librosa.load(str(file_path), sr=None, mono=False)
                waveform = torch.from_numpy(audio)
                
                if waveform.dim() == 1:
                    waveform = waveform.unsqueeze(0)
                    
            except Exception as lr_error:
                raise ValueError(f"Could not load audio file: {file_path}. Errors: {sf_error}, {lr_error}")
        
        # Convert to mono and preprocess
        return self.preprocess(waveform, sample_rate)
    
    def process_bytes(
        self,
        audio_bytes: bytes,
        sample_rate: int = None,
        format: str = 'wav'
    ) -> torch.Tensor:
        """
        Process audio from raw bytes.
        
        Useful for WebSocket streaming where audio arrives as bytes.
        
        Args:
            audio_bytes: Raw audio bytes
            sample_rate: Sample rate of input audio
            format: Audio format ('wav', 'raw', 'pcm16')
            
        Returns:
            Preprocessed audio tensor [N_samples]
        """
        sample_rate = sample_rate or self.target_sample_rate
        
        if format == 'wav':
            # Parse WAV header
            return self._process_wav_bytes(audio_bytes)
        elif format in ['raw', 'pcm16']:
            # Raw PCM16 audio
            return self._process_pcm16_bytes(audio_bytes, sample_rate)
        elif format == 'float32':
            # Raw float32 audio
            return self._process_float32_bytes(audio_bytes, sample_rate)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _process_wav_bytes(self, audio_bytes: bytes) -> torch.Tensor:
        """Process WAV format bytes."""
        import soundfile as sf
        
        # Load from bytes
        buffer = io.BytesIO(audio_bytes)
        audio, sample_rate = sf.read(buffer, dtype='float32')
        waveform = torch.from_numpy(audio)
        
        if waveform.dim() == 2:
            waveform = waveform.T
        else:
            waveform = waveform.unsqueeze(0)
        
        return self.preprocess(waveform, sample_rate)
    
    def _process_pcm16_bytes(self, audio_bytes: bytes, sample_rate: int) -> torch.Tensor:
        """Process raw PCM16 bytes."""
        # Convert bytes to numpy array
        audio = np.frombuffer(audio_bytes, dtype=np.int16)
        
        # Normalize to [-1, 1]
        audio = audio.astype(np.float32) / 32768.0
        
        # Convert to tensor and preprocess
        waveform = torch.from_numpy(audio)
        return self.preprocess(waveform, sample_rate)
    
    def _process_float32_bytes(self, audio_bytes: bytes, sample_rate: int) -> torch.Tensor:
        """Process raw float32 bytes."""
        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        waveform = torch.from_numpy(audio)
        return self.preprocess(waveform, sample_rate)
    
    def preprocess(
        self,
        audio: Union[torch.Tensor, np.ndarray],
        sample_rate: int
    ) -> torch.Tensor:
        """
        Preprocess audio for model input.
        
        Steps:
        1. Convert to tensor
        2. Convert to mono
        3. Resample to 16kHz
        4. Remove DC offset
        5. Normalize amplitude
        6. Apply pre-emphasis (optional)
        
        Args:
            audio: Audio waveform [channels, samples] or [samples]
            sample_rate: Input sample rate
            
        Returns:
            Preprocessed audio [samples]
        """
        # Convert to tensor if needed
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio).float()
        
        audio = audio.float()
        
        # Ensure correct shape [channels, samples]
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Convert to mono (average channels)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        
        # Resample if needed
        if sample_rate != self.target_sample_rate:
            audio = self._resample(audio, sample_rate, self.target_sample_rate)
        
        # Remove batch dimension
        audio = audio.squeeze(0)
        
        # Remove DC offset
        if self.remove_dc:
            audio = audio - audio.mean()
        
        # Normalize
        if self.normalize:
            audio = self._normalize(audio)
        
        # Pre-emphasis
        if self.pre_emphasis:
            audio = self._apply_pre_emphasis(audio)
        
        return audio
    
    def _resample(
        self,
        audio: torch.Tensor,
        orig_sr: int,
        target_sr: int
    ) -> torch.Tensor:
        """Resample audio to target sample rate."""
        import torchaudio.transforms as T
        
        resampler = T.Resample(orig_freq=orig_sr, new_freq=target_sr)
        return resampler(audio)
    
    def _normalize(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Normalize audio to [-1, 1] range.
        
        Uses peak normalization to preserve dynamic range.
        """
        max_val = audio.abs().max()
        
        if max_val > 0:
            audio = audio / max_val
        
        return audio
    
    def _apply_pre_emphasis(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Apply pre-emphasis filter.
        
        Pre-emphasis boosts high frequencies, which can help
        with certain types of deepfake artifacts.
        
        y[n] = x[n] - coef * x[n-1]
        """
        # Convert to numpy for filtering
        audio_np = audio.numpy()
        
        # Apply filter
        emphasized = np.append(
            audio_np[0], 
            audio_np[1:] - self.pre_emphasis_coef * audio_np[:-1]
        )
        
        return torch.from_numpy(emphasized).float()
    
    def trim_silence(
        self,
        audio: torch.Tensor,
        threshold_db: float = -40,
        frame_length: int = 2048,
        hop_length: int = 512
    ) -> torch.Tensor:
        """
        Trim silence from beginning and end of audio.
        
        Args:
            audio: Audio tensor [samples]
            threshold_db: Silence threshold in dB
            frame_length: Analysis frame length
            hop_length: Hop between frames
            
        Returns:
            Trimmed audio tensor
        """
        # Convert threshold from dB to amplitude
        threshold = 10 ** (threshold_db / 20)
        
        # Compute frame energies
        audio_np = audio.numpy()
        num_frames = 1 + (len(audio_np) - frame_length) // hop_length
        
        energies = np.array([
            np.sqrt(np.mean(audio_np[i*hop_length:i*hop_length+frame_length]**2))
            for i in range(num_frames)
        ])
        
        # Find non-silent regions
        non_silent = energies > threshold
        
        if not non_silent.any():
            return audio
        
        # Find start and end
        start_frame = np.argmax(non_silent)
        end_frame = len(non_silent) - np.argmax(non_silent[::-1])
        
        start_sample = start_frame * hop_length
        end_sample = min(end_frame * hop_length + frame_length, len(audio_np))
        
        return audio[start_sample:end_sample]
    
    def validate_audio(self, audio: torch.Tensor) -> Tuple[bool, str]:
        """
        Validate audio for model input.
        
        Checks:
        - Length (minimum 0.5s, maximum 30s)
        - Amplitude (not silent, not clipped)
        - NaN/Inf values
        
        Args:
            audio: Audio tensor [samples]
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check for NaN/Inf
        if torch.isnan(audio).any() or torch.isinf(audio).any():
            return False, "Audio contains NaN or Inf values"
        
        # Check length
        duration = len(audio) / self.target_sample_rate
        
        if duration < 0.5:
            return False, f"Audio too short ({duration:.2f}s < 0.5s minimum)"
        
        if duration > 30:
            return False, f"Audio too long ({duration:.2f}s > 30s maximum)"
        
        # Check for silence
        rms = torch.sqrt(torch.mean(audio ** 2))
        if rms < 0.001:
            return False, "Audio appears to be silent"
        
        # Check for clipping
        clipping_ratio = (audio.abs() > 0.99).float().mean()
        if clipping_ratio > 0.1:
            return False, f"Audio appears clipped ({clipping_ratio*100:.1f}% samples)"
        
        return True, "OK"


def convert_sample_rate(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int
) -> np.ndarray:
    """
    Resample audio using scipy (no torch dependency).
    
    Useful for lightweight preprocessing.
    """
    if orig_sr == target_sr:
        return audio
    
    # Calculate new length
    duration = len(audio) / orig_sr
    new_length = int(duration * target_sr)
    
    # Resample
    return signal.resample(audio, new_length)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to [-1, 1] range."""
    max_val = np.abs(audio).max()
    
    if max_val > 0:
        return audio / max_val
    
    return audio
