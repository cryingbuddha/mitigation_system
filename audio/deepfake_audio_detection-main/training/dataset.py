"""
ASVspoof Dataset Loader
=======================

Loads and processes the ASVspoof 2019 Logical Access dataset
for training the deepfake detection classifier.

ASVspoof 2019 LA Dataset Structure:
----------------------------------
LA/
├── ASVspoof2019_LA_train/
│   └── flac/
│       ├── LA_T_1000137.flac
│       ├── LA_T_1000147.flac
│       └── ...
├── ASVspoof2019_LA_dev/
│   └── flac/
│       └── ...
├── ASVspoof2019_LA_eval/
│   └── flac/
│       └── ...
├── ASVspoof2019_LA_cm_protocols/
│   ├── ASVspoof2019.LA.cm.train.trn.txt
│   ├── ASVspoof2019.LA.cm.dev.trl.txt
│   └── ASVspoof2019.LA.cm.eval.trl.txt
└── ...

Protocol File Format:
--------------------
SPEAKER_ID AUDIO_FILE_ID - ATTACK_TYPE LABEL
LA_0079 LA_T_1138215 - - bonafide
LA_0079 LA_T_1000137 - A01 spoof

Labels:
-------
- bonafide: Real/genuine speech
- spoof: Fake/synthesized speech

Attack Types:
------------
A01-A06: Training attacks (various TTS/VC systems)
A07-A19: Evaluation attacks (unseen during training)
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ASVspoofSample:
    """Single sample from ASVspoof dataset."""
    speaker_id: str
    audio_id: str
    attack_type: str  # '-' for bonafide, 'A01'-'A19' for spoof
    label: str  # 'bonafide' or 'spoof'
    file_path: Path
    
    @property
    def is_fake(self) -> bool:
        return self.label == 'spoof'
    
    @property
    def label_int(self) -> int:
        return 1 if self.is_fake else 0


class ASVspoofDataset(Dataset):
    """
    PyTorch Dataset for ASVspoof 2019 Logical Access.
    
    Usage:
    ------
    ```python
    dataset = ASVspoofDataset(
        root_dir="/path/to/LA",
        partition="train",
        sample_rate=16000,
        max_duration=4.0
    )
    
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    for batch in dataloader:
        audio, labels = batch
        # audio: [B, max_samples]
        # labels: [B]
    ```
    """
    
    def __init__(
        self,
        root_dir: str,
        partition: str = "train",  # train, dev, eval
        sample_rate: int = 16000,
        max_duration: float = 4.0,
        min_duration: float = 1.0,
        augment: bool = False,
        attack_types: Optional[List[str]] = None
    ):
        """
        Initialize ASVspoof dataset.
        
        Args:
            root_dir: Path to LA directory containing audio and protocols
            partition: Dataset partition (train/dev/eval)
            sample_rate: Target sample rate
            max_duration: Maximum audio duration in seconds
            min_duration: Minimum audio duration in seconds
            augment: Apply data augmentation
            attack_types: Filter specific attack types (None = all)
        """
        self.root_dir = Path(root_dir)
        self.partition = partition
        self.sample_rate = sample_rate
        self.max_samples = int(max_duration * sample_rate)
        self.min_samples = int(min_duration * sample_rate)
        self.augment = augment
        self.attack_types = attack_types
        
        # Validate root directory
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root_dir}")
        
        # Load protocol and samples
        self.samples = self._load_protocol()
        
        # Log statistics
        self._log_statistics()
    
    def _load_protocol(self) -> List[ASVspoofSample]:
        """Load protocol file and create sample list."""
        
        # Determine protocol file path
        protocol_mapping = {
            "train": "ASVspoof2019.LA.cm.train.trn.txt",
            "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
            "eval": "ASVspoof2019.LA.cm.eval.trl.txt"
        }
        
        protocol_dir = self.root_dir / "ASVspoof2019_LA_cm_protocols"
        protocol_file = protocol_dir / protocol_mapping[self.partition]
        
        if not protocol_file.exists():
            raise FileNotFoundError(f"Protocol file not found: {protocol_file}")
        
        # Determine audio directory
        audio_dir_mapping = {
            "train": "ASVspoof2019_LA_train",
            "dev": "ASVspoof2019_LA_dev",
            "eval": "ASVspoof2019_LA_eval"
        }
        
        audio_dir = self.root_dir / audio_dir_mapping[self.partition] / "flac"
        
        if not audio_dir.exists():
            raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
        
        # Parse protocol file
        samples = []
        
        with open(protocol_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                
                if len(parts) < 5:
                    continue
                
                speaker_id = parts[0]
                audio_id = parts[1]
                # parts[2] is '-' (placeholder)
                attack_type = parts[3]  # '-' for bonafide, 'A01'-'A19' for spoof
                label = parts[4]  # 'bonafide' or 'spoof'
                
                # Filter by attack type if specified
                if self.attack_types and attack_type not in self.attack_types:
                    if attack_type != '-':  # Always include bonafide
                        continue
                
                # Construct file path
                file_path = audio_dir / f"{audio_id}.flac"
                
                if not file_path.exists():
                    logger.warning(f"Audio file not found: {file_path}")
                    continue
                
                samples.append(ASVspoofSample(
                    speaker_id=speaker_id,
                    audio_id=audio_id,
                    attack_type=attack_type,
                    label=label,
                    file_path=file_path
                ))
        
        logger.info(f"Loaded {len(samples)} samples from {self.partition} partition")
        return samples
    
    def _log_statistics(self):
        """Log dataset statistics."""
        bonafide_count = sum(1 for s in self.samples if not s.is_fake)
        spoof_count = sum(1 for s in self.samples if s.is_fake)
        
        logger.info(f"Dataset Statistics ({self.partition}):")
        logger.info(f"  Total samples: {len(self.samples)}")
        logger.info(f"  Bonafide: {bonafide_count} ({bonafide_count/len(self.samples)*100:.1f}%)")
        logger.info(f"  Spoof: {spoof_count} ({spoof_count/len(self.samples)*100:.1f}%)")
        
        # Attack type distribution
        attack_counts = {}
        for s in self.samples:
            attack_counts[s.attack_type] = attack_counts.get(s.attack_type, 0) + 1
        
        logger.info(f"  Attack types: {attack_counts}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single sample.
        
        Returns:
            Tuple of (audio, label)
            - audio: Tensor of shape [max_samples]
            - label: 0 (real) or 1 (fake)
        """
        sample = self.samples[idx]
        
        # Load audio
        waveform, orig_sr = torchaudio.load(str(sample.file_path))
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)
        
        # Resample if needed
        if orig_sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(orig_sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Apply augmentation if enabled
        if self.augment and self.partition == 'train':
            waveform = self._augment(waveform)
        
        # Pad or truncate to fixed length
        if len(waveform) > self.max_samples:
            # Random crop
            start = np.random.randint(0, len(waveform) - self.max_samples)
            waveform = waveform[start:start + self.max_samples]
        elif len(waveform) < self.max_samples:
            # Pad with zeros
            padding = self.max_samples - len(waveform)
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        
        # Normalize
        waveform = waveform / (waveform.abs().max() + 1e-8)
        
        return waveform, sample.label_int
    
    def _augment(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation."""
        
        # Random gain (volume change)
        if np.random.random() < 0.5:
            gain = np.random.uniform(0.8, 1.2)
            waveform = waveform * gain
        
        # Add noise
        if np.random.random() < 0.3:
            noise_level = np.random.uniform(0.001, 0.01)
            noise = torch.randn_like(waveform) * noise_level
            waveform = waveform + noise
        
        return waveform
    
    def get_sample_info(self, idx: int) -> Dict[str, Any]:
        """Get detailed information about a sample."""
        sample = self.samples[idx]
        return {
            'speaker_id': sample.speaker_id,
            'audio_id': sample.audio_id,
            'attack_type': sample.attack_type,
            'label': sample.label,
            'is_fake': sample.is_fake,
            'file_path': str(sample.file_path)
        }


def create_dataloaders(
    root_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    sample_rate: int = 16000,
    max_duration: float = 4.0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, dev, and eval dataloaders.
    
    Args:
        root_dir: Path to LA directory
        batch_size: Batch size
        num_workers: Number of data loading workers
        sample_rate: Target sample rate
        max_duration: Maximum audio duration
        
    Returns:
        Tuple of (train_loader, dev_loader, eval_loader)
    """
    
    # Create datasets
    train_dataset = ASVspoofDataset(
        root_dir=root_dir,
        partition="train",
        sample_rate=sample_rate,
        max_duration=max_duration,
        augment=True
    )
    
    dev_dataset = ASVspoofDataset(
        root_dir=root_dir,
        partition="dev",
        sample_rate=sample_rate,
        max_duration=max_duration,
        augment=False
    )
    
    eval_dataset = ASVspoofDataset(
        root_dir=root_dir,
        partition="eval",
        sample_rate=sample_rate,
        max_duration=max_duration,
        augment=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, dev_loader, eval_loader


# For testing
if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    if len(sys.argv) < 2:
        print("Usage: python dataset.py /path/to/LA")
        sys.exit(1)
    
    root_dir = sys.argv[1]
    
    # Test dataset loading
    dataset = ASVspoofDataset(root_dir, partition="train")
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test sample loading
    audio, label = dataset[0]
    print(f"Audio shape: {audio.shape}")
    print(f"Label: {label}")
    print(f"Sample info: {dataset.get_sample_info(0)}")
