"""
Training Script for Deepfake Detection Classifier
==================================================

Trains only the lightweight classifier head on top of frozen Wav2Vec2.

Key Design Decisions:
--------------------
1. FROZEN BACKBONE: Wav2Vec2 weights are never updated
2. LIGHTWEIGHT HEAD: Only ~200K trainable parameters
3. WEIGHTED LOSS: Handle class imbalance in ASVspoof
4. EARLY STOPPING: Prevent overfitting on small dataset
5. LEARNING RATE WARMUP: Stable training start

Expected Training Time:
----------------------
- ASVspoof 2019 LA Train: ~25,000 samples
- Batch size 32: ~780 iterations per epoch
- Time per epoch (CPU): ~30-60 minutes
- Time per epoch (GPU): ~5-10 minutes
- Total epochs: 10-20
- Total time: 2-4 hours (CPU) / 30-60 mins (GPU)

Usage:
------
python train.py \
    --data_dir /path/to/LA \
    --output_dir ./models \
    --epochs 15 \
    --batch_size 32 \
    --learning_rate 1e-4
"""

import os
import sys
import argparse
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import numpy as np
from tqdm import tqdm

# Add backend to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.ml.model import DeepfakeDetector, count_parameters
from app.config import settings

from dataset import ASVspoofDataset, create_dataloaders
from evaluate import (
    compute_metrics, 
    compute_eer, 
    plot_roc_curve, 
    plot_det_curve,
    plot_training_history
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer for the deepfake detection classifier.
    
    Handles:
    - Training loop with progress tracking
    - Validation and early stopping
    - Checkpoint saving/loading
    - Metrics logging
    """
    
    def __init__(
        self,
        model: DeepfakeDetector,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cpu",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        class_weights: Optional[torch.Tensor] = None,
        output_dir: str = "./models",
        early_stopping_patience: int = 5,
        warmup_epochs: int = 2
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function with optional class weights
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
        
        # Optimizer - only for trainable parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler with warmup
        self.warmup_epochs = warmup_epochs
        warmup_scheduler = LinearLR(
            self.optimizer, 
            start_factor=0.1, 
            end_factor=1.0, 
            total_iters=warmup_epochs
        )
        main_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=50,  # Will be updated based on actual epochs
            eta_min=1e-6
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_epochs]
        )
        
        # Early stopping
        self.early_stopping_patience = early_stopping_patience
        self.best_val_loss = float('inf')
        self.best_val_eer = float('inf')
        self.patience_counter = 0
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_eer': [],
            'learning_rate': []
        }
        
        # Log configuration
        param_counts = count_parameters(model)
        logger.info("=" * 60)
        logger.info("TRAINING CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"Device: {device}")
        logger.info(f"Total parameters: {param_counts['total']:,}")
        logger.info(f"Trainable parameters: {param_counts['trainable']:,}")
        logger.info(f"Frozen parameters: {param_counts['frozen']:,}")
        logger.info(f"Learning rate: {learning_rate}")
        logger.info(f"Weight decay: {weight_decay}")
        logger.info(f"Warmup epochs: {warmup_epochs}")
        logger.info(f"Early stopping patience: {early_stopping_patience}")
        logger.info(f"Output directory: {output_dir}")
        logger.info("=" * 60)
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        
        for batch_idx, (audio, labels) in enumerate(pbar):
            audio = audio.to(self.device)
            labels = labels.float().to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(audio)
            logits = outputs['logits'].squeeze(-1)
            
            # Compute loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                max_norm=1.0
            )
            
            self.optimizer.step()
            
            # Track loss
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        
        all_probs = []
        all_labels = []
        total_loss = 0
        num_batches = 0
        
        for audio, labels in tqdm(self.val_loader, desc="Validating", leave=False):
            audio = audio.to(self.device)
            labels = labels.float().to(self.device)
            
            # Forward pass
            outputs = self.model(audio)
            logits = outputs['logits'].squeeze(-1)
            probs = outputs['probability'].squeeze(-1)
            
            # Compute loss
            loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Collect predictions
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        # Convert to numpy
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        # Compute metrics
        metrics = compute_metrics(all_labels, all_probs)
        metrics['loss'] = total_loss / num_batches
        
        return metrics
    
    def train(self, epochs: int) -> Dict[str, Any]:
        """
        Full training loop.
        
        Args:
            epochs: Number of training epochs
            
        Returns:
            Training summary dictionary
        """
        logger.info(f"Starting training for {epochs} epochs")
        
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['val_eer'].append(val_metrics['eer'])
            self.history['learning_rate'].append(current_lr)
            
            epoch_time = time.time() - epoch_start
            
            # Log progress
            logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.2%} | "
                f"Val EER: {val_metrics['eer']:.2%} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s"
            )
            
            # Check for improvement
            improved = False
            
            if val_metrics['eer'] < self.best_val_eer:
                self.best_val_eer = val_metrics['eer']
                improved = True
                logger.info(f"  ✓ New best EER: {self.best_val_eer:.2%}")
            
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                improved = True
            
            if improved:
                self.patience_counter = 0
                self.save_checkpoint(epoch, val_metrics, is_best=True)
            else:
                self.patience_counter += 1
                
                if self.patience_counter >= self.early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                    break
            
            # Save periodic checkpoint
            if epoch % 5 == 0:
                self.save_checkpoint(epoch, val_metrics, is_best=False)
        
        total_time = time.time() - start_time
        
        # Generate plots
        self._save_plots()
        
        # Save final model
        self.save_final_model()
        
        # Summary
        summary = {
            'total_epochs': epoch,
            'total_time_seconds': total_time,
            'best_val_eer': self.best_val_eer,
            'best_val_loss': self.best_val_loss,
            'final_train_loss': self.history['train_loss'][-1],
            'final_val_loss': self.history['val_loss'][-1],
            'final_val_accuracy': self.history['val_accuracy'][-1],
            'history': self.history
        }
        
        # Save summary
        with open(self.output_dir / "training_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total time: {total_time/60:.1f} minutes")
        logger.info(f"Best validation EER: {self.best_val_eer:.2%}")
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        logger.info(f"Model saved to: {self.output_dir}")
        logger.info("=" * 60)
        
        return summary
    
    def save_checkpoint(
        self, 
        epoch: int, 
        metrics: Dict[str, float], 
        is_best: bool = False
    ):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_config': self.model.config,
            'classifier_state_dict': self.model.classifier.state_dict(),
            'attention_pooling_state_dict': self.model.attention_pooling.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'history': self.history
        }
        
        if is_best:
            path = self.output_dir / "best_model.pt"
            torch.save(checkpoint, path)
            logger.info(f"  Saved best model checkpoint")
        else:
            path = self.output_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(checkpoint, path)
    
    def save_final_model(self):
        """Save final model (classifier only) for inference."""
        self.model.save_classifier(str(self.output_dir / "classifier_final.pt"))
    
    def _save_plots(self):
        """Save training visualization plots."""
        try:
            # Training curves
            plot_training_history(
                self.history,
                save_path=str(self.output_dir / "training_curves.png")
            )
            logger.info("Saved training curves")
        except Exception as e:
            logger.warning(f"Failed to save plots: {e}")
    
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cpu",
        **kwargs
    ) -> 'Trainer':
        """Resume training from checkpoint."""
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Create model
        model = DeepfakeDetector(**checkpoint['model_config'])
        model.classifier.load_state_dict(checkpoint['classifier_state_dict'])
        model.attention_pooling.load_state_dict(checkpoint['attention_pooling_state_dict'])
        
        # Create trainer
        trainer = cls(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            **kwargs
        )
        
        # Restore optimizer and scheduler
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.history = checkpoint['history']
        
        logger.info(f"Resumed from epoch {checkpoint['epoch']}")
        
        return trainer


def compute_class_weights(train_loader: DataLoader) -> torch.Tensor:
    """
    Compute class weights for imbalanced dataset.
    
    Returns:
        Weight for positive class (spoof)
    """
    bonafide_count = 0
    spoof_count = 0
    
    for _, labels in train_loader:
        bonafide_count += (labels == 0).sum().item()
        spoof_count += (labels == 1).sum().item()
    
    # Weight is ratio of majority to minority class
    weight = bonafide_count / spoof_count if spoof_count > 0 else 1.0
    
    logger.info(f"Class distribution: bonafide={bonafide_count}, spoof={spoof_count}")
    logger.info(f"Positive class weight: {weight:.2f}")
    
    return torch.tensor([weight])


def main():
    parser = argparse.ArgumentParser(
        description="Train deepfake detection classifier on ASVspoof"
    )
    
    # Data arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to ASVspoof LA directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models",
        help="Output directory for models and logs"
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay"
    )
    parser.add_argument(
        "--max_duration",
        type=float,
        default=4.0,
        help="Maximum audio duration in seconds"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers"
    )
    
    # Model arguments
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=256,
        help="Classifier hidden dimension"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout probability"
    )
    
    # Other arguments
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for training"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    logger.info(f"Using device: {device}")
    
    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save arguments
    with open(output_dir / "args.json", 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Create dataloaders
    logger.info("Loading dataset...")
    train_loader, val_loader, _ = create_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sample_rate=16000,
        max_duration=args.max_duration
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    
    # Compute class weights
    class_weights = compute_class_weights(train_loader)
    
    # Create model
    logger.info("Creating model...")
    model = DeepfakeDetector(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_backbone=True
    )
    
    # Create trainer
    if args.resume:
        trainer = Trainer.from_checkpoint(
            checkpoint_path=args.resume,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            class_weights=class_weights,
            output_dir=str(output_dir)
        )
    else:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            class_weights=class_weights,
            output_dir=str(output_dir)
        )
    
    # Train
    summary = trainer.train(args.epochs)
    
    logger.info("Training complete!")
    return summary


if __name__ == "__main__":
    main()
