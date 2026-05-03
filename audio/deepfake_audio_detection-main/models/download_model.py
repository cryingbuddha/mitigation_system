"""
Download Pre-trained Deepfake Detection Model from HuggingFace Hub

This script downloads the MelodyMachine/Deepfake-audio-detection model
and saves it locally to the models folder for offline use.

Usage:
    python download_model.py
"""

import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

def download_model():
    """Download and save the pre-trained model locally."""
    
    print("=" * 60)
    print("Deepfake Voice Detection - Model Downloader")
    print("=" * 60)
    
    try:
        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
        print("\n✓ Transformers library loaded successfully")
    except ImportError:
        print("\n✗ Error: transformers library not installed")
        print("  Run: pip install transformers")
        return False
    
    # Model configuration
    MODEL_NAME = "MelodyMachine/Deepfake-audio-detection"
    SAVE_DIR = Path(__file__).parent / "deepfake_detector"
    
    print(f"\n📥 Downloading model: {MODEL_NAME}")
    print(f"📁 Save location: {SAVE_DIR}")
    print("\nThis may take a few minutes depending on your internet speed...")
    print("Model size: ~360 MB\n")
    
    try:
        # Download and load the model
        print("Step 1/4: Downloading model weights...")
        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True
        )
        print("✓ Model weights downloaded")
        
        # Download and load the feature extractor
        print("\nStep 2/4: Downloading feature extractor...")
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True
        )
        print("✓ Feature extractor downloaded")
        
        # Create save directory
        print(f"\nStep 3/4: Creating directory {SAVE_DIR}...")
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        print("✓ Directory created")
        
        # Save locally
        print("\nStep 4/4: Saving model locally...")
        model.save_pretrained(SAVE_DIR)
        feature_extractor.save_pretrained(SAVE_DIR)
        print("✓ Model saved successfully")
        
        # Verify files
        print("\n" + "=" * 60)
        print("📂 Downloaded files:")
        print("=" * 60)
        for file in sorted(SAVE_DIR.iterdir()):
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"  • {file.name} ({size_mb:.2f} MB)")
        
        total_size = sum(f.stat().st_size for f in SAVE_DIR.iterdir()) / (1024 * 1024)
        print(f"\n📊 Total size: {total_size:.2f} MB")
        
        print("\n" + "=" * 60)
        print("✅ MODEL DOWNLOAD COMPLETE!")
        print("=" * 60)
        print(f"\nModel saved to: {SAVE_DIR.absolute()}")
        print("\nYou can now use the model offline.")
        print("Update your .env file:")
        print(f'  PRETRAINED_MODEL_PATH="{SAVE_DIR.absolute()}"')
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading model: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_model():
    """Verify the downloaded model works correctly."""
    
    SAVE_DIR = Path(__file__).parent / "deepfake_detector"
    
    if not SAVE_DIR.exists():
        print("\n✗ Model not found. Run download first.")
        return False
    
    print("\n" + "=" * 60)
    print("🔍 Verifying downloaded model...")
    print("=" * 60)
    
    try:
        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
        import torch
        import numpy as np
        
        # Load from local path
        print("\nStep 1/3: Loading model from local path...")
        model = Wav2Vec2ForSequenceClassification.from_pretrained(SAVE_DIR)
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(SAVE_DIR)
        print("✓ Model loaded from local path")
        
        # Test inference
        print("\nStep 2/3: Running test inference...")
        model.eval()
        
        # Create dummy audio (1 second of silence)
        dummy_audio = np.zeros(16000, dtype=np.float32)
        inputs = feature_extractor(
            dummy_audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
        
        print("✓ Test inference successful")
        
        # Show model info
        print("\nStep 3/3: Model information...")
        print(f"  • Input: Raw audio waveform @ 16kHz")
        print(f"  • Output classes: {model.config.num_labels}")
        print(f"  • Labels: {model.config.id2label}")
        print(f"  • Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        print("\n" + "=" * 60)
        print("✅ MODEL VERIFICATION COMPLETE!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def show_usage():
    """Show usage instructions."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║       DEEPFAKE DETECTION MODEL - LOCAL USAGE GUIDE           ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  After downloading, update your configuration:               ║
║                                                              ║
║  Option 1: Update backend/app/config.py                      ║
║  ──────────────────────────────────────                      ║
║  PRETRAINED_MODEL_PATH = "models/deepfake_detector"          ║
║                                                              ║
║  Option 2: Update backend/.env                               ║
║  ────────────────────────────                                ║
║  PRETRAINED_MODEL_PATH=models/deepfake_detector              ║
║                                                              ║
║  The system will now use the local model instead of          ║
║  downloading from HuggingFace on each startup.               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Download and manage the deepfake detection model"
    )
    parser.add_argument(
        "--verify", 
        action="store_true",
        help="Verify the downloaded model works correctly"
    )
    parser.add_argument(
        "--usage",
        action="store_true", 
        help="Show usage instructions"
    )
    
    args = parser.parse_args()
    
    if args.verify:
        verify_model()
    elif args.usage:
        show_usage()
    else:
        success = download_model()
        if success:
            verify_model()
            show_usage()
