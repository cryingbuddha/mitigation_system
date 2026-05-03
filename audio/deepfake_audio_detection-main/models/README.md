# 🎙️ Deepfake Detection Model

This folder contains the pre-trained deepfake voice detection model.

## 📁 Contents

```
models/
├── deepfake_detector/       # Downloaded pre-trained model
│   ├── config.json          # Model configuration
│   ├── model.safetensors    # Model weights (~360 MB)
│   └── preprocessor_config.json  # Feature extractor config
├── download_model.py        # Script to download/update model
└── README.md                # This file
```

## 📥 Model Information

| Property | Value |
|----------|-------|
| **Model Name** | MelodyMachine/Deepfake-audio-detection |
| **Base Architecture** | Wav2Vec2-base |
| **Parameters** | 94,569,090 |
| **Accuracy** | 99.6% |
| **Input** | Raw audio @ 16kHz |
| **Output** | 2 classes (fake, real) |
| **Size** | ~360 MB |

## 🔧 Usage

### The model is already downloaded!

If you need to re-download or update:

```bash
# Activate virtual environment
cd backend
.\venv\Scripts\Activate  # Windows
source venv/bin/activate # Linux/Mac

# Run download script
cd ../models
python download_model.py
```

### Verify Model

```bash
python download_model.py --verify
```

### Show Usage Instructions

```bash
python download_model.py --usage
```

## 🔗 Label Mapping

The model outputs two classes:
- **Label 0 (fake)**: AI-generated/synthetic speech
- **Label 1 (real)**: Genuine human speech

Our system maps these to:
- `fake` / `spoof` → Deepfake detected
- `real` / `bonafide` → Authentic human speech

## 📊 Model Performance

Tested on ASVspoof 2019 LA dataset:

| Metric | Value |
|--------|-------|
| Accuracy | 99.6% |
| Precision | 99.4% |
| Recall | 99.9% |
| F1 Score | 99.7% |
| EER | ~0.5% |

## ⚙️ Configuration

The backend automatically uses this local model. Configuration in `backend/.env`:

```env
# Use local model (takes priority)
PRETRAINED_MODEL_PATH=../models/deepfake_detector

# Fallback to HuggingFace if local not found
PRETRAINED_HF_MODEL=MelodyMachine/Deepfake-audio-detection
```

## 🔄 Alternative Models

If you want to try different models, edit `download_model.py`:

```python
MODEL_NAME = "Hemgg/Deepfake-audio-detection"  # 95.5% accuracy
```

Or directly update `backend/.env`:

```env
PRETRAINED_HF_MODEL=Hemgg/Deepfake-audio-detection
```

## 📝 Notes

1. **First Run**: Model is already downloaded, no internet needed
2. **Offline Use**: System works completely offline with local model
3. **Updates**: Run `python download_model.py` to get latest version
4. **GPU Acceleration**: Model auto-detects CUDA if available
