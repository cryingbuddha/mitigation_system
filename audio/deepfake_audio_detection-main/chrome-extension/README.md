# Chrome Extension - Deepfake Detector

A Chrome extension for detecting deepfake audio using the Wav2Vec2 AI model.

## Installation

### 1. Load Extension in Chrome

1. Open Chrome and go to `chrome://extensions/`
2. Enable "Developer mode" (top right)
3. Click "Load unpacked"
4. Select the `chrome-extension` folder
5. The extension appears in your toolbar

### 2. Start the Backend Server

Keep the backend server running in a terminal:

```bash
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The extension connects to `http://localhost:8000` by default.

## Usage

### File Upload Analysis
1. Click the **Deepfake Detector** icon in your Chrome toolbar
2. Select an audio file (WAV, MP3, FLAC, OGG, M4A)
3. Click **Analyze Audio**
4. View the deepfake probability and confidence level

### Real-time Web Analysis
1. Navigate to any webpage with audio content
2. Look for the 🔍 button that appears on audio elements
3. Click the button to start real-time analysis
4. Watch live results update as audio is processed
5. Results show probability and processing latency

## Features

✅ **File Upload Analysis** - Upload any audio file and get instant deepfake detection  
✅ **Real-time Web Analysis** - Click the 🔍 button on web audio elements for live analysis  
✅ **Web Audio API Processing** - Automatic audio format conversion and resampling  
✅ **WebSocket Streaming** - Real-time analysis with live result updates  
✅ **Probability Meter** - Visual indicator of deepfake likelihood (0-100%)  
✅ **Confidence Levels** - Shows real/suspicious/deepfake classifications  
✅ **Custom Server URL** - Change backend server address in settings  
✅ **Server Status** - Displays connection status  

## Configuration

The extension stores the server URL in Chrome's local storage. To change it:

1. Open the extension popup
2. Edit the server URL at the bottom
3. Click "Test Connection"

## Results Interpretation

- **✅ REAL AUDIO** (0-30%): High confidence it's genuine
- **⚠️ SUSPICIOUS** (30-70%): Uncertain, needs human review
- **❌ DEEPFAKE** (70-100%): High confidence it's AI-generated

## Architecture

```
chrome-extension/
├── manifest.json       # Extension configuration
├── popup.html          # Extension UI
├── popup.js            # UI logic & backend communication
├── styles.css          # Styling
├── background.js       # Service worker
└── icons/              # Extension icons (16, 48, 128 px)
```

## Backend Requirements

The extension requires the FastAPI server running:

```bash
python app.py
# Server runs at http://localhost:8000
```

## Troubleshooting

### "Server offline" error
- Ensure `python app.py` is running
- Check the server URL is correct
- Click "Test Connection"

### Real-time analysis fails
- Ensure WebSocket connection is allowed (check extension permissions)
- Some audio formats may not be supported for live analysis
- Live streams cannot be analyzed in real-time (use file upload instead)
- Check browser console for Web Audio API errors

### Audio upload fails
- Ensure audio format is WAV, MP3, FLAC, OGG, or M4A
- Check file size (should be < 50MB)
- Verify backend is processing audio correctly

### Extension not loading
- Check Chrome version (requires Manifest V3 compatible)
- Ensure "Developer mode" is enabled in extensions page
- Try reloading with the refresh icon

## Future Enhancements

- [ ] Audio file history/caching
- [ ] Batch audio analysis
- [ ] Model switching (Wav2Vec2 variants)
- [ ] Local model inference with ONNX.js
- [ ] Results export to CSV
- [ ] Dark mode support
- [ ] Real-time audio stream analysis
