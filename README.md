# Unified AI Threat Detection & Mitigation System

## Overview
This is our major project on **Unified AI Threat Detection & Mitigation**. With the rise of deepfakes and AI-generated scams, we built this system to detect and flag malicious content across multiple modalities. 

It uses various AI models to scan and analyze:
- **Audio:** Deepfake voice detection (Wav2Vec2)
- **Video & Image:** Deepfake face/pixel manipulation detection
- **Text:** Phishing email/message detection (Random Forest with TF-IDF)

The project includes a robust backend server, a clean web dashboard for analytics and manual scanning, and a browser extension for real-time threat detection while you browse!

## Project Structure
- `audio/` - Scripts and models for deepfake audio detection.
- `video_image/` - Scripts and models for deepfake video and image detection.
- `text/` - Datasets and training scripts for the phishing detection model.
- `unified_backend/` - The FastAPI server that handles all AI inference and API requests.
- `unified_frontend/` - The React/Next.js web dashboard.
- `mitigation_extensions/` & `unified_extension/` - Browser extensions for real-time scanning.
- `setup_system.py` - A handy script to easily set up dependencies and local models.

---

## 🚀 How to Run the Project locally

### Prerequisites
Make sure you have the following installed on your system:
- **Python 3.8+**
- **Node.js** (for the frontend and extension)
- A modern web browser (Chrome, Edge, Brave)

### 1. Setup & Backend
1. Open a terminal and clone/navigate to this project directory:
   ```bash
   cd mitigation_system
   ```
2. (Optional but recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   # On Windows: venv\Scripts\activate
   # On Mac/Linux: source venv/bin/activate
   ```
3. Run the automated setup script to install dependencies and initialize models:
   ```bash
   python setup_system.py
   ```
4. Start the FastAPI backend server:
   ```bash
   python unified_backend/main.py
   ```
   *(The backend should now be running, typically on `http://localhost:8000`)*

### 2. Frontend Dashboard
1. Open a **new** terminal window.
2. Navigate to the frontend directory:
   ```bash
   cd unified_frontend
   ```
3. Install the node modules and start the development server:
   ```bash
   npm install
   npm run dev
   ```
   *(You can view the dashboard by opening the URL provided in the terminal, usually `http://localhost:3000`)*

### 3. Browser Extension
1. Open your browser and go to the extensions management page (e.g., `chrome://extensions/` for Chrome/Edge).
2. Enable **Developer mode** (usually a toggle in the top right corner).
3. Click on **Load unpacked**.
4. Select the `unified_extension` (or `mitigation_extensions`) folder from this project directory.
5. The extension is now loaded and will communicate with your local backend to scan pages!

---

## Disclaimer
*This project was developed as a university Major Project. It is intended for academic and demonstration purposes to showcase the potential of AI in cybersecurity and threat mitigation.*
