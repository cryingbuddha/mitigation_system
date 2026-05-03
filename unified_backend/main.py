from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from typing import Optional
import base64

from models_wrapper import unified_models

app = FastAPI(title="Unified AI Threat Detection & Mitigation System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextRequest(BaseModel):
    text: str

@app.get("/health")
async def health():
    return {"status": "online", "models_loaded": {
        "phishing": unified_models.phishing_model is not None,
        "audio": True,
        "video": True
    }}

@app.post("/api/text")
async def analyze_text(request: TextRequest):
    try:
        result = unified_models.predict_phishing(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/audio")
async def analyze_audio(file: UploadFile = File(...)):
    try:
        audio_bytes = await file.read()
        result = await unified_models.predict_audio(audio_bytes, filename=file.filename)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/visual")
async def analyze_visual(request: Request):
    try:
        data = await request.json()
        image_data = data.get("image_data")
        filename = data.get("filename", "")
        result = unified_models.predict_video_image(image_data, filename=filename)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
