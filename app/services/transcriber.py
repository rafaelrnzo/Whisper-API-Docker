import whisper
import torch
import os
from dotenv import load_dotenv
from fastapi import HTTPException

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "tiny")
model = None

def load_model():
    global model
    if model is not None:
        return

    if not torch.cuda.is_available():
        raise HTTPException(status_code=500, detail="CUDA is not available on this machine.")

    try:
        model = whisper.load_model(WHISPER_MODEL, device="cuda")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load Whisper model on GPU: {str(e)}")

def transcribe_audio(audio_path: str) -> str:
    load_model()
    try:
        result = model.transcribe(audio_path)
        return result["text"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio transcription error: {str(e)}")

def transcribe_video(video_path: str) -> str:
    load_model()
    try:
        result = model.transcribe(video_path)
        return result["text"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video transcription error: {str(e)}")
