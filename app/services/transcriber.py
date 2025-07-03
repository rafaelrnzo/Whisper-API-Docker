import whisper
from dotenv import load_dotenv
from fastapi import HTTPException
import os

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "tiny")

model = None
current_device = "cpu"

def set_device(use_gpu: bool):
    global model, current_device
    current_device = "cuda" if use_gpu else "cpu"
    try:
        model = whisper.load_model(WHISPER_MODEL, device=current_device)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model on {current_device}: {str(e)}")

set_device(False)

def transcribe_audio(audio_path: str) -> str:
    try:
        result = model.transcribe(audio_path)
        return result['text']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio transcription error: {str(e)}")

def transcribe_video(video_path: str) -> str:
    try:
        result = model.transcribe(video_path)
        return result['text']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video transcription error: {str(e)}")
