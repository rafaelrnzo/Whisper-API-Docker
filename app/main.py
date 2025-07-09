from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
import shutil, os

from app.services.transcriber import transcribe_audio, transcribe_video, set_device
from app.services.extract_ocr import extract_text_ocr

app = FastAPI()

@app.get("/use_gpu")
async def toggle_gpu(gpu: bool):
    try:
        set_device(gpu)
        return {"message": f"Model successfully switched to {'GPU' if gpu else 'CPU'}."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to switch device: {str(e)}")

@app.exception_handler(Exception)
async def internal_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal Server Error: {str(exc)}"},
    )

def save_temp_file(file: UploadFile) -> str:
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return temp_path

def cleanup_temp_file(path: str):
    if os.path.exists(path):
        os.remove(path)

@app.post("/transcribe/audio")
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    temp_path = save_temp_file(file)
    try:
        result = transcribe_audio(temp_path)
        return {"text": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {str(e)}")
    finally:
        cleanup_temp_file(temp_path)

@app.post("/transcribe/video")
async def transcribe_video_endpoint(file: UploadFile = File(...)):
    temp_path = save_temp_file(file)
    try:
        result = transcribe_video(temp_path)
        return {"text": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video transcription failed: {str(e)}")
    finally:
        cleanup_temp_file(temp_path)

@app.post("/extract/pdf")
async def extract_to_text(file: UploadFile = File(...)):
    temp_path = save_temp_file(file)
    try:
        result = extract_text_ocr(temp_path)
        return {"text": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR extraction failed: {str(e)}")
    finally:
        cleanup_temp_file(temp_path)
