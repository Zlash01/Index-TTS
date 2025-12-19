"""
IndexTTS2 Simplified API Server
A simple FastAPI server for Chinese text-to-speech with 4 default voice options.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Set cache path before importing IndexTTS2
os.environ['HF_HUB_CACHE'] = './checkpoints/hf_cache'

from indextts.infer_v2 import IndexTTS2

# ============================================================================
# Configuration
# ============================================================================

# Voice file mappings - UPDATE THESE PATHS with your actual voice files
VOICE_FILES = {
    "male": "voices/male.wav",      # TODO: Replace with your male voice file
    "female": "voices/female.wav",  # TODO: Replace with your female voice file
    "child": "voices/child.wav",    # TODO: Replace with your child voice file
    "uncle": "voices/uncle.wav",    # TODO: Replace with your uncle voice file
}

# Output directory for generated audio
OUTPUT_DIR = Path("outputs/api")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Initialize TTS Model
# ============================================================================

print("Loading IndexTTS2 model...")
tts = IndexTTS2(
    cfg_path="checkpoints/config.yaml",
    model_dir="checkpoints",
    use_fp16=True,  # Enable FP16 for faster inference
    use_cuda_kernel=False,
)
print("Model loaded successfully!")

# ============================================================================
# API Models
# ============================================================================

class TTSRequest(BaseModel):
    text: str
    voice: Literal["male", "female", "child", "uncle"]


# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="IndexTTS2 API",
    description="Simple Chinese TTS API with 4 voice options",
    version="1.0.0"
)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "IndexTTS2 API",
        "available_voices": list(VOICE_FILES.keys())
    }


@app.post("/tts")
async def generate_speech(request: TTSRequest):
    """
    Generate speech from Chinese text using a specified voice.
    
    Returns the generated audio file as WAV format.
    """
    # Get voice file path
    voice_path = VOICE_FILES.get(request.voice)
    if not voice_path:
        raise HTTPException(status_code=400, detail=f"Invalid voice: {request.voice}")
    
    # Check if voice file exists
    if not os.path.exists(voice_path):
        raise HTTPException(
            status_code=500, 
            detail=f"Voice file not found: {voice_path}. Please ensure voice files are configured correctly."
        )
    
    # Generate unique output filename
    output_filename = f"tts_{request.voice}_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
    output_path = OUTPUT_DIR / output_filename
    
    try:
        # Generate speech
        result = tts.infer(
            spk_audio_prompt=voice_path,
            text=request.text,
            output_path=str(output_path),
            verbose=False,
        )
        
        if result is None or not output_path.exists():
            raise HTTPException(status_code=500, detail="Failed to generate audio")
        
        # Return the audio file
        return FileResponse(
            path=str(output_path),
            media_type="audio/wav",
            filename=output_filename
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
