import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from video_processor import extract_audio
from summarizer import transcribe_audio, generate_summary

app = FastAPI(title="AI Video Summarizer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "AI Video Summarizer Backend is Running!"
    }


@app.post("/summarize")
async def summarize_video(video: UploadFile = File(...)):

    allowed_extensions = {
        ".mp4", ".mov", ".avi", ".mkv", ".webm"
    }

    extension = Path(video.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format"
        )

    try:
        with tempfile.TemporaryDirectory() as temp_dir:

            video_path = os.path.join(
                temp_dir, "input_video" + extension
            )

            audio_path = os.path.join(
                temp_dir, "audio.mp3"
            )

            video_bytes = await video.read()

            if len(video_bytes) > 100 * 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail="Video must be smaller than 100 MB"
                )

            with open(video_path, "wb") as file:
                file.write(video_bytes)

            # Extract audio from video
            extract_audio(video_path, audio_path)

            # Check audio size
            if os.path.getsize(audio_path) > 25 * 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail="Audio is too large. Try a shorter video."
                )

            # Convert speech to text
            transcript = transcribe_audio(audio_path)

            if not transcript.strip():
                raise HTTPException(
                    status_code=400,
                    detail="No speech detected in this video"
                )

            # Generate AI summary
            ai_result = generate_summary(transcript)

            summary = ai_result
            key_points = []

            if "KEY TAKEAWAYS:" in ai_result:

                parts = ai_result.split(
                    "KEY TAKEAWAYS:", 1
                )

                summary = parts[0].replace(
                    "SUMMARY:", ""
                ).strip()

                key_points = [
                    point.strip("- •").strip()
                    for point in parts[1].splitlines()
                    if point.strip().startswith(("-", "•"))
                ]

            return {
                "summary": summary,
                "key_points": key_points,
                "transcript": transcript
            }

    except HTTPException:
        raise

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )