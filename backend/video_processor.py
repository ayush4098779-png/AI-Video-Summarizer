import subprocess
from pathlib import Path


def extract_audio(video_path: str, audio_path: str):

    command = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "64k",
        audio_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Audio extraction failed. Check FFmpeg installation."
        )

    if not Path(audio_path).exists():
        raise RuntimeError("Audio file was not generated.")

    return audio_path