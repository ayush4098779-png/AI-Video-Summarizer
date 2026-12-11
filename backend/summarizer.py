import av
import requests

_original_av_open = av.open

def compatible_av_open(*args, **kwargs):
    kwargs.pop("metadata_errors", None)
    return _original_av_open(*args, **kwargs)

av.open = compatible_av_open

from faster_whisper import WhisperModel

# Local speech transcription model
_whisper_model = None


def get_whisper_model():
    global _whisper_model

    if _whisper_model is None:
        print("Loading local Whisper model...")

        _whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8"
        )

    return _whisper_model


def transcribe_audio(audio_path: str) -> str:
    model = get_whisper_model()

    segments, info = model.transcribe(
        audio_path,
        beam_size=5
    )

    transcript = " ".join(
        segment.text.strip()
        for segment in segments
    )

    return transcript.strip()


def generate_summary(transcript: str) -> str:

    prompt = f"""
You are VideoMind, an accurate AI video summarization assistant.

Summarize the following transcript without inventing facts.

Return your answer in this format:

SUMMARY:
Write a concise, meaningful paragraph summarizing the video.

KEY TAKEAWAYS:
- Important point 1
- Important point 2
- Important point 3

Make the summary clear, professional, and easy to understand.

TRANSCRIPT:
{transcript}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False
        },
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    return result["response"].strip()
