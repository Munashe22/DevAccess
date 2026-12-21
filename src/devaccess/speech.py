"""Swahili voice transcription for the web page, through the ElevenLabs Scribe API.

The page records a spoken question, this module turns it into text, and the user checks
that text in the question box before asking. Nothing here answers questions.
"""

import logging
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

ELEVENLABS_STT_URL: str = "https://api.elevenlabs.io/v1/speech-to-text"
API_KEY_ENV: str = "ELEVENLABS_API_KEY"
STT_MODEL: str = "scribe_v3"
SWAHILI_CODE: str = "swa"
TIMEOUT_S: float = 60.0
# About 100 s of the 48 kHz mono WAV the browser records; far more than one question.
MAX_AUDIO_BYTES: int = 10_000_000
_HTTP_UNAUTHORIZED: int = 401
_HTTP_TOO_MANY: int = 429


class TranscriptionError(Exception):
    """A recording could not be turned into text. The message is safe to show users."""


def _check_inputs(
    audio_path: Path,
    api_key: str,
) -> None:
    """Fail before any network call when the key or the recording is unusable."""
    if not api_key:
        raise TranscriptionError(f"Voice input needs {API_KEY_ENV} in .env.")
    if not audio_path.is_file():
        raise TranscriptionError("The recording was not found. Please record again.")
    if audio_path.stat().st_size > MAX_AUDIO_BYTES:
        raise TranscriptionError("The recording is too long. Please ask a shorter question.")


def _post(
    audio_path: Path,
    api_key: str,
    client: httpx.Client,
) -> httpx.Response:
    """Send one recording to Scribe, mapping network failures to TranscriptionError."""
    data = {"model_id": STT_MODEL, "language_code": SWAHILI_CODE, "tag_audio_events": "false"}
    try:
        with audio_path.open("rb") as audio:
            return client.post(
                ELEVENLABS_STT_URL,
                headers={"xi-api-key": api_key},
                data=data,
                files={"file": (audio_path.name, audio)},
                timeout=TIMEOUT_S,
            )
    except httpx.HTTPError as exc:
        logger.warning("ElevenLabs request failed: %s", type(exc).__name__)
        raise TranscriptionError("Could not reach the transcription service.") from exc


def _raise_for_status(
    response: httpx.Response,
) -> None:
    """Turn an error status into a message a user can act on."""
    if response.is_success:
        return
    logger.warning("ElevenLabs returned HTTP %s", response.status_code)
    if response.status_code == _HTTP_UNAUTHORIZED:
        raise TranscriptionError(f"The transcription service refused the API key ({API_KEY_ENV}).")
    if response.status_code == _HTTP_TOO_MANY:
        raise TranscriptionError("The transcription service is busy. Please try again shortly.")
    raise TranscriptionError("The transcription service could not process this recording.")


def _text_from(
    response: httpx.Response,
) -> str:
    """Read the transcript, treating an empty or malformed reply as no speech."""
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise TranscriptionError("No speech was recognised. Please record again.")
    return text.strip()


def transcribe_swahili(
    audio_path: Path,
    api_key: str,
    client: httpx.Client | None = None,
) -> str:
    """Transcribe one spoken Swahili question with ElevenLabs Scribe.

    The language is fixed to Swahili rather than detected, because detection can
    mistake Kenyan Swahili mixed with English for English.

    Args:
        audio_path: The recorded or uploaded audio file.
        api_key: The ElevenLabs API key, usually from ``ELEVENLABS_API_KEY``.
        client: HTTP client to send with; tests pass one with a mock transport.

    Returns:
        The transcript, stripped of surrounding whitespace.

    Raises:
        TranscriptionError: With a message that is safe to show on the page.
    """
    _check_inputs(audio_path, api_key)
    if client is None:
        with httpx.Client() as own_client:
            response = _post(audio_path, api_key, own_client)
    else:
        response = _post(audio_path, api_key, client)
    _raise_for_status(response)
    return _text_from(response)
