"""Tests for Swahili voice transcription through ElevenLabs, all offline."""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from devaccess import speech


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "question.wav"
    path.write_bytes(b"RIFF fake audio bytes")
    return path


def test_sends_scribe_request_in_swahili_and_returns_text(recording):
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(200, json={"text": "  Je, umeme ni mkubwa Kenya?  "})

    text = speech.transcribe_swahili(recording, api_key="test-key", client=_client(handler))

    request = seen["request"]
    body = request.content.decode("latin-1")
    assert text == "Je, umeme ni mkubwa Kenya?"
    assert str(request.url) == speech.ELEVENLABS_STT_URL
    assert request.headers["xi-api-key"] == "test-key"
    assert 'name="model_id"' in body and speech.STT_MODEL in body
    assert 'name="language_code"' in body and speech.SWAHILI_CODE in body
    assert 'name="file"; filename="question.wav"' in body


def test_missing_key_fails_before_any_request(recording):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent")

    with pytest.raises(speech.TranscriptionError, match="ELEVENLABS_API_KEY"):
        speech.transcribe_swahili(recording, api_key="", client=_client(handler))


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(speech.TranscriptionError, match="recording"):
        speech.transcribe_swahili(tmp_path / "gone.wav", api_key="k", client=_client(None))


def test_oversized_file_is_refused_without_a_request(recording, monkeypatch):
    monkeypatch.setattr(speech, "MAX_AUDIO_BYTES", 4)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent")

    with pytest.raises(speech.TranscriptionError, match="too long"):
        speech.transcribe_swahili(recording, api_key="k", client=_client(handler))


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "API key"), (429, "busy"), (422, "could not process"), (500, "could not process")],
)
def test_http_errors_become_readable_errors(recording, status, message):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": "nope"})

    with pytest.raises(speech.TranscriptionError, match=message):
        speech.transcribe_swahili(recording, api_key="k", client=_client(handler))


def test_network_failure_is_an_error(recording):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(speech.TranscriptionError, match="reach"):
        speech.transcribe_swahili(recording, api_key="k", client=_client(handler))


@pytest.mark.parametrize("body", [{"text": "   "}, {"words": []}, ["not", "a", "dict"]])
def test_empty_or_malformed_reply_is_an_error(recording, body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    with pytest.raises(speech.TranscriptionError, match="No speech"):
        speech.transcribe_swahili(recording, api_key="k", client=_client(handler))


def test_non_json_reply_is_an_error(recording):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>oops</html>")

    with pytest.raises(speech.TranscriptionError, match="No speech"):
        speech.transcribe_swahili(recording, api_key="k", client=_client(handler))
