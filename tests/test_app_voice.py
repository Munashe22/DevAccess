"""Tests for the web page's voice handler, offline. Skipped without the ui extra."""

import pytest

pytest.importorskip("gradio")

import app  # noqa: E402
from devaccess.speech import TranscriptionError  # noqa: E402


@pytest.fixture(autouse=True)
def quiet_page(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(app.gr, "Warning", warnings.append)
    monkeypatch.setattr(app, "_used", {"turns": 0, "recordings": 0})
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    return warnings


def test_transcript_replaces_the_box(monkeypatch):
    monkeypatch.setattr(app, "transcribe_swahili", lambda path, key: "Swali jipya")

    assert app._transcribe("/tmp/a.wav", "old text") == "Swali jipya"


def test_no_recording_keeps_the_box(monkeypatch):
    def fail(path, key):
        raise AssertionError("should not transcribe")

    monkeypatch.setattr(app, "transcribe_swahili", fail)

    assert app._transcribe(None, "typed") == "typed"


def test_failure_keeps_the_box_and_warns(monkeypatch, quiet_page):
    def fail(path, key):
        raise TranscriptionError("No speech was recognised.")

    monkeypatch.setattr(app, "transcribe_swahili", fail)

    assert app._transcribe("/tmp/a.wav", "typed") == "typed"
    assert "No speech was recognised." in quiet_page[0]


def test_recording_cap_refuses_without_calling_the_service(monkeypatch, quiet_page):
    calls: list[str] = []
    monkeypatch.setattr(app, "transcribe_swahili", lambda path, key: calls.append(key) or "x")
    monkeypatch.setenv("DEVACCESS_UI_MAX_RECORDINGS", "1")

    app._transcribe("/tmp/a.wav", "")
    result = app._transcribe("/tmp/b.wav", "kept")

    assert result == "kept"
    assert calls == ["test-key"]
    assert "recording limit" in quiet_page[0]


def test_long_transcript_is_cut_to_the_box_limit(monkeypatch):
    monkeypatch.setattr(app, "transcribe_swahili", lambda path, key: "a" * 900)

    assert len(app._transcribe("/tmp/a.wav", "")) == app.MAX_QUESTION_CHARS
