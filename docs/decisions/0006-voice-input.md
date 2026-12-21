# 0006. Voice input through ElevenLabs Scribe

Date: 2026-12-08
Status: accepted

## Context

Users of DevAccess ask in Swahili, and many would rather speak a question than type
it. The web page (`app.py`) had a placeholder for voice input. The question still has
to reach the agents as text, so the page needs speech-to-text for Swahili, including
Kenyan Swahili mixed with English. A question is about 10 seconds of audio, and the
page caps one process at 200 questions, so cost per minute matters less than accuracy.

No independent benchmark compares the hosted services on the same Swahili test set.
The numbers below are what the vendors or third parties report, checked on 2026-12-08.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| ElevenLabs Scribe v3 | Lists Swahili (`swa`) as high accuracy, 5 to 10% WER on its own measurement. $0.20 per audio hour, billed per second. Free plan includes about 4.5 hours a month. One HTTP call with `httpx`, no new package | New provider and key. Accuracy figures are the vendor's own. Free plan has no commercial licence |
| OpenAI `gpt-transcribe` | LiteLLM already wraps it. About $0.006 per minute | Needs an OpenAI key the team does not use. No Swahili figure found. `gpt-4o-transcribe` is due to shut down on 2027-02-26 |
| Gemini audio input | Same key and client as the answer model | A language model, not a recogniser: it may translate or rewrite. No Swahili figure found |
| Google Chirp, Azure Speech | Dedicated recognisers with Swahili | Cloud project and service account set-up. $0.016 to $0.017 per minute |
| Local Whisper large-v3 | No key, nothing leaves the machine | 31 to 40% WER on FLEURS Swahili. Several GB, competes with BGE-M3 for laptop memory |

## Decision

Transcribe recordings with ElevenLabs Scribe v3 (`scribe_v3`, language fixed to `swa`),
called directly with `httpx` from `src/devaccess/speech.py`, and put the transcript in
the question box for the user to correct before asking.

## Consequences

- Cost is negligible: 200 ten-second questions are about 33 minutes, under $0.12 at
  list price and inside the free plan's monthly hours.
- Recordings leave the machine. Zero retention is an enterprise option, so ElevenLabs
  keeps logs. The page says so next to the recorder. This is fine for public questions
  about development data and would need revisiting if users spoke personal details.
- The language is fixed rather than detected, because detection can label mixed
  Kenyan Swahili as English.
- The transcript never goes straight to the agents. The user sees and edits it first,
  so a recognition error costs one correction, not a wrong answer.
- Voice input is off unless `ELEVENLABS_API_KEY` is set, and a process transcribes at
  most `DEVACCESS_UI_MAX_RECORDINGS` recordings (default 200). Files over 10 MB are
  refused before upload.
- Swahili accuracy on our own speakers is unmeasured. A small comparison (20 FLEURS
  Swahili clips through Scribe, OpenAI and Gemini) would replace the vendor figure
  with ours.
