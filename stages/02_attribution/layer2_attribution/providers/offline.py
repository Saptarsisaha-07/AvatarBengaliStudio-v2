"""
Offline clients (--stub and --replay) for running Layer 2 without an API key.

Both go through the exact same validation, grounding, splitting, and gender
pipeline as live API clients.
"""

import json
import re

_OPEN_QUOTES = "\"“‘'"
_CLOSE_FOR = {'"': '"', "“": "”", "‘": "’", "'": "'"}
_DASHES = ("—", "–", "-")
_SPEECH_VERB = re.compile(r"(বল(ল|লেন|লো|ে|তে|লাম)|জিজ্ঞেস|চেঁচিয়ে|উত্তর দি|ডাক(ল|লেন))")
_BENGALI_WORD = re.compile(r"[ঀ-৿]+")


def _excerpt_from_prompt(prompt: str) -> str:
    """Extract the story excerpt wrapped in triple quotes after 'Story excerpt:'."""
    idx = prompt.rfind("Story excerpt:")
    if idx < 0:
        return prompt
    parts = prompt[idx + len("Story excerpt:"):].split('"""')
    return parts[1].strip() if len(parts) > 1 else parts[0].strip()


def _emotion(text: str) -> str:
    return "surprise" if "!" in text else "neutral"


def _speaker_from_tag(tag: str) -> str | None:
    """'মিতা হেসে বলল,' -> 'মিতা'; returns None when there is no speech verb."""
    if not _SPEECH_VERB.search(tag):
        return None
    words = _BENGALI_WORD.findall(tag)
    return words[0] if words else None


def stub_segments(excerpt: str, state: dict) -> list[dict]:
    """Split an excerpt into narrator / character segments using simple heuristics."""
    segs = []

    def add(speaker: str, text: str) -> None:
        text = text.strip()
        if text:
            segs.append({
                "speaker": speaker,
                "emotion": _emotion(text) if speaker != "narrator" else "neutral",
                "text": text,
            })

    for line in (ln.strip() for ln in excerpt.splitlines()):
        if not line:
            continue
        if line.startswith(_DASHES):
            spk = state.get("prev_subject") or state.get("last") or "narrator"
            state["last"] = spk if spk != "narrator" else state.get("last")
            add(spk, line)
            continue
        q = next((k for k, ch in enumerate(line) if ch in _OPEN_QUOTES), -1)
        if q < 0:
            add("narrator", line)
            words = _BENGALI_WORD.findall(line)
            state["prev_subject"] = _speaker_from_tag(line) or (words[0] if words else None)
            continue
        state["prev_subject"] = None
        tag, rest = line[:q], line[q:]
        close = _CLOSE_FOR[rest[0]]
        end = rest.find(close, 1)
        quote = rest if end < 0 else rest[:end + 1]
        after = "" if end < 0 else rest[end + 1:]
        named = _speaker_from_tag(tag)
        if named:
            state["last"] = named
        add("narrator", tag)
        add(named or state.get("last") or "narrator", quote)
        if after.strip():
            named_after = _speaker_from_tag(after)
            if named_after and not named:
                state["last"] = named_after
                for s in reversed(segs):
                    if s["text"] == quote.strip():
                        s["speaker"] = named_after
                        break
            add("narrator", after)
    return segs


class StubLLMClient:
    """Rule-based stand-in for API clients (no API key, no network)."""

    def __init__(self):
        self.state = {}

    def warm_up(self) -> None:
        pass

    def complete(self, prompt: str) -> tuple[str, float]:
        segs = stub_segments(_excerpt_from_prompt(prompt), self.state)
        return json.dumps(segs, ensure_ascii=False), 0.0

    def complete_short(self, prompt: str, max_tokens: int | None = None) -> tuple[str, float]:
        return "unknown", 0.0


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


class ReplayLLMClient(StubLLMClient):
    """Feeds back hand-labelled segments that appear in each excerpt."""

    def __init__(self, labelled: list[dict], genders: dict | None = None):
        super().__init__()
        self.labelled = [s for s in labelled if s.get("text")]
        self.genders = dict(genders or {})

    def complete_short(self, prompt: str, max_tokens: int | None = None) -> tuple[str, float]:
        m = re.search(r"Name: (.+)", prompt)
        name = m.group(1).strip() if m else ""
        return self.genders.get(name, "unknown"), 0.0

    def complete(self, prompt: str) -> tuple[str, float]:
        ex = _norm(_excerpt_from_prompt(prompt))
        picked = [
            {"speaker": s["speaker"], "emotion": s.get("emotion", "neutral"), "text": s["text"]}
            for s in self.labelled
            if _norm(s["text"]) in ex
        ]
        return json.dumps(picked, ensure_ascii=False), 0.0
