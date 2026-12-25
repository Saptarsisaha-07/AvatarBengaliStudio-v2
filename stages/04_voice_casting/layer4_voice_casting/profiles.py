"""Voice pool loading and the registry file that persists voice recipes."""
import json
import os
import tempfile

from .config import DEFAULT_POOL


def load_pool(path=None) -> list:
    """Pool = list of {"id","speaker","gender"}. Default or a JSON file."""
    if path is None:
        return [dict(p) for p in DEFAULT_POOL]
    with open(path, encoding="utf-8") as f:
        pool = json.load(f)
    for p in pool:
        if not {"id", "speaker", "gender"} <= set(p):
            raise ValueError(f"pool entry needs id/speaker/gender: {p}")
        if p["gender"] not in ("male", "female"):
            raise ValueError(f"pool gender must be male/female: {p}")
    return pool


def normalize_gender(value) -> str:
    v = str(value).strip().lower() if value is not None else ""
    if v in ("m", "male", "man", "boy", "he"):
        return "male"
    if v in ("f", "female", "woman", "girl", "she"):
        return "female"
    return "unknown"


class RegistryStore:
    """voice_registry.json: {"version":1,"stories":{story_id:{"voices":{name:recipe}}}}"""

    def __init__(self, path=None):
        self.path = path
        self.data = {"version": 1, "stories": {}}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.data = json.load(f)
            except json.JSONDecodeError as e:
                # Never silently overwrite a registry we can't read.
                raise ValueError(f"voice registry {path!r} is not valid JSON: {e}") from e
            self.data.setdefault("stories", {})

    def get_voices(self, story_id) -> dict:
        return dict(self.data["stories"].get(story_id, {}).get("voices", {}))

    def put_voices(self, story_id, voices: dict):
        self.data["stories"].setdefault(story_id, {})["voices"] = voices

    def save(self):
        if not self.path:
            return
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
