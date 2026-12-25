#!/usr/bin/env python3
"""
CLI entry point for Layer 5's casting runner.

Usage:
    python scripts/run_casting_cli.py --casting casting_chunks.json --model-id gemini_tts_flash --out manifest.json
    python scripts/run_casting_cli.py --casting casting_chunks.json --out manifest.json --stub
"""

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

# Add project root to sys.path so src is importable
_script_dir = Path(__file__).resolve().parent
_layer5_dir = _script_dir.parent
if str(_layer5_dir) not in sys.path:
    sys.path.insert(0, str(_layer5_dir))

from dotenv import load_dotenv
import numpy as np

for _env_candidate in (_layer5_dir / ".env", _layer5_dir.parent.parent / ".env"):
    if _env_candidate.is_file():
        load_dotenv(_env_candidate, override=False)

from src.core.base_adapter import AudioResult, TTSAdapter
from src.core.casting_runner import run_casting
from src.core.engine import TTSEngine
from src.utils.audio_utils import AudioUtils


class StubToneAdapter(TTSAdapter):
    """
    Tone-generating stub adapter defined inside this CLI script (never in production code).
    Synthesizes short harmonic audio tones for test execution without requiring
    real neural models or network access.
    """

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate

    def synthesize(self, text: str, **params) -> AudioResult:
        duration = max(0.5, len(text) * 0.05)
        sr = self.sample_rate
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        seed = params.get("seed", 42) or 42
        # crc32, not hash(): hash() is salted per process, so the pitch changed every run.
        f0 = 150.0 + (zlib.crc32(str(seed).encode("utf-8")) % 100)
        # 2-harmonic signal for pitch tracking
        y = (0.3 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(2 * np.pi * 2 * f0 * t)).astype(np.float32)
        wav_bytes = AudioUtils.numpy_to_wav_bytes(y, sr)
        return AudioResult(
            model_id="stub_tone",
            model_name="Tone Stub",
            model_type="local",
            provider="stub",
            audio_bytes=wav_bytes,
            sample_rate=sr,
            duration_seconds=duration,
            latency_seconds=0.01,
            success=True,
            metadata={"seed": params.get("seed")},
        )


class StubRegistry:
    def __init__(self, adapter):
        self.adapter = adapter

    def get_adapter(self, model_id):
        return self.adapter


class StubDB:
    def save_run(self, record):
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run voice casting synthesis in Layer 5.")
    parser.add_argument("--casting", help="Path to casting_chunks.json")
    parser.add_argument("--model-id", default="gemini_tts_flash", help="Model ID to use for synthesis")
    parser.add_argument("--voice", default=None, help="Optional voice/speaker override for API adapters")
    parser.add_argument("--out", help="Path to write output manifest.json")
    parser.add_argument("--stub", action="store_true", help="Use internal tone-generating stub adapter")
    parser.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature")
    parser.add_argument("--cache-dir", default=None, help="Directory to store cached audio")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent synthesis workers (default: 4 for API models, 1 for stub)")
    parser.add_argument("--list-models", action="store_true", help="List configured models and availability")
    return parser


def _print_models():
    from src.core.registry import ModelRegistry

    registry = ModelRegistry.get_instance(str(_layer5_dir / "config" / "models.yaml"))
    for cfg in registry.list_models(only_enabled=True):
        adapter = registry.get_adapter(cfg.id)
        ok, status = adapter.check_availability() if adapter else (False, "Adapter not loaded")
        flag = "READY" if ok else "UNCONFIGURED"
        print(f"[{flag}] {cfg.id:28s} ({cfg.type:5s} | {cfg.provider:13s}) -> {status}")


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.list_models:
        _print_models()
        return

    if not args.casting or not args.out:
        parser.error("--casting and --out are required unless --list-models is specified.")

    if not os.path.isfile(args.casting):
        print(f"Error: casting file not found: {args.casting}", file=sys.stderr)
        sys.exit(1)

    real_cache = os.path.abspath(os.path.join(_layer5_dir, "data", "audio_cache"))
    if args.stub:
        # Stub tones must never land where real audio is cached: the file names are
        # the real Layer 4 cache keys, so a later real run would reuse the beeps.
        cache_dir = args.cache_dir or os.path.join(_layer5_dir, "data", "audio_cache_stub")
        if os.path.abspath(cache_dir) == real_cache:
            print("Error: --stub cannot write into the real audio cache "
                  f"({real_cache}). Use another --cache-dir.", file=sys.stderr)
            sys.exit(2)
    else:
        cache_dir = args.cache_dir or real_cache
    AudioUtils.ensure_dir(cache_dir)

    if args.stub:
        adapter = StubToneAdapter(sample_rate=24000)
        registry = StubRegistry(adapter)
        db = StubDB()
        engine = TTSEngine(registry=registry, db=db, cache_dir=cache_dir)
        workers = args.workers or 1
    else:
        from src.core.registry import ModelRegistry
        from src.db.database import Database
        registry = ModelRegistry.get_instance(str(_layer5_dir / "config" / "models.yaml"))
        db = Database(db_path=os.path.join(_layer5_dir, "data", "history.db"))
        engine = TTSEngine(registry=registry, db=db, cache_dir=cache_dir)
        cfg = registry.get_config(args.model_id)
        if cfg and cfg.provider == "elevenlabs":
            default_workers = 2
        elif cfg and cfg.type == "api":
            default_workers = 4
        else:
            default_workers = 1
        workers = args.workers or default_workers

    results = run_casting(
        engine=engine,
        model_id=args.model_id,
        casting_path=args.casting,
        temperature=args.temperature,
        voice=args.voice,
        max_workers=workers,
    )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Manifest with {len(results)} chunks written to: {args.out}")


if __name__ == "__main__":
    main()
