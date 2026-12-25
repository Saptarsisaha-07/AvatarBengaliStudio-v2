#!/usr/bin/env python3
"""
pipeline/run.py
---------------
File-based orchestrator for the Bengali Audiobook TTS Pipeline.
Runs each layer as an isolated subprocess in that layer's own directory.
Data is exchanged strictly via contract-compliant files in runs/<run_id>/.

Usage:
    python pipeline/run.py --input sample.pdf
    python pipeline/run.py --input story.txt --stub-tts --stub-llm
    python pipeline/run.py --text "একদা এক বাঘ ছিল।" --stub-tts --stub-llm
    python pipeline/run.py --run-id my_run --from-stage 3 --to-stage 6 --stub-tts
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

from pipeline.contracts import (
    ContractError,
    validate_text,
    validate_attribution,
    validate_prosody,
    validate_casting,
    validate_manifest,
    validate_stitch_output,
)


def load_config() -> dict:
    cfg_path = _ROOT / "pipeline" / "config.yaml"
    if cfg_path.is_file():
        try:
            import yaml
            with open(cfg_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    # Default fallbacks matching the repo structure
    return {
        "layers": {
            "layer1": {"path": "stages/01_extraction"},
            "layer2": {"path": "stages/02_attribution"},
            "layer3": {"path": "stages/03_prosody"},
            "layer4": {"path": "stages/04_voice_casting"},
            "layer5": {"path": "stages/05_tts_synthesis", "default_model_id": "gemini_tts_flash"},
            "layer6": {"path": "stages/06_audio_stitching"},
        },
        "defaults": {
            "runs_dir": "runs",
            "model_id": "gemini_tts_flash",
        }
    }


def _run_subprocess(cmd: list, cwd: Path, log_path: Path) -> int:
    """Runs a subprocess with real-time stdout/stderr capture into a log file."""
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
        proc.wait()
        return proc.returncode


def run_pipeline(
    input_source: Optional[str] = None,
    text_content: Optional[str] = None,
    from_stage: int = 1,
    to_stage: int = 6,
    run_id: Optional[str] = None,
    book_id: Optional[str] = None,
    registry_path: Optional[str] = None,
    runs_dir: Optional[str] = None,
    genders_file: Optional[str] = None,
    use_pace: bool = False,
    stub_tts: bool = False,
    real_tts: bool = False,
    stub_llm: bool = False,
    llm_replay: Optional[str] = None,
    strict: bool = False,
    model_id: Optional[str] = None,
) -> dict:
    if real_tts and os.environ.get("RUN_REAL") != "1":
        raise ValueError("Real TTS requested (--real-tts) but RUN_REAL=1 environment variable is not set.")

    cfg = load_config()
    runs_base = Path(runs_dir or cfg.get("defaults", {}).get("runs_dir", "runs"))
    if not runs_base.is_absolute():
        runs_base = _ROOT / runs_base

    if not run_id:
        run_id = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    run_dir = runs_base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    effective_book_id = (book_id or "").strip() or run_id
    shared_registry = Path(registry_path) if registry_path else (runs_base / "voice_registry.json")
    if not shared_registry.is_absolute():
        shared_registry = _ROOT / shared_registry

    print(f"\n============================================================")
    print(f"BENGALI AUDIOBOOK TTS PIPELINE — RUN: {run_id}")
    print(f"Directory:  {run_dir}")
    print(f"Book ID:    {effective_book_id} (registry: {shared_registry})")
    print(f"Stages:     {from_stage} -> {to_stage}")
    tts_mode = "real" if (real_tts and not stub_tts) else "stub"
    llm_mode = "replay" if llm_replay else ("stub" if stub_llm else "real")
    print(f"Mode:       TTS: {tts_mode} | LLM: {llm_mode}")
    print(f"============================================================\n")

    py_exe = sys.executable

    # Layer paths
    l1_dir = _ROOT / cfg["layers"]["layer1"]["path"]
    l2_dir = _ROOT / cfg["layers"]["layer2"]["path"]
    l3_dir = _ROOT / cfg["layers"]["layer3"]["path"]
    l4_dir = _ROOT / cfg["layers"]["layer4"]["path"]
    l5_dir = _ROOT / cfg["layers"]["layer5"]["path"]
    l6_dir = _ROOT / cfg["layers"]["layer6"]["path"]

    # File artifacts
    f_01_text = run_dir / "01_text.txt"
    f_02_attribution = run_dir / "02_attribution.json"
    f_03_prosody = run_dir / "03_prosody.json"
    f_04_casting = run_dir / "04_casting.json"
    f_04_casting_chunks = run_dir / "04_casting_chunks.json"
    f_05_manifest = run_dir / "05_manifest.json"
    f_06_mp3 = run_dir / "06_story.mp3"
    f_06_wav = run_dir / "06_story.wav"

    def fail_stage(stage_num: int, stage_name: str, code: int, log_file: Path, err: str = ""):
        print(f"\n{'!'*60}", file=sys.stderr)
        print(f"FAILED STAGE {stage_num}: {stage_name}", file=sys.stderr)
        print(f"Exit code: {code}", file=sys.stderr)
        print(f"Log file:  {log_file}", file=sys.stderr)
        if err:
            print(f"Error:     {err}", file=sys.stderr)
        print(f"{'!'*60}\n", file=sys.stderr)
        raise RuntimeError(f"Pipeline failed at Stage {stage_num} ({stage_name}). See {log_file}")

    # -------------------------------------------------------------
    # STAGE 1: Layer 1 — Extraction
    # -------------------------------------------------------------
    if from_stage <= 1 <= to_stage:
        stage_name = "Layer 1 (Text Extraction)"
        log_path = run_dir / "stage_1.log"
        print(f"[*] Running Stage 1: {stage_name}...")

        if text_content is not None:
            cmd = [py_exe, "cli.py", "--text", text_content, "-o", str(f_01_text)]
        elif input_source is not None:
            in_p = Path(input_source)
            if not in_p.is_absolute():
                in_p = _ROOT / in_p
            if not in_p.is_file():
                fail_stage(1, stage_name, 1, log_path, f"Input file not found: {in_p}")
            if in_p.suffix.lower() == ".txt":
                cmd = [py_exe, "cli.py", "--txt", str(in_p), "-o", str(f_01_text)]
            else:
                cmd = [py_exe, "cli.py", str(in_p), "-o", str(f_01_text)]
        else:
            fail_stage(1, stage_name, 1, log_path, "Stage 1 requires --input or --text")

        code = _run_subprocess(cmd, l1_dir, log_path)
        if code != 0 or not f_01_text.is_file():
            fail_stage(1, stage_name, code, log_path, "Layer 1 execution failed")

        try:
            with open(f_01_text, "r", encoding="utf-8") as f:
                validate_text(f.read())
        except ContractError as ce:
            fail_stage(1, stage_name, 1, log_path, f"Contract validation failed: {ce}")
        print(f"[OK] Stage 1 complete -> {f_01_text.name}")

    # -------------------------------------------------------------
    # STAGE 2: Layer 2 — Attribution & Gender Inference
    # -------------------------------------------------------------
    if from_stage <= 2 <= to_stage:
        stage_name = "Layer 2 (Attribution & Genders)"
        log_path = run_dir / "stage_2.log"
        print(f"[*] Running Stage 2: {stage_name}...")

        if not f_01_text.is_file():
            fail_stage(2, stage_name, 1, log_path, f"Missing input {f_01_text}")

        # Layer 2 has its own CLI (python -m layer2_attribution). Offline modes:
        #   --stub   rule-based client (finds "X বলল" speakers, quotes and dash dialogue)
        #   --replay a hand-labelled attribution fed back as the model answer (golden checks)
        cmd = [py_exe, "-m", "layer2_attribution", str(f_01_text), "-o", str(f_02_attribution)]
        if llm_replay:
            rp = Path(llm_replay)
            if not rp.is_absolute():
                rp = _ROOT / rp
            if not rp.is_file():
                fail_stage(2, stage_name, 1, log_path, f"--llm-replay file not found: {rp}")
            cmd.extend(["--replay", str(rp)])
        elif stub_llm:
            cmd.append("--stub")
        else:
            cmd.extend(["--checkpoint", str(run_dir / "02_attribution.ckpt.jsonl")])
        code = _run_subprocess(cmd, l2_dir, log_path)
        if code != 0 or not f_02_attribution.is_file():
            fail_stage(2, stage_name, code, log_path, "Layer 2 execution failed")

        try:
            with open(f_02_attribution, "r", encoding="utf-8") as f:
                validate_attribution(json.load(f))
        except ContractError as ce:
            fail_stage(2, stage_name, 1, log_path, f"Contract validation failed: {ce}")
        print(f"[OK] Stage 2 complete -> {f_02_attribution.name}")

    # -------------------------------------------------------------
    # STAGE 3: Layer 3 — Prosody & Pauses
    # -------------------------------------------------------------
    if from_stage <= 3 <= to_stage:
        stage_name = "Layer 3 (Prosody Annotation)"
        log_path = run_dir / "stage_3.log"
        print(f"[*] Running Stage 3: {stage_name}...")

        if not f_02_attribution.is_file():
            fail_stage(3, stage_name, 1, log_path, f"Missing input {f_02_attribution}")

        cmd = [
            py_exe, "-m", "layer3_prosody",
            str(f_02_attribution),
            "--source", str(f_01_text),
            "-o", str(f_03_prosody),
        ]
        code = _run_subprocess(cmd, l3_dir, log_path)
        if code != 0 or not f_03_prosody.is_file():
            fail_stage(3, stage_name, code, log_path, "Layer 3 execution failed")

        try:
            with open(f_03_prosody, "r", encoding="utf-8") as f3, open(f_02_attribution, "r", encoding="utf-8") as f2:
                validate_prosody(json.load(f3), json.load(f2))
        except ContractError as ce:
            fail_stage(3, stage_name, 1, log_path, f"Contract validation failed: {ce}")
        print(f"[OK] Stage 3 complete -> {f_03_prosody.name}")

    # -------------------------------------------------------------
    # STAGE 4: Layer 4 — Voice Casting
    # -------------------------------------------------------------
    if from_stage <= 4 <= to_stage:
        stage_name = "Layer 4 (Voice Casting)"
        log_path = run_dir / "stage_4.log"
        print(f"[*] Running Stage 4: {stage_name}...")

        if not f_03_prosody.is_file() or not f_02_attribution.is_file():
            fail_stage(4, stage_name, 1, log_path, "Missing Layer 2 or Layer 3 input")

        m_id = model_id or cfg["layers"]["layer5"].get("default_model_id", "gemini_tts_flash")
        cmd = [
            py_exe, "-m", "layer4_voice_casting.cli",
            "--chunks", str(f_03_prosody),
            "--input", str(f_02_attribution),
            "--story-id", effective_book_id,
            "--registry", str(shared_registry),
            "--model-id", m_id,
            "--out", str(f_04_casting),
            "--out-list", str(f_04_casting_chunks),
        ]
        if use_pace:
            cmd.append("--use-pace")
        if genders_file:
            g_path = Path(genders_file)
            if not g_path.is_absolute():
                g_path = _ROOT / g_path
            if g_path.is_file():
                cmd.extend(["--genders", str(g_path)])

        code = _run_subprocess(cmd, l4_dir, log_path)
        if code != 0 or not f_04_casting.is_file() or not f_04_casting_chunks.is_file():
            fail_stage(4, stage_name, code, log_path, "Layer 4 execution failed")

        try:
            with open(f_04_casting, "r", encoding="utf-8") as fc, \
                 open(f_04_casting_chunks, "r", encoding="utf-8") as fch, \
                 open(f_03_prosody, "r", encoding="utf-8") as fp:
                validate_casting(json.load(fc), json.load(fch), json.load(fp))
        except ContractError as ce:
            fail_stage(4, stage_name, 1, log_path, f"Contract validation failed: {ce}")
        print(f"[OK] Stage 4 complete -> {f_04_casting.name}, {f_04_casting_chunks.name}")

    # -------------------------------------------------------------
    # STAGE 5: Layer 5 — Audio Generation (Runner)
    # -------------------------------------------------------------
    if from_stage <= 5 <= to_stage:
        stage_name = "Layer 5 (TTS Synthesis)"
        log_path = run_dir / "stage_5.log"
        print(f"[*] Running Stage 5: {stage_name}...")

        if not f_04_casting_chunks.is_file():
            fail_stage(5, stage_name, 1, log_path, f"Missing input {f_04_casting_chunks}")

        m_id = model_id or cfg["layers"]["layer5"].get("default_model_id", "gemini_tts_flash")
        # Stub tones and real audio use the same file names (Layer 4 cache keys), so
        # they must never share a folder: a later --real-tts run would reuse the beeps.
        cache_dir = run_dir / "audio_cache" / tts_mode

        cmd = [
            py_exe, "scripts/run_casting_cli.py",
            "--casting", str(f_04_casting_chunks),
            "--model-id", m_id,
            "--out", str(f_05_manifest),
            "--cache-dir", str(cache_dir),
        ]
        if tts_mode == "stub":
            cmd.append("--stub")

        code = _run_subprocess(cmd, l5_dir, log_path)
        if code != 0 or not f_05_manifest.is_file():
            fail_stage(5, stage_name, code, log_path, "Layer 5 execution failed")

        try:
            with open(f_05_manifest, "r", encoding="utf-8") as fm, \
                 open(f_04_casting_chunks, "r", encoding="utf-8") as fc:
                manifest_data = validate_manifest(json.load(fm), json.load(fc))
        except ContractError as ce:
            fail_stage(5, stage_name, 1, log_path, f"Contract validation failed: {ce}")

        failed_items = [m for m in manifest_data if not m.get("success")]
        if manifest_data and len(failed_items) == len(manifest_data):
            first_err = failed_items[0].get("error") or "Unknown synthesis error"
            fail_stage(
                5,
                stage_name,
                1,
                log_path,
                f"All {len(manifest_data)} chunks failed during TTS synthesis ({m_id}). First error: {first_err}",
            )
        elif failed_items:
            first_err = failed_items[0].get("error") or "Unknown synthesis error"
            print(
                f"[WARN] Stage 5: {len(failed_items)}/{len(manifest_data)} chunk(s) failed ({m_id}): {first_err}",
                file=sys.stderr,
            )
        print(f"[OK] Stage 5 complete -> {f_05_manifest.name}")

    # -------------------------------------------------------------
    # STAGE 6: Layer 6 — Audio Stitching & Final Mastering
    # -------------------------------------------------------------
    if from_stage <= 6 <= to_stage:
        stage_name = "Layer 6 (Audio Stitching)"
        log_path = run_dir / "stage_6.log"
        print(f"[*] Running Stage 6: {stage_name}...")

        if not f_05_manifest.is_file():
            fail_stage(6, stage_name, 1, log_path, f"Missing input {f_05_manifest}")

        # Check if ffmpeg is available
        has_ffmpeg = shutil.which("ffmpeg") is not None  # works on Windows, Linux and macOS

        out_audio = f_06_mp3 if has_ffmpeg else f_06_wav
        cmd = [
            py_exe, "-m", "layer6_stitch",
            "--manifest", str(f_05_manifest),
            "--out", str(out_audio),
        ]
        if strict:
            cmd.append("--strict")

        code = _run_subprocess(cmd, l6_dir, log_path)
        if code not in (0, 3):  # 0: complete, 3: completed with skipped chunks
            fail_stage(6, stage_name, code, log_path, "Layer 6 stitching failed")

        try:
            stitch_res = validate_stitch_output(str(run_dir))
        except ContractError as ce:
            fail_stage(6, stage_name, 1, log_path, f"Contract validation failed: {ce}")
        print(f"[OK] Stage 6 complete -> {Path(stitch_res['audio_path']).name}, timeline.json, report.json")

    print(f"\n============================================================")
    print(f"PIPELINE RUN COMPLETE: {run_id}")
    print(f"All requested stages ({from_stage} -> {to_stage}) succeeded.")
    print(f"Run artifacts in: {run_dir}")
    print(f"============================================================\n")

    return {
        "run_id": run_id,
        "book_id": effective_book_id,
        "registry_path": str(shared_registry),
        "run_dir": str(run_dir),
        "status": "success",
    }


def main():
    parser = argparse.ArgumentParser(description="Bengali Audiobook TTS Pipeline Orchestrator")
    parser.add_argument("--input", help="Path to input PDF or TXT file")
    parser.add_argument("--text", help="Pasted raw text input")
    parser.add_argument("--from-stage", type=int, default=1, choices=range(1, 7), help="Start from stage N (1-6)")
    parser.add_argument("--to-stage", type=int, default=6, choices=range(1, 7), help="End at stage M (1-6)")
    parser.add_argument("--run-id", help="Custom Run ID / folder name")
    parser.add_argument("--book-id", default=None,
                        help="Shared Book / Story ID for voice_registry.json across chapters")
    parser.add_argument("--registry", default=None,
                        help="Path to shared voice_registry.json (default: <runs-dir>/voice_registry.json)")
    parser.add_argument("--runs-dir", default="runs", help="Base directory for runs")
    parser.add_argument("--genders", help="Path to character genders override JSON")
    parser.add_argument("--use-pace", action="store_true", help="Enable pace phrase in voice casting descriptions")
    parser.add_argument("--stub-tts", action="store_true", help="Use stub TTS tone generator (no GPU/model)")
    parser.add_argument("--real-tts", action="store_true", help="Run real Indic Parler-TTS model (requires RUN_REAL=1)")
    parser.add_argument("--stub-llm", action="store_true", help="Use stub LLM client for Layer 2 attribution")
    parser.add_argument("--llm-replay", default=None,
                        help="Layer 2: replay a hand-labelled segment list / attribution JSON instead of the LLM")
    parser.add_argument("--strict", action="store_true", help="Fail if any chunk is skipped in Layer 6")
    parser.add_argument("--model-id", default=None, help="TTS model ID override")

    args = parser.parse_args()

    try:
        run_pipeline(
            input_source=args.input,
            text_content=args.text,
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            run_id=args.run_id,
            book_id=args.book_id,
            registry_path=args.registry,
            runs_dir=args.runs_dir,
            genders_file=args.genders,
            use_pace=args.use_pace,
            stub_tts=args.stub_tts,
            real_tts=args.real_tts,
            stub_llm=args.stub_llm,
            llm_replay=args.llm_replay,
            strict=args.strict,
            model_id=args.model_id,
        )
    except Exception as e:
        print(f"Pipeline error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
