"""
pipeline/tests/test_listening_lab.py
------------------------------------
Tests the listening lab harness and gating.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent


def test_listening_lab_refuses_without_run_real():
    env = os.environ.copy()
    env.pop("RUN_REAL", None)
    proc = subprocess.run(
        [sys.executable, str(_ROOT / "pipeline" / "tools" / "listening_lab.py")],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode != 0
    assert "RUN_REAL=1" in proc.stderr


def test_listening_lab_stub_execution():
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "lab_test"
        proc = subprocess.run(
            [sys.executable, str(_ROOT / "pipeline" / "tools" / "listening_lab.py"), "--stub", "--out-dir", str(out_dir)],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert (out_dir / "index.html").is_file()
        assert (out_dir / "01_speaker_consistency").is_dir()
        assert (out_dir / "10_emotions").is_dir()

