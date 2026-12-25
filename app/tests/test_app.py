"""
app/tests/test_app.py
---------------------
Tests the full-pipeline UI construction and helper functions.
"""

import os
from pathlib import Path
import pytest

from app.app import build_app, render_pipeline_stepper, _check_ffmpeg


def test_build_app():
    demo = build_app()
    assert demo is not None


def test_render_pipeline_stepper():
    # Idle
    idle_html = render_pipeline_stepper(-1)
    assert "Stage 1: Document Extraction" in idle_html
    assert "pending" in idle_html

    # In progress at stage 2
    active_html = render_pipeline_stepper(2)
    assert "done" in active_html
    assert "active" in active_html

    # Failed
    failed_html = render_pipeline_stepper(1, failed=True, fail_stage=1)
    assert "active" in failed_html

    # Awaiting character review before Stage 3
    review_html = render_pipeline_stepper(2, awaiting_review=True)
    assert "waiting" in review_html
    assert "Action Required" in review_html


def test_check_ffmpeg():
    # Function executes cleanly and returns bool
    res = _check_ffmpeg()
    assert isinstance(res, bool)

