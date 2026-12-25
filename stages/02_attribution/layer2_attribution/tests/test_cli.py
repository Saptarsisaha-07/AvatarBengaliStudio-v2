"""Tests for `python -m layer2_attribution` (cli.py): offline stub + replay modes."""

import json
import os
import subprocess
import sys

from layer2_attribution.cli import main, stub_segments

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIXTURES = os.path.join(_HERE, "fixtures")
_LAYER_ROOT = os.path.dirname(os.path.dirname(_HERE))

LQ, RQ = "“", "”"
_QUOTE_STORY = (
    "বাইরে তখন প্রচণ্ড বৃষ্টি পড়ছিল।\n"
    f"মিতা বলল, {LQ}বাবা, তুমি আজ যাবে না?{RQ}\n"
    f"বাবা বললেন, {LQ}না মা, আজ যাব না।{RQ}\n"
    f"রাহুল হেসে বলল, {LQ}তাহলে আমরা সবাই মিলে খেলব!{RQ}\n"
)


def _run(tmp_path, text, *extra):
    src = tmp_path / "in.txt"
    src.write_text(text, encoding="utf-8")
    out = tmp_path / "out.json"
    assert main([str(src), "-o", str(out), "--quiet", *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_stub_segments_quote_style_names_speakers():
    segs = stub_segments(_QUOTE_STORY, {})
    speakers = [s["speaker"] for s in segs]
    assert speakers == ["narrator", "narrator", "মিতা", "narrator", "বাবা", "narrator", "রাহুল"]


def test_stub_segments_tag_after_quote():
    segs = stub_segments(f"{LQ}আসছি,{RQ} মিতা বলল।", {})
    assert segs[0]["speaker"] == "মিতা"
    assert segs[-1]["speaker"] == "narrator"


def test_stub_cli_finds_three_characters_and_kinship_gender(tmp_path):
    data = _run(tmp_path, _QUOTE_STORY, "--stub")
    assert data["character_registry"] == ["মিতা", "বাবা", "রাহুল"]
    assert data["character_genders"]["বাবা"] == "male"
    assert "narrator" not in data["character_genders"]
    # Text is never dropped or duplicated.
    joined = "".join(s["text"] for s in data["segments"])
    assert joined.count("বৃষ্টি") == 1


def test_stub_cli_on_dash_style_fixture(tmp_path):
    with open(os.path.join(_FIXTURES, "multi_character_story.txt"), encoding="utf-8") as f:
        text = f.read()
    with open(os.path.join(_FIXTURES, "expected_attribution.json"), encoding="utf-8") as f:
        expected = json.load(f)
    data = _run(tmp_path, text, "--stub")
    assert set(data["character_registry"]) == {"মিতা", "বাবা", "রাহুল"}
    agree = sum(a["speaker"] == b["speaker"] for a, b in zip(expected, data["segments"]))
    assert agree >= 20, f"stub agreed on only {agree}/{len(expected)} speakers"


def test_replay_reproduces_labelled_fixture_exactly(tmp_path):
    with open(os.path.join(_FIXTURES, "multi_character_story.txt"), encoding="utf-8") as f:
        text = f.read()
    labelled = os.path.join(_FIXTURES, "expected_attribution.json")
    with open(labelled, encoding="utf-8") as f:
        expected = json.load(f)
    data = _run(tmp_path, text, "--replay", labelled)
    assert [(s["speaker"], s["text"]) for s in data["segments"]] == \
           [(s["speaker"], s["text"]) for s in expected]


def test_replay_uses_genders_from_full_attribution_file(tmp_path):
    golden = {
        "segments": [{"speaker": "narrator", "emotion": "neutral", "text": "মিতা বলল,"},
                     {"speaker": "মিতা", "emotion": "neutral", "text": "বাবা, তুমি আজ যাবে না?"}],
        "character_genders": {"মিতা": "female"},
    }
    gpath = tmp_path / "golden.json"
    gpath.write_text(json.dumps(golden, ensure_ascii=False), encoding="utf-8")
    data = _run(tmp_path, f"মিতা বলল, {LQ}বাবা, তুমি আজ যাবে না?{RQ}", "--replay", str(gpath))
    assert data["character_genders"] == {"মিতা": "female"}


def test_python_dash_m_entry_point(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text(_QUOTE_STORY, encoding="utf-8")
    out = tmp_path / "out.json"
    proc = subprocess.run([sys.executable, "-m", "layer2_attribution", str(src), "-o", str(out),
                           "--stub", "--quiet"], cwd=_LAYER_ROOT, capture_output=True, text=True,
                          encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["character_registry"]


def test_cli_missing_api_key_exits_cleanly_with_error(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LAYER2_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    src = tmp_path / "in.txt"
    src.write_text(_QUOTE_STORY, encoding="utf-8")
    out = tmp_path / "out.json"
    code = main([str(src), "-o", str(out), "--quiet"])
    assert code == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err
