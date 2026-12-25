"""
app/app.py
----------
Avatar Studio — Bengali Audiobook TTS Pipeline
Full-pipeline web application running on port 7870.

End-to-end workflow:
  Input (PDF / .txt / pasted text)
  -> Run Layers 1-2 (subprocess via pipeline/run.py)
  -> Character Review Screen (editable genders table -> genders.json)
  -> Run Layers 3-6 (subprocess via pipeline/run.py)
  -> Play Audio (MP3/WAV) + Download timeline.json, report.json, audio
  -> Visible warnings: skipped chunks, unknown_gender_characters, limiter warning, missing ffmpeg.
"""

import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd

# Ensure root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

from pipeline.run import run_pipeline


# ---------------------------------------------------------------------------
# Styling & Theme (Avatar Studio Design Tokens)
# ---------------------------------------------------------------------------
_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400;1,6..72,500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Noto+Serif+Bengali:wght@400;500;600;700&display=swap" rel="stylesheet">
"""

_CSS = """
:root{
  --ink-950:#0F1117; --ink-900:#181B24; --ink-850:#1F2330; --ink-800:#2A2F3E; --ink-750:#343A4B;
  --paper:#EDE7D8; --paper-dim:#ABA391; --paper-faint:#716B5B;
  --brass:#D2A353; --brass-bright:#E8BE72; --brass-dim:#8C6E37; --brass-glow:rgba(210,163,83,0.16);
  --teal:#67958A; --teal-bright:#84B3A7; --teal-glow:rgba(103,149,138,0.18);
  --ruby:#C35D5D; --ruby-dim:rgba(195,93,93,0.15);
  --amber:#D4973B; --amber-dim:rgba(212,151,59,0.15);
}
.gradio-container{background:var(--ink-950) !important; font-family:'IBM Plex Sans', sans-serif !important;}
body{background:var(--ink-950) !important;}

#topbar{display:flex;align-items:center;justify-content:space-between;padding:14px 8px;border-bottom:1px solid var(--ink-800);margin-bottom:8px;}
#topbar .word{font-family:'Newsreader',serif;font-size:20px;color:var(--paper);}
#topbar .word em{font-style:italic;color:var(--brass);}
#topbar .status{display:flex;align-items:center;gap:8px;font-family:'IBM Plex Mono',monospace;font-size:11px;color:var(--paper-dim);border:1px solid var(--ink-750);padding:6px 13px 6px 10px;border-radius:20px;}
#topbar .status .dot{width:6px;height:6px;border-radius:50%;background:var(--teal);}

#hero{text-align:center;padding:32px 20px 20px;}
#hero .kicker{font-family:'IBM Plex Mono',monospace;font-size:11.5px;color:var(--brass);margin-bottom:12px;letter-spacing:0.05em;text-transform:uppercase;}
#hero h1{font-family:'Newsreader',serif;font-weight:400;font-size:44px;color:var(--paper);margin:0 0 12px;}
#hero h1 em{font-style:italic;color:var(--brass);}
#hero p{color:var(--paper-dim);font-size:15px;max-width:52ch;margin:0 auto;line-height:1.6;}

.sec-head{display:flex;align-items:center;gap:10px;margin:20px 0 10px;}
.sec-head h2{font-family:'Newsreader',serif;font-style:italic;font-weight:500;font-size:18px;color:var(--paper);margin:0;}

.avatar-panel{background:linear-gradient(180deg,var(--ink-900),var(--ink-850)) !important;border:1px solid var(--ink-800) !important;border-radius:8px !important;padding:20px !important;margin-bottom:16px !important;}

.bn-textarea textarea{background:var(--ink-950) !important;border:1px solid var(--ink-800) !important;color:var(--paper) !important;font-family:'Noto Serif Bengali',serif !important;font-size:15px !important;line-height:1.8 !important;border-radius:6px !important;}
.bn-textarea textarea:focus{border-color:var(--brass) !important;box-shadow:0 0 0 3px var(--brass-glow) !important;}
.bn-textarea label span{color:var(--paper-dim) !important;font-family:'IBM Plex Sans',sans-serif !important;font-size:12px !important;}
.bn-file{background:var(--ink-950) !important;border:1px dashed var(--ink-800) !important;border-radius:6px !important;}
.bn-file label span{color:var(--paper-dim) !important;font-size:12px !important;}

.gold-btn{background:linear-gradient(180deg,var(--brass-bright),var(--brass)) !important;color:var(--ink-950) !important;font-weight:600 !important;font-size:14px !important;padding:12px 24px !important;border-radius:6px !important;border:none !important;box-shadow:0 8px 18px -8px rgba(210,163,83,0.55) !important;cursor:pointer;}
.gold-btn:hover{filter:brightness(1.05);}

.teal-btn{background:linear-gradient(180deg,var(--teal-bright),var(--teal)) !important;color:var(--ink-950) !important;font-weight:600 !important;font-size:14px !important;padding:12px 24px !important;border-radius:6px !important;border:none !important;box-shadow:0 8px 18px -8px rgba(103,149,138,0.55) !important;cursor:pointer;}
.teal-btn:hover{filter:brightness(1.05);}

.stepper{display:flex;flex-direction:column;gap:4px;padding:4px 0;}
.step{display:flex;align-items:center;gap:12px;padding:8px 6px;position:relative;}
.step:not(:last-child)::after{content:'';position:absolute;left:13px;top:32px;bottom:-4px;width:1px;background:var(--ink-800);}
.step-icon{width:26px;height:26px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;position:relative;z-index:1;background:var(--ink-950);border:1.5px solid var(--ink-750);color:var(--teal-bright);}
.step.done .step-icon{border-color:var(--teal);}
.step.active .step-icon{border-color:var(--brass-dim);color:var(--brass);}
.step.active .step-icon:empty::before{content:'';position:absolute;inset:-3px;border-radius:50%;border:1.5px solid transparent;border-top-color:var(--brass);animation:spin .9s linear infinite;}
.step.waiting .step-icon{border-color:var(--amber);color:var(--brass-bright);background:var(--amber-dim);}
.step-label{font-size:13.5px;color:var(--paper-faint);}
.step.done .step-label,.step.active .step-label,.step.waiting .step-label{color:var(--paper);}
.step-name{font-weight:500;}
.step-desc{color:var(--paper-faint);font-size:12px;margin-left:6px;}
.step.waiting .step-desc{color:var(--brass-bright);font-weight:500;}
.review-banner{margin-top:10px;padding:10px 14px;border-radius:6px;background:var(--amber-dim);border:1px solid var(--amber);color:var(--paper);font-size:13px;}
.review-banner b{color:var(--brass-bright);}
@keyframes spin{to{transform:rotate(360deg);}}

.warning-card{background:var(--ink-900);border:1px solid var(--amber);border-left:4px solid var(--amber);border-radius:6px;padding:12px 16px;margin:10px 0;color:var(--paper);}
.warning-card h4{margin:0 0 4px;font-size:13.5px;color:var(--brass-bright);display:flex;align-items:center;gap:8px;}
.warning-card p{margin:0;font-size:12.5px;color:var(--paper-dim);}

.error-card{background:var(--ink-900);border:1px solid var(--ruby);border-left:4px solid var(--ruby);border-radius:6px;padding:12px 16px;margin:10px 0;color:var(--paper);}
.error-card h4{margin:0 0 4px;font-size:13.5px;color:var(--ruby);display:flex;align-items:center;gap:8px;}
.error-card p{margin:0;font-size:12.5px;color:var(--paper-dim);}

.info-note{font-size:12px;color:var(--paper-dim);background:var(--ink-950);padding:8px 12px;border-radius:4px;border:1px solid var(--ink-800);margin:8px 0;}

footer{visibility:hidden;}
"""

_CHECK = ('<svg width="12" height="12" viewBox="0 0 24 24" fill="none" '
          'stroke="currentColor" stroke-width="2.4"><path d="M5 13l4 4L19 7"/></svg>')
_CROSS = ('<svg width="12" height="12" viewBox="0 0 24 24" fill="none" '
          'stroke="#BD6146" stroke-width="2.4"><path d="M6 6l12 12M18 6L6 18"/></svg>')
_PAUSE = ('<svg width="12" height="12" viewBox="0 0 24 24" fill="none" '
          'stroke="currentColor" stroke-width="2.4"><path d="M9 6v12M15 6v12"/></svg>')

_STEPS = [
    ("Stage 1: Document Extraction", "PyMuPDF direct text & Gemini Vision OCR"),
    ("Stage 2: Character Attribution", "Gemini dialogue attribution & gender detection"),
    ("Stage 3: Prosody & Pauses", "segment splitting, Bengali pauses and pace"),
    ("Stage 4: Voice Casting", "speaker seeds, acoustic pitch/speed mapping"),
    ("Stage 5: Audio Generation", "synthesis via Gemini TTS / ElevenLabs v3 / IndicParler-TTS"),
    ("Stage 6: Audio Stitching", "gapless concatenation and loudness mastering"),
]


def render_pipeline_stepper(
    current: int,
    failed: bool = False,
    fail_stage: int = -1,
    awaiting_review: bool = False,
) -> str:
    rows = []
    for i, (name, desc) in enumerate(_STEPS):
        if failed and i == fail_stage:
            status, icon = "active", _CROSS
            step_desc = desc
        elif awaiting_review and i == current:
            status, icon = "waiting", _PAUSE
            step_desc = "Paused — please give your character gender input below and click Generate Full Audiobook"
        elif i < current:
            status, icon = "done", _CHECK
            step_desc = desc
        elif i == current:
            status, icon = "active", ""
            step_desc = desc
        else:
            status, icon = "pending", ""
            step_desc = desc

        desc_html = f'<span class="step-desc">— {step_desc}</span>' if (step_desc and status != "pending") else ""
        rows.append(
            f'<div class="step {status}">'
            f'  <div class="step-icon">{icon}</div>'
            f'  <div class="step-label"><span class="step-name">{name}</span>{desc_html}</div>'
            f'</div>'
        )
    banner = (
        '<div class="review-banner">'
        '<b>Action Required (Before Stage 3):</b> Review and update character genders in '
        '<b>3. Character &amp; Voice Review</b> below, then click <b>Generate Full Audiobook</b> to continue.'
        '</div>'
        if awaiting_review and not failed
        else ""
    )
    return f'<div class="stepper">{"".join(rows)}</div>{banner}'


def _check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# App Logic
# ---------------------------------------------------------------------------

def run_stages_1_and_2(
    pasted_text: str,
    file_obj,
    stub_mode: bool = False,
    stub_llm: bool = False,
):
    """Executes Stage 1 (Layer 1) and Stage 2 (Layer 2) to extract text and detect characters."""
    run_id = f"audiobook_{uuid.uuid4().hex[:8]}"
    run_dir = _ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    input_file = None
    if file_obj is not None:
        input_file = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", str(file_obj))

    if not input_file and not (pasted_text and pasted_text.strip()):
        raise gr.Error("Please provide input text or upload a .txt / .pdf document.")

    # Yield Stage 1 active
    yield (
        render_pipeline_stepper(0),
        run_id,
        gr.update(visible=False),                    # review panel
        gr.update(value=[], interactive=True),       # characters table
        gr.update(visible=True),                     # generate button
        "",                                          # warnings
        gr.update(visible=False),                    # results panel
        None,                                        # audio player
        None, None, None,                            # downloads
    )

    current_stage = 1
    try:
        # Stage 1: Extraction
        run_pipeline(
            input_source=input_file,
            text_content=pasted_text if not input_file else None,
            from_stage=1,
            to_stage=1,
            run_id=run_id,
            stub_tts=stub_mode,
            stub_llm=stub_llm,
        )

        # Stage 1 done -> move to Stage 2 active
        current_stage = 2
        yield (
            render_pipeline_stepper(1),
            run_id,
            gr.update(visible=False),
            gr.update(value=[], interactive=True),
            gr.update(visible=True),
            "",
            gr.update(visible=False),
            None,
            None, None, None,
        )

        # Stage 2: Character Attribution
        run_pipeline(
            from_stage=2,
            to_stage=2,
            run_id=run_id,
            stub_tts=stub_mode,
            stub_llm=stub_llm,
        )
    except Exception as e:
        fail_idx = current_stage - 1
        yield (
            render_pipeline_stepper(fail_idx, failed=True, fail_stage=fail_idx),
            run_id,
            gr.update(visible=False),
            gr.update(value=[], interactive=True),
            gr.update(visible=True),
            f'<div class="error-card"><h4>Analysis Failed (Stage {current_stage})</h4><p>{e}</p></div>',
            gr.update(visible=False),
            None,
            None, None, None,
        )
        return

    # Load 02_attribution.json to populate character review table
    attr_path = run_dir / "02_attribution.json"
    if not attr_path.is_file():
        raise gr.Error("02_attribution.json was not generated.")

    with open(attr_path, "r", encoding="utf-8") as f:
        attr = json.load(f)

    registry = attr.get("character_registry", [])
    genders = attr.get("character_genders", {})

    table_data = []
    for char_name in registry:
        g = genders.get(char_name, "unknown")
        table_data.append([char_name, g])

    # Check for unknown gender characters
    unknowns = [name for name, g in genders.items() if g == "unknown"]
    warning_html = ""
    if unknowns:
        warning_html += (
            f'<div class="warning-card">'
            f'  <h4>Unknown Character Genders Detected ({len(unknowns)})</h4>'
            f'  <p>The following characters could not be automatically determined: <b>{", ".join(unknowns)}</b>. '
            f'Please review and specify their gender in the table below before generating speech.</p>'
            f'</div>'
        )

    yield (
        render_pipeline_stepper(2, awaiting_review=True),
        run_id,
        gr.update(visible=True),                          # show review panel
        gr.update(value=table_data, interactive=True),    # characters table
        gr.update(visible=True),                          # show generate button
        warning_html,
        gr.update(visible=False),
        None,
        None, None, None,
    )


def run_stages_3_to_6(
    run_id: str,
    book_id: str,
    characters_table,
    tts_model: str = "gemini_tts_flash",
    stub_mode: bool = False,
    use_pace: bool = True,
):
    """Executes Stages 3 through 6 using the reviewed genders table."""
    if not run_id:
        raise gr.Error("No active run found. Please analyze text first.")

    run_dir = _ROOT / "runs" / run_id
    if not (run_dir / "02_attribution.json").is_file():
        raise gr.Error("Previous attribution step not found for this run.")

    # Save edited genders table to genders.json
    genders_dict = {}
    if characters_table is not None:
        # Handle DataFrame or list of rows
        rows = characters_table.values.tolist() if hasattr(characters_table, "values") else characters_table
        for row in rows:
            if len(row) >= 2:
                name, gen = str(row[0]).strip(), str(row[1]).strip().lower()
                if gen not in ("male", "female", "unknown"):
                    gen = "unknown"
                genders_dict[name] = gen

    genders_file = run_dir / "genders.json"
    with open(genders_file, "w", encoding="utf-8") as f:
        json.dump(genders_dict, f, ensure_ascii=False, indent=2)

    # Keep review panel & character table visible, lock table, and hide only the Generate button
    yield (
        render_pipeline_stepper(2),
        "",
        gr.update(visible=True),           # keep character review visible
        gr.update(interactive=False),      # lock character table once finalized
        gr.update(visible=False),          # hide Generate Full Audiobook button
        gr.update(visible=False),
        None,
        None, None, None,
    )

    has_ffmpeg = _check_ffmpeg()
    effective_book_id = (book_id or "").strip() or "default_book"
    effective_model_id = tts_model or "gemini_tts_flash"

    current_stage = 3
    try:
        for stage_num in (3, 4, 5, 6):
            current_stage = stage_num
            yield (
                render_pipeline_stepper(stage_num - 1),
                "",
                gr.update(visible=True),
                gr.update(interactive=False),
                gr.update(visible=False),
                gr.update(visible=False),
                None,
                None, None, None,
            )
            run_pipeline(
                from_stage=stage_num,
                to_stage=stage_num,
                run_id=run_id,
                book_id=effective_book_id,
                genders_file=str(genders_file),
                use_pace=use_pace,
                stub_tts=stub_mode,
                real_tts=not stub_mode,
                model_id=effective_model_id,
            )
    except Exception as e:
        fail_idx = current_stage - 1
        yield (
            render_pipeline_stepper(fail_idx, failed=True, fail_stage=fail_idx),
            f'<div class="error-card"><h4>Audiobook Generation Failed (Stage {current_stage})</h4><p>{e}</p></div>',
            gr.update(visible=True),   # keep review panel visible
            gr.update(interactive=True),
            gr.update(visible=True),   # restore Generate button so user can switch model & retry
            gr.update(visible=False),
            None,
            None, None, None,
        )
        return

    # Check output artifacts
    mp3_path = run_dir / "06_story.mp3"
    wav_path = run_dir / "06_story.wav"
    audio_file = mp3_path if mp3_path.is_file() else wav_path

    timeline_file = run_dir / "timeline.json"
    report_file = run_dir / "report.json"
    casting_file = run_dir / "04_casting.json"

    # Compile warnings
    warnings_list = []
    if not has_ffmpeg:
        warnings_list.append(
            '<div class="warning-card">'
            '  <h4>Notice: FFmpeg Not Found on PATH</h4>'
            '  <p>Final audio was mastered and exported as uncompressed <b>16-bit WAV (06_story.wav)</b>. '
            'To export MP3 files directly, install ffmpeg and add it to your system PATH.</p>'
            '</div>'
        )

    if report_file.is_file():
        try:
            with open(report_file, "r", encoding="utf-8") as rf:
                rep = json.load(rf)
                skipped = rep.get("chunks_skipped_count", 0)
                if skipped > 0:
                    err_hint = ""
                    manifest_file = run_dir / "05_manifest.json"
                    if manifest_file.is_file():
                        try:
                            with open(manifest_file, "r", encoding="utf-8") as mf:
                                manifest_items = json.load(mf)
                            sample_errs = []
                            for item in manifest_items:
                                if not item.get("success") and item.get("error"):
                                    msg = str(item["error"])
                                    if msg not in sample_errs:
                                        sample_errs.append(msg)
                                    if len(sample_errs) >= 2:
                                        break
                            if sample_errs:
                                err_hint = "<br><b>Reason:</b> " + " | ".join(sample_errs)
                        except Exception:
                            pass
                    warnings_list.append(
                        f'<div class="warning-card">'
                        f'  <h4>Chunks Skipped During Stitching ({skipped})</h4>'
                        f'  <p>{skipped} audio chunks had errors or were silent and had to be skipped.{err_hint}</p>'
                        f'</div>'
                    )
                limiter = rep.get("limiter", {})
                if limiter.get("warning"):
                    warnings_list.append(
                        f'<div class="warning-card">'
                        f'  <h4>Peak Limiter Notice</h4>'
                        f'  <p>{limiter.get("warning")}</p>'
                        f'</div>'
                    )
        except Exception:
            pass

    if casting_file.is_file():
        try:
            with open(casting_file, "r", encoding="utf-8") as cf:
                cast = json.load(cf)
                diag = cast.get("diagnostic_summary", {})
                unknown_genders = diag.get("unknown_gender_characters", [])
                if unknown_genders:
                    warnings_list.append(
                        f'<div class="warning-card">'
                        f'  <h4>Unresolved Character Genders ({len(unknown_genders)})</h4>'
                        f'  <p>Characters cast with neutral/unknown voice assignment: {", ".join(unknown_genders)}</p>'
                        f'</div>'
                    )
        except Exception:
            pass

    warnings_html = "".join(warnings_list)

    # Done! Stepper at 6 (all done) — keep character table visible, button stays hidden
    yield (
        render_pipeline_stepper(6),
        warnings_html,
        gr.update(visible=True),       # keep character review panel visible
        gr.update(interactive=False),  # keep character table locked
        gr.update(visible=False),      # keep Generate button hidden
        gr.update(visible=True),       # Show results panel
        str(audio_file) if audio_file.is_file() else None,
        str(audio_file) if audio_file.is_file() else None,
        str(timeline_file) if timeline_file.is_file() else None,
        str(report_file) if report_file.is_file() else None,
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Avatar Studio — Bengali Audiobook Pipeline") as demo:
        run_id_state = gr.State("")

        gr.HTML(
            '<div id="topbar">'
            '  <div class="word">Avatar <em>Audiobook Studio</em></div>'
            '  <div class="status"><span class="dot"></span> Full Pipeline Ready</div>'
            '</div>'
            '<div id="hero">'
            '  <div class="kicker">6-Stage End-to-End Bengali TTS Pipeline</div>'
            '  <h1>Avatar <em>Studio</em></h1>'
            '  <p>Upload a PDF or paste Bengali text. Analyze characters and emotions, refine voices, and master complete multi-speaker audiobooks.</p>'
            '</div>'
        )

        gr.HTML('<div class="sec-head"><h2>1. Source Story Input</h2></div>')
        with gr.Group(elem_classes=["avatar-panel"]):
            with gr.Row():
                pasted_text = gr.Textbox(
                    label="Paste Bengali Story",
                    placeholder="এখানে বাংলা গল্পের পাঠ্য পেস্ট করুন…\n\nউদাহরণ:\nবাইরে তখন প্রচণ্ড বৃষ্টি। স্টেশনের ছোট্ট অপেক্ষাকক্ষটায় বসে ছিল রাহুল, মিতা আর তাদের বাবা। রাতের শেষ ট্রেনটি আসতে আর মাত্র দশ মিনিট বাকি।\nমিতা জানালার দিকে তাকিয়ে আস্তে বলল, \"বাবা, তুমি সত্যিই আমাদের সঙ্গে যাবে না?\"",
                    lines=8,
                    elem_classes=["bn-textarea"],
                    scale=3,
                )
                file_upload = gr.File(
                    label="Upload PDF or TXT Document",
                    file_types=[".txt", ".pdf"],
                    elem_classes=["bn-file"],
                    scale=2,
                )

            with gr.Row():
                book_id_input = gr.Textbox(
                    label="Book / Story ID (shares character voices across chapters)",
                    value="default_book",
                    placeholder="e.g. pather_panchali",
                )
                tts_model_input = gr.Dropdown(
                    label="TTS Model (Stage 5)",
                    choices=[
                        ("Gemini 2.5 Flash TTS (Google)", "gemini_tts_flash"),
                        ("ElevenLabs v3 (Expressive)", "elevenlabs_v3"),
                        ("IndicParler-TTS Bengali (Local)", "indic_parler_bengali"),
                    ],
                    value="gemini_tts_flash",
                )

            analyze_btn = gr.Button("Analyze Story & Detect Characters", elem_classes=["gold-btn"])

        # Stepper Progress Display
        gr.HTML('<div class="sec-head"><h2>2. Pipeline Execution</h2></div>')
        with gr.Group(elem_classes=["avatar-panel"], elem_id="pipeline-stepper"):
            stepper_html = gr.HTML(render_pipeline_stepper(-1))

        # Warnings & Status
        warnings_box = gr.HTML("")

        # Character Review Screen
        with gr.Group(elem_classes=["avatar-panel"], visible=False, elem_id="review-panel") as review_panel:
            gr.HTML(
                '<div class="sec-head"><h2>3. Character & Voice Review</h2></div>'
                '<p class="info-note"><b>Voice Consistency Note:</b> Voices and acoustic seed assignments are generated '
                'and persisted in the voice registry after the first run to maintain speaker consistency across stories and chapters. '
                'Review the inferred genders below and update any unknown values before synthesis.</p>'
            )

            characters_table = gr.Dataframe(
                headers=["Character Name", "Gender (male / female / unknown)"],
                datatype=["str", "str"],
                column_count=(2, "fixed"),
                interactive=True,
                label="Characters & Gender Mapping",
            )

            generate_audio_btn = gr.Button("Generate Full Audiobook", elem_classes=["teal-btn"])

        # Results & Mastered Audio
        with gr.Group(elem_classes=["avatar-panel"], visible=False, elem_id="results-panel") as results_panel:
            gr.HTML('<div class="sec-head"><h2>4. Mastered Audiobook</h2></div>')
            audio_player = gr.Audio(label="Audiobook Playback", type="filepath")

            with gr.Row():
                download_audio = gr.File(label="Audio File (MP3 / WAV)")
                download_timeline = gr.File(label="Timeline Metadata (timeline.json)")
                download_report = gr.File(label="Mastering Report (report.json)")

        # Wiring Stage 1 & 2 -> auto-scroll to review panel when ready
        analyze_btn.click(
            fn=run_stages_1_and_2,
            inputs=[pasted_text, file_upload],
            outputs=[
                stepper_html,
                run_id_state,
                review_panel,
                characters_table,
                generate_audio_btn,
                warnings_box,
                results_panel,
                audio_player,
                download_audio,
                download_timeline,
                download_report,
            ],
        ).then(
            fn=None,
            inputs=None,
            outputs=None,
            js="() => { const el = document.getElementById('review-panel'); if (el && el.offsetParent !== null) { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); } }",
        )

        # Wiring Stage 3 through 6 -> scroll to stepper on start, then to results when done
        generate_audio_btn.click(
            fn=run_stages_3_to_6,
            inputs=[run_id_state, book_id_input, characters_table, tts_model_input],
            outputs=[
                stepper_html,
                warnings_box,
                review_panel,
                characters_table,
                generate_audio_btn,
                results_panel,
                audio_player,
                download_audio,
                download_timeline,
                download_report,
            ],
            js="(...args) => { const el = document.getElementById('pipeline-stepper'); if (el) { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); } return args; }",
        ).then(
            fn=None,
            inputs=None,
            outputs=None,
            js="() => { const el = document.getElementById('results-panel'); if (el && el.offsetParent !== null) { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); } }",
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7870, css=_CSS, head=_HEAD)
