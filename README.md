# Avatar Bengali Studio v2

An end-to-end, 6-stage pipeline for producing mastered, expressive multi-speaker Bengali audiobooks from PDF documents, text files, or raw Bengali text.

---

## Architecture

The pipeline processes an input story through six isolated stages connected strictly via contract-validated artifacts under `runs/<run_id>/`. Each stage runs in its own subprocess managed by `pipeline/run.py`, and the unified Gradio studio in `app/app.py` provides an interactive workflow with step-by-step progress, character gender review, and mastered audio playback.

```text
AvatarBengaliStudio/
├── app/                              # Unified Full-Pipeline Web Studio (Gradio, port 7870)
│   ├── app.py                        # Interactive 2-phase UI with character review & audio player
│   └── tests/                        # UI unit tests
├── pipeline/                         # End-to-end orchestrator, contracts & evaluation suite
│   ├── config.yaml                   # Stage directory paths & model defaults
│   ├── contracts.py                  # Schema & integrity validators for stages 1–6
│   ├── run.py                        # Subprocess-isolated CLI orchestrator
│   ├── tools/
│   │   └── listening_lab.py          # 10-experiment acoustic verification suite
│   └── tests/                        # Connection, independence, contract & lab tests
├── stages/                           # Six independent pipeline stages
│   ├── 01_extraction/                # Stage 1: PyMuPDF direct extraction & Gemini Vision OCR
│   ├── 02_attribution/               # Stage 2: Gemini LLM speaker, emotion & gender attribution
│   ├── 03_prosody/                   # Stage 3: Bengali punctuation pauses, packing & pace
│   ├── 04_voice_casting/             # Stage 4: Multi-speaker casting, seeds & cache keys
│   ├── 05_tts_synthesis/             # Stage 5: Gemini 2.5 Flash TTS, ElevenLabs v3 & IndicParler-TTS
│   └── 06_audio_stitching/           # Stage 6: Parallel Pass-1 streaming stitcher & EBU R128 mastering
├── .env.example                      # Environment variable template (GEMINI_API_KEY, ELEVENLABS_API_KEY, HF_TOKEN)
├── .gitignore                        # Excludes secrets, caches, DBs & generated run artifacts
└── requirements.txt                  # Unified Python dependencies
```

---

## End-to-End Stage Flow

Each run writes its intermediate and final artifacts to `runs/<run_id>/`:

| Stage | Input | Output Artifacts | Responsibility |
|---|---|---|---|
| **1. Extraction** | PDF / `.txt` / raw text | `01_text.txt` | PyMuPDF direct extraction, batched Gemini Vision OCR, Unicode cleanup |
| **2. Attribution** | `01_text.txt` | `02_attribution.json` | Gemini dialogue segmentation, 14-emotion tagging, gender inference |
| **3. Prosody** | `02_attribution.json` | `03_prosody.json` | Sentence chunking & packing, Bengali pause mapping (`pause_after_ms`), pace |
| **4. Voice Casting** | `03_prosody.json` | `04_casting.json`, `04_casting_chunks.json` | Speaker registry, voice recipes, deterministic seeds, model-scoped cache keys |
| **5. TTS Synthesis** | `04_casting_chunks.json` | `05_manifest.json` | Multi-model synthesis (`gemini_tts_flash`, `elevenlabs_v3`, `indic_parler_bengali`, or `--stub`) |
| **6. Audio Stitching** | `05_manifest.json` | `06_story.mp3` / `.wav`, `timeline.json`, `report.json` | Parallel Pass-1 DSP, gapless stitching, loudness normalization & limiting |

---

## Installation & Prerequisites

### 1. System Tools

1. **Python**: 3.10 – 3.13
2. **FFmpeg** *(required for MP3 output & MP3 decoding; falls back to 16-bit WAV if absent)*:
   - Windows: `winget install Gyan.FFmpeg`
   - Linux: `sudo apt install ffmpeg`
   - macOS: `brew install ffmpeg`

### 2. Python Environment

```bash
pip install -r requirements.txt
# Optional — only needed if running local IndicParler-TTS (indic_parler_bengali):
pip install git+https://github.com/huggingface/parler-tts.git
```

### 3. Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
LAYER2_MODEL=gemini-3.5-flash-lite

ELEVENLABS_API_KEY=your_elevenlabs_api_key_here
HF_TOKEN=your_huggingface_token_here
RUN_REAL=1
```

---

## Running the Full Pipeline

### Option A: Unified Web Studio

Launch the end-to-end Gradio studio:

```bash
python app/app.py
```

Open **http://localhost:7870** in your browser.

**Workflow:**
1. Upload a `.pdf` or `.txt` file, or paste raw Bengali text, and select your Stage 5 TTS model (`gemini_tts_flash`, `elevenlabs_v3`, or `indic_parler_bengali`).
2. Click **Analyze Story & Detect Characters** (executes Stages 1–2).
3. Review or edit inferred character genders (`male` / `female` / `unknown`) in the interactive table.
4. Click **Generate Full Audiobook** (executes Stages 3–6) to play the mastered audio and download `06_story.mp3` / `.wav`, `timeline.json`, and `report.json`.

### Option B: Pipeline CLI (`pipeline/run.py`)

```bash
# Production run (Gemini extraction/attribution + Gemini 2.5 Flash TTS)
python pipeline/run.py --input book.pdf --real-tts

# Use ElevenLabs v3 or local IndicParler-TTS
python pipeline/run.py --input story.txt --real-tts --model-id elevenlabs_v3
python pipeline/run.py --input story.txt --real-tts --model-id indic_parler_bengali

# Fast end-to-end verification with stubs (no API keys or GPU required)
python pipeline/run.py --input story.txt --stub-tts --stub-llm
```

#### Partial Re-runs & Shared Book Registry
```bash
# Share a persistent voice_registry.json across multiple chapters of the same book
python pipeline/run.py --input ch1.txt --book-id pather_panchali --run-id ch1 --stub-tts
python pipeline/run.py --input ch2.txt --book-id pather_panchali --run-id ch2 --stub-tts

# Resume an existing run from Stage 3 through Stage 6
python pipeline/run.py --run-id my_run --from-stage 3 --to-stage 6 --stub-tts

# Golden-file Stage 2 replay
python pipeline/run.py --input story.txt --llm-replay labelled_attribution.json --stub-tts
```

---

## Running Tests

Run the pipeline integration, contract, independence, and UI tests from the repository root:

```bash
python -m pytest pipeline/tests app/tests -v
```

Run individual stage unit test suites:

```bash
python -m unittest discover -s stages/01_extraction/tests -t stages/01_extraction
python -m pytest stages/02_attribution/layer2_attribution/tests
python -m pytest stages/03_prosody/layer3_prosody/tests
python -m pytest stages/04_voice_casting/layer4_voice_casting/tests
cd stages/05_tts_synthesis && python -m pytest tests
python -m pytest stages/06_audio_stitching/layer6_stitch/tests
```
