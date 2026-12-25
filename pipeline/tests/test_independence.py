"""
pipeline/tests/test_independence.py
-----------------------------------
Enforces Ground Rule 1:
"Layers stay independent. No layer folder may import another layer. Only the new
pipeline/ and app/ folders know about several layers."

Scans every Python file in every layer folder and fails if any imports a sibling
layer's package or imports from pipeline/ or app/.
"""

import ast
import os
from pathlib import Path
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent

# Layer folder relative paths and their forbidden sibling package names
LAYERS = {
    "Layer 1": {
        "path": _ROOT / "stages" / "01_extraction",
        "forbidden": {"layer2_attribution", "layer3_prosody", "layer4_voice_casting", "layer6_stitch", "pipeline", "app"},
    },
    "Layer 2": {
        "path": _ROOT / "stages" / "02_attribution",
        "forbidden": {"extractor", "layer3_prosody", "layer4_voice_casting", "layer6_stitch", "pipeline", "app"},
    },
    "Layer 3": {
        "path": _ROOT / "stages" / "03_prosody",
        "forbidden": {"extractor", "layer2_attribution", "layer4_voice_casting", "layer6_stitch", "pipeline", "app"},
    },
    "Layer 4": {
        "path": _ROOT / "stages" / "04_voice_casting",
        "forbidden": {"extractor", "layer2_attribution", "layer3_prosody", "layer6_stitch", "pipeline", "app"},
    },
    "Layer 5": {
        "path": _ROOT / "stages" / "05_tts_synthesis",
        "forbidden": {"extractor", "layer2_attribution", "layer3_prosody", "layer4_voice_casting", "layer6_stitch", "pipeline", "app"},
    },
    "Layer 6": {
        "path": _ROOT / "stages" / "06_audio_stitching",
        "forbidden": {"extractor", "layer2_attribution", "layer3_prosody", "layer4_voice_casting", "pipeline", "app"},
    },
}


def test_layer_independence():
    violations = []

    for layer_name, spec in LAYERS.items():
        folder = spec["path"]
        forbidden = spec["forbidden"]
        assert folder.is_dir(), f"Layer directory does not exist: {folder}"

        for root, _dirs, files in os.walk(folder):
            for f in files:
                if not f.endswith(".py"):
                    continue
                file_path = Path(root) / f

                with open(file_path, "r", encoding="utf-8", errors="ignore") as py_file:
                    try:
                        tree = ast.parse(py_file.read(), filename=str(file_path))
                    except Exception as e:
                        violations.append(f"Failed to parse {file_path}: {e}")
                        continue

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top_mod = alias.name.split(".")[0]
                            if top_mod in forbidden:
                                violations.append(
                                    f"[{layer_name}] {file_path.name}:{node.lineno} imports forbidden sibling '{alias.name}'"
                                )
                    elif isinstance(node, ast.ImportFrom):
                        # node.level == 0 indicates an absolute import
                        if node.level == 0 and node.module:
                            top_mod = node.module.split(".")[0]
                            if top_mod in forbidden:
                                violations.append(
                                    f"[{layer_name}] {file_path.name}:{node.lineno} imports from forbidden sibling '{node.module}'"
                                )

    assert not violations, "Layer independence violations detected:\n" + "\n".join(violations)

