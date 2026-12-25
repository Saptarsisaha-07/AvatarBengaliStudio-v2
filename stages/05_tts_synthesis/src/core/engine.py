"""
TTS Synthesis Engine.
Coordinates text processing, multi-model concurrent execution, audio caching, and DB logging.
"""

import os
import re
import uuid
import time
from typing import List, Dict, Any, Optional, Callable
import concurrent.futures

from src.core.base_adapter import AudioResult, TTSAdapter
from src.core.registry import ModelRegistry
from src.utils.text_processor import TextProcessor
from src.utils.audio_utils import AudioUtils
from src.db.database import Database


# Must match the adapter's default (params.get("temperature", 1.0)).
DEFAULT_TEMPERATURE = 1.0


def effective_cache_name(cache_key: str, temperature=None) -> str:
    """
    File stem for cached audio. Layer 4's cache_key does not cover temperature, so a
    non-default temperature is appended -- otherwise changing it would silently return
    old audio. At the default temperature the name is exactly '<cache_key>', matching
    Layer 4's key; 0.8 gives '<cache_key>_t0p8'.
    """
    if temperature is None or float(temperature) == DEFAULT_TEMPERATURE:
        return str(cache_key)
    temp = f"{float(temperature):g}".replace(".", "p")
    return f"{cache_key}_t{temp}"


class TTSEngine:
    """Engine orchestrating synthesis runs across multiple adapters."""

    def __init__(self,
                 registry: Optional[ModelRegistry] = None,
                 db: Optional[Database] = None,
                 cache_dir: str = "data/audio_cache"):
        self.registry = registry or ModelRegistry.get_instance()
        self.db = db or Database()
        self.cache_dir = cache_dir
        AudioUtils.ensure_dir(self.cache_dir)

    def synthesize_single(self,
                          model_id: str,
                          text: str,
                          session_id: str = "",
                          save_to_db: bool = True,
                          **params) -> AudioResult:
        """Run synthesis for a single model.

        If `cache_key` is passed (Layer 4's key), audio is cached as
        <cache_dir>/<cache_key>.wav (plus a _t<temperature> suffix when temperature
        is not the default) and reused on later calls.
        """
        cache_key = params.pop("cache_key", None)
        cache_name = None
        if cache_key:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(cache_key)):
                raise ValueError(f"Unsafe cache_key: {cache_key!r}")
            cache_name = effective_cache_name(cache_key, params.get("temperature"))
            cfg = self.registry.get_config(model_id) if hasattr(self.registry, "get_config") else None
            for ext in ("wav", "mp3"):
                cached_path = os.path.join(self.cache_dir, f"{cache_name}.{ext}")
                if os.path.exists(cached_path):
                    with open(cached_path, "rb") as f:
                        audio_bytes = f.read()
                    sr = AudioUtils.get_sample_rate(audio_bytes)
                    return AudioResult(
                        model_id=model_id,
                        model_name=cfg.name if cfg else model_id,
                        model_type=cfg.type if cfg else "local",
                        provider="cache",
                        audio_bytes=audio_bytes,
                        sample_rate=sr,
                        format=ext,
                        duration_seconds=AudioUtils.get_audio_duration(audio_bytes, ext, sr),
                        text_processed=TextProcessor.normalize(text),
                        success=True,
                        audio_file_path=cached_path,
                        metadata={"cache_hit": True, "cache_key": cache_key},
                    )
        adapter = self.registry.get_adapter(model_id)
        if not adapter:
            return AudioResult(
                model_id=model_id,
                model_name=model_id,
                model_type="unknown",
                provider="unknown",
                success=False,
                error_message=f"Model ID '{model_id}' not found in registry."
            )

        cleaned_text = TextProcessor.normalize(text)
        result = adapter.synthesize(cleaned_text, **params)
        
        # Save audio file to disk if successful
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        if result.success and result.audio_bytes:
            if cache_key:
                audio_path = AudioUtils.save_audio_named(
                    result.audio_bytes, self.cache_dir, cache_name, ext=result.format)
                result.metadata["cache_hit"] = False
                result.metadata["cache_key"] = cache_key
            else:
                audio_path = AudioUtils.save_audio(
                    result.audio_bytes,
                    output_dir=self.cache_dir,
                    prefix=f"{model_id}",
                    ext=result.format
                )
            result.audio_file_path = audio_path
        else:
            audio_path = ""

        # Persist to database
        if save_to_db:
            run_record = {
                "id": run_id,
                "session_id": session_id,
                "timestamp": result.timestamp,
                "text_prompt": cleaned_text,
                "text_char_count": result.char_count,
                "model_id": result.model_id,
                "model_name": result.model_name,
                "model_type": result.model_type,
                "provider": result.provider,
                "voice": result.metadata.get("voice", ""),
                "latency_seconds": result.latency_seconds,
                "duration_seconds": result.duration_seconds,
                "real_time_factor": result.real_time_factor,
                "sample_rate": result.sample_rate,
                "audio_format": result.format,
                "estimated_cost": result.estimated_cost,
                "audio_file_path": audio_path,
                "status": "success" if result.success else "error",
                "error_message": result.error_message,
                "metadata": result.metadata
            }
            self.db.save_run(run_record)
            result.metadata["run_id"] = run_id

        return result

    def _safe_synthesize_item(self, model_id: str, text: str, session_id: str, **params) -> AudioResult:
        try:
            return self.synthesize_single(model_id, text, session_id, True, **params)
        except Exception as e:
            return AudioResult(
                model_id=model_id,
                model_name=model_id,
                model_type="unknown",
                provider="unknown",
                success=False,
                error_message=f"Execution error: {str(e)}",
            )

    def synthesize_batch(self,
                         model_ids: List[str],
                         text: str,
                         session_id: str = "",
                         progress_callback: Optional[Callable[[str, str, Optional[AudioResult]], None]] = None,
                         parallel: bool = False,
                         model_params: Optional[Dict[str, Dict[str, Any]]] = None,
                         **params) -> Dict[str, AudioResult]:
        """
        Run synthesis across multiple selected models.
        Supports sequential or parallel execution with live progress callbacks
        and optional per-model parameter overrides via `model_params`.
        """
        results: Dict[str, AudioResult] = {}
        if not model_ids:
            return results

        cleaned_text = TextProcessor.normalize(text)
        per_model = model_params or {}

        def _merged_params(mid: str) -> Dict[str, Any]:
            merged = dict(params)
            if mid in per_model and per_model[mid]:
                merged.update(per_model[mid])
            return merged

        if parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(model_ids))) as executor:
                future_to_model = {
                    executor.submit(self._safe_synthesize_item, mid, cleaned_text, session_id, **_merged_params(mid)): mid
                    for mid in model_ids
                }
                for future in concurrent.futures.as_completed(future_to_model):
                    mid = future_to_model[future]
                    res = future.result()
                    results[mid] = res
                    if progress_callback:
                        progress_callback(mid, "done" if res.success else "error", res)
        else:
            for mid in model_ids:
                if progress_callback:
                    progress_callback(mid, "running", None)
                res = self._safe_synthesize_item(mid, cleaned_text, session_id, **_merged_params(mid))
                results[mid] = res
                if progress_callback:
                    progress_callback(mid, "done" if res.success else "error", res)

        return results
