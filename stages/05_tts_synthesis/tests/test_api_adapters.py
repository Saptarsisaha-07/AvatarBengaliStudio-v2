"""
Unit tests for Layer 5 cloud API TTS adapters, continuity plumbing, and MP3/WAV caching.
All network calls are mocked — no external API keys or internet access required.
"""

import base64
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.adapters import ElevenLabsAdapter, GeminiTTSAdapter
from src.adapters.base_api import is_placeholder_value
from src.core.base_adapter import AudioResult, ModelConfig
from src.core.casting_runner import run_casting
from src.core.engine import TTSEngine
from src.utils.audio_utils import AudioUtils


def _sample_wav_bytes(samples: int = 2400, sr: int = 24000) -> bytes:
    arr = np.zeros(samples, dtype=np.float32)
    return AudioUtils.numpy_to_wav_bytes(arr, sample_rate=sr)


def _mock_response(status_code: int = 200, *, json_data=None, content: bytes = b"", headers=None, text: str = ""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.content = content
    resp.headers = headers or {}
    resp.text = text
    resp.reason = "OK" if resp.ok else "Error"
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


class TestPlaceholderDetection(unittest.TestCase):
    def test_placeholder_values_rejected(self):
        for val in ("", "   ", None, "your_gemini_api_key_here", "YOUR_KEY_HERE", "<API_KEY>", "changeme"):
            self.assertTrue(is_placeholder_value(val), f"Expected placeholder: {val!r}")
        self.assertFalse(is_placeholder_value("sk_live_real_secret_123"))


class TestGeminiTTSAdapter(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(
            id="gemini_tts_flash",
            name="Gemini 2.5 Flash TTS",
            type="api",
            provider="google_gemini",
            adapter_class="GeminiTTSAdapter",
            api_model="gemini-2.5-flash-preview-tts",
            auth_key_env="GEMINI_API_KEY",
            voice="Kore",
            sample_rate=24000,
        )
        self.adapter = GeminiTTSAdapter(self.cfg)

    def test_missing_or_placeholder_key_returns_error_result(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "your_gemini_api_key_here"}, clear=False):
            ok, msg = self.adapter.check_availability()
            self.assertFalse(ok)
            self.assertIn("GEMINI_API_KEY", msg)
            res = self.adapter.synthesize("হ্যালো বাংলা")
            self.assertFalse(res.success)
            self.assertIn("GEMINI_API_KEY", res.error_message)

    @patch("src.adapters.base_api.requests.post")
    def test_gemini_synthesis_with_acting_direction(self, mock_post):
        pcm = b"\x00\x00" * 1200
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;codec=pcm;rate=24000",
                                    "data": base64.b64encode(pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        mock_post.return_value = _mock_response(200, json_data=payload)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "real-gemini-key"}, clear=False):
            res = self.adapter.synthesize("বাইরে বৃষ্টি পড়ছে।", description="Whispering with suspense", voice="Aoede")

        self.assertTrue(res.success, res.error_message)
        self.assertEqual(res.format, "wav")
        self.assertEqual(res.sample_rate, 24000)
        self.assertTrue(res.audio_bytes.startswith(b"RIFF"))

        _, kwargs = mock_post.call_args
        sent_text = kwargs["json"]["contents"][0]["parts"][0]["text"]
        self.assertIn("Whispering with suspense", sent_text)
        self.assertIn("বাইরে বৃষ্টি পড়ছে।", sent_text)
        self.assertEqual(kwargs["json"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"], "Aoede")


class TestElevenLabsAdapter(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(
            id="elevenlabs_v3",
            name="ElevenLabs v3",
            type="api",
            provider="elevenlabs",
            adapter_class="ElevenLabsAdapter",
            api_model="eleven_v3",
            auth_key_env="ELEVENLABS_API_KEY",
            voice="JBFqnCBsd6RMkjVDRZzb",
            sample_rate=24000,
        )
        self.adapter = ElevenLabsAdapter(self.cfg)

    @patch("src.adapters.base_api.requests.post")
    def test_continuity_fields_and_pcm_to_wav(self, mock_post):
        pcm = b"\x01\x00" * 2400
        mock_post.return_value = _mock_response(200, content=pcm, headers={"request-id": "req_999"})

        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "el-real-key"}, clear=False):
            res = self.adapter.synthesize(
                "মাঝের অংশ।",
                model_id="eleven_multilingual_v2",
                previous_text="আগের অংশ।",
                next_text="পরের অংশ।",
                output_format="pcm_24000",
            )

        self.assertTrue(res.success, res.error_message)
        self.assertEqual(res.format, "wav")
        self.assertEqual(res.metadata.get("request_id"), "req_999")
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["json"]["previous_text"], "আগের অংশ।")
        self.assertEqual(kwargs["json"]["next_text"], "পরের অংশ।")
        self.assertEqual(kwargs["json"]["model_id"], "eleven_multilingual_v2")

    @patch("src.adapters.base_api.requests.post")
    def test_eleven_v3_omits_unsupported_continuity_fields(self, mock_post):
        mock_post.return_value = _mock_response(200, content=b"ID3mp3data")

        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "el-real-key"}, clear=False):
            res = self.adapter.synthesize(
                "মাঝের অংশ।",
                previous_text="আগের অংশ।",
                next_text="পরের অংশ।",
            )

        self.assertTrue(res.success, res.error_message)
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["json"]["model_id"], "eleven_v3")
        self.assertEqual(kwargs["json"]["language_code"], "bn")
        self.assertEqual(kwargs["json"]["voice_settings"]["stability"], 1.0)
        self.assertNotIn("previous_text", kwargs["json"])
        self.assertNotIn("next_text", kwargs["json"])

        # Emotional dialogue uses natural stability (0.5) when not explicitly overridden
        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "el-real-key"}, clear=False):
            self.adapter.synthesize("মাঝের অংশ।", emotion="joy")
        _, emo_kwargs = mock_post.call_args
        self.assertEqual(emo_kwargs["json"]["voice_settings"]["stability"], 0.5)


class TestContinuityAndMp3Caching(unittest.TestCase):
    def test_engine_caches_mp3_outputs_by_cache_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ModelConfig(
                id="elevenlabs_v3",
                name="ElevenLabs v3",
                type="api",
                provider="elevenlabs",
                adapter_class="ElevenLabsAdapter",
                api_model="eleven_v3",
                auth_key_env="ELEVENLABS_API_KEY",
            )
            adapter = ElevenLabsAdapter(cfg)
            calls = []
            wav_payload = _sample_wav_bytes()

            def fake_synth(text, **params):
                calls.append(text)
                return wav_payload, "mp3", 44100, {"voice": "JBFqnCBsd6RMkjVDRZzb"}

            adapter._synthesize_impl = fake_synth

            class Reg:
                def get_adapter(self, mid):
                    return adapter

                def get_config(self, mid):
                    return cfg

            class DB:
                def save_run(self, rec):
                    pass

            engine = TTSEngine(registry=Reg(), db=DB(), cache_dir=os.path.join(tmp, "cache"))
            with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "real-key"}, clear=False):
                r1 = engine.synthesize_single("elevenlabs_v3", "হ্যালো", cache_key="mp3key0")
            self.assertTrue(r1.success)
            self.assertTrue(r1.audio_file_path.endswith("mp3key0.mp3"))
            self.assertFalse(r1.metadata["cache_hit"])

            r2 = engine.synthesize_single("elevenlabs_v3", "হ্যালো", cache_key="mp3key0")
            self.assertTrue(r2.success)
            self.assertTrue(r2.metadata["cache_hit"])
            self.assertEqual(r2.format, "mp3")
            self.assertEqual(len(calls), 1)

    def test_casting_runner_injects_continuity_for_elevenlabs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            casting_path = os.path.join(tmp, "casting.json")
            with open(casting_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {"text": "প্রথম বাক্য।", "description": "d1", "seed": 1, "cache_key": "c0"},
                        {"text": "দ্বিতীয় বাক্য।", "description": "d2", "seed": 2, "cache_key": "c1"},
                        {"text": "তৃতীয় বাক্য।", "description": "d3", "seed": 3, "cache_key": "c2"},
                    ],
                    f,
                    ensure_ascii=False,
                )

            cfg = ModelConfig(
                id="elevenlabs_v3",
                name="ElevenLabs v3",
                type="api",
                provider="elevenlabs",
                adapter_class="ElevenLabsAdapter",
                api_model="eleven_v3",
                auth_key_env="ELEVENLABS_API_KEY",
            )
            adapter = ElevenLabsAdapter(cfg)
            calls = []

            def fake_synth(text, **params):
                calls.append((text, params))
                return AudioUtils.numpy_to_wav_bytes(np.zeros(1000, dtype=np.float32), 24000), "wav", 24000, {}

            adapter._synthesize_impl = fake_synth

            class Reg:
                def get_adapter(self, mid):
                    return adapter

                def get_config(self, mid):
                    return cfg

            class DB:
                def save_run(self, rec):
                    pass

            engine = TTSEngine(registry=Reg(), db=DB(), cache_dir=os.path.join(tmp, "cache"))
            with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "real-key"}, clear=False):
                out = run_casting(engine, "elevenlabs_v3", casting_path)

            self.assertEqual(len(out), 3)
            self.assertNotIn("previous_text", calls[0][1])
            self.assertEqual(calls[0][1]["next_text"], "দ্বিতীয় বাক্য।")
            self.assertEqual(calls[1][1]["previous_text"], "প্রথম বাক্য।")
            self.assertEqual(calls[1][1]["next_text"], "তৃতীয় বাক্য।")
            self.assertEqual(calls[2][1]["previous_text"], "দ্বিতীয় বাক্য।")
            self.assertNotIn("next_text", calls[2][1])

    def test_synthesize_batch_parallel_with_model_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen = {}

            class FakeAdapter:
                def __init__(self, mid):
                    self.mid = mid

                def synthesize(self, text, **params):
                    seen[self.mid] = params
                    return AudioResult(
                        model_id=self.mid,
                        model_name=self.mid,
                        model_type="api",
                        provider="test",
                        audio_bytes=_sample_wav_bytes(),
                        sample_rate=24000,
                        format="wav",
                        duration_seconds=0.1,
                        latency_seconds=0.01,
                        success=True,
                    )

            adapters = {"gemini_tts_flash": FakeAdapter("gemini_tts_flash"), "elevenlabs_v3": FakeAdapter("elevenlabs_v3")}

            class Reg:
                def get_adapter(self, mid):
                    return adapters.get(mid)

                def get_config(self, mid):
                    return None

            class DB:
                def save_run(self, rec):
                    pass

            engine = TTSEngine(registry=Reg(), db=DB(), cache_dir=os.path.join(tmp, "cache"))
            res = engine.synthesize_batch(
                ["gemini_tts_flash", "elevenlabs_v3"],
                "নমস্কার।",
                parallel=True,
                model_params={
                    "gemini_tts_flash": {"voice": "Aoede"},
                    "elevenlabs_v3": {"voice": "EXAVITQu4vr4xnSDxMaL"},
                },
            )
            self.assertTrue(res["gemini_tts_flash"].success)
            self.assertTrue(res["elevenlabs_v3"].success)
            self.assertEqual(seen["gemini_tts_flash"]["voice"], "Aoede")
            self.assertEqual(seen["elevenlabs_v3"]["voice"], "EXAVITQu4vr4xnSDxMaL")

    def test_layer4_voice_ids_map_to_distinct_provider_voices(self):
        gemini_cfg = ModelConfig(
            id="gemini_tts_flash",
            name="Gemini 2.5 Flash TTS",
            type="api",
            provider="google_gemini",
            adapter_class="GeminiTTSAdapter",
            api_model="gemini-2.5-flash-preview-tts",
            auth_key_env="GEMINI_API_KEY",
            voice="Kore",
        )
        g_adapter = GeminiTTSAdapter(gemini_cfg)
        self.assertEqual(g_adapter._resolve_gemini_voice({"voice": "aditi"}), "Kore")
        self.assertEqual(g_adapter._resolve_gemini_voice({"voice": "arjun"}), "Puck")

        el_cfg = ModelConfig(
            id="elevenlabs_v3",
            name="ElevenLabs v3",
            type="api",
            provider="elevenlabs",
            adapter_class="ElevenLabsAdapter",
            api_model="eleven_v3",
            auth_key_env="ELEVENLABS_API_KEY",
            voice="JBFqnCBsd6RMkjVDRZzb",
        )
        e_adapter = ElevenLabsAdapter(el_cfg)
        self.assertEqual(e_adapter._resolve_elevenlabs_voice({"voice": "aditi"}), "EXAVITQu4vr4xnSDxMaL")
        self.assertEqual(e_adapter._resolve_elevenlabs_voice({"voice": "riya"}), "cgSgspJ2msm6clMCkdW9")
        self.assertEqual(e_adapter._resolve_elevenlabs_voice({"voice": "rashmi"}), "Xb7hH8MSUJpSbSDYk0k2")
        self.assertEqual(e_adapter._resolve_elevenlabs_voice({"voice": "arjun"}), "JBFqnCBsd6RMkjVDRZzb")
        self.assertEqual(e_adapter._resolve_elevenlabs_voice({"voice": "tapan"}), "TX3LPaxmHKxFdv7VOQHJ")
        self.assertEqual(e_adapter._resolve_elevenlabs_voice({"voice": "arnav"}), "FhOnCtjmaAIRIS1Dg2bk")

    def test_run_casting_concurrent_workers_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            casting_path = os.path.join(tmp, "casting.json")
            segs = [
                {"text": f"বাক্য {i}।", "description": "d", "seed": i, "cache_key": f"ck{i}", "voice_id": "aditi"}
                for i in range(6)
            ]
            with open(casting_path, "w", encoding="utf-8") as f:
                json.dump(segs, f, ensure_ascii=False)

            cfg = ModelConfig(
                id="gemini_tts_flash",
                name="Gemini 2.5 Flash TTS",
                type="api",
                provider="google_gemini",
                adapter_class="GeminiTTSAdapter",
                auth_key_env="GEMINI_API_KEY",
            )
            adapter = GeminiTTSAdapter(cfg)
            wav_payload = _sample_wav_bytes()

            def fake_synth(text, **params):
                return wav_payload, "wav", 24000, {"voice": params.get("voice", "")}

            adapter._synthesize_impl = fake_synth

            class Reg:
                def get_adapter(self, mid):
                    return adapter

                def get_config(self, mid):
                    return cfg

            class DB:
                def save_run(self, rec):
                    pass

            engine = TTSEngine(registry=Reg(), db=DB(), cache_dir=os.path.join(tmp, "cache"))
            with patch.dict(os.environ, {"GEMINI_API_KEY": "real-key"}, clear=False):
                out = run_casting(engine, "gemini_tts_flash", casting_path, max_workers=4)

            self.assertEqual([r["cache_key"] for r in out], [f"ck{i}" for i in range(6)])
            self.assertTrue(all(r["success"] for r in out))


if __name__ == "__main__":
    unittest.main()
