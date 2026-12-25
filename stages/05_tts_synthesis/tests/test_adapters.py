"""
Unit tests for Bengali TTS registry, text processor, and database.
"""

import unittest
from src.core.registry import ModelRegistry
from src.core.engine import TTSEngine
from src.utils.text_processor import TextProcessor
from src.db.database import Database


class TestBengaliTTS(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.registry = ModelRegistry.get_instance("config/models.yaml")
        cls.db = Database(db_path="data/test_history.db")
        cls.engine = TTSEngine(registry=cls.registry, db=cls.db, cache_dir="data/test_audio_cache")

    def test_text_processor(self):
        """Test Bengali text normalization and statistics."""
        raw_text = "চিত্ত   যেথা ভয়শূন্য, উচ্চ  যেথা শির।  \n\n\n জ্ঞান যেথা মুক্ত।"
        normalized = TextProcessor.normalize(raw_text)
        self.assertIn("চিত্ত যেথা ভয়শূন্য", normalized)

        stats = TextProcessor.get_stats(normalized)
        self.assertTrue(stats["is_bengali"])
        self.assertGreater(stats["char_count"], 0)
        self.assertGreater(stats["word_count"], 0)
        self.assertEqual(stats["sentence_count"], 2)

    def test_registry_loading(self):
        """Test model registry loads Gemini 2.5 Flash TTS, ElevenLabs v3, and IndicParler-TTS."""
        models = self.registry.list_models(only_enabled=True)
        model_ids = {m.id for m in models}
        self.assertEqual(model_ids, {"gemini_tts_flash", "elevenlabs_v3", "indic_parler_bengali"})

        gemini_cfg = self.registry.get_config("gemini_tts_flash")
        self.assertIsNotNone(gemini_cfg)
        self.assertEqual(gemini_cfg.type, "api")
        self.assertEqual(gemini_cfg.adapter_class, "GeminiTTSAdapter")

        el_cfg = self.registry.get_config("elevenlabs_v3")
        self.assertIsNotNone(el_cfg)
        self.assertEqual(el_cfg.adapter_class, "ElevenLabsAdapter")
        self.assertIn("JBFqnCBsd6RMkjVDRZzb", el_cfg.voice_labels)

        parler_cfg = self.registry.get_config("indic_parler_bengali")
        self.assertIsNotNone(parler_cfg)
        self.assertEqual(parler_cfg.type, "local")
        self.assertEqual(parler_cfg.adapter_class, "IndicParlerAdapter")
        self.assertIsNotNone(self.registry.get_adapter("indic_parler_bengali"))

    def test_database_persistence_and_ratings(self):
        """Test logging runs and subjective evaluation ratings to SQLite."""
        test_run_id = "test_run_gemini_001"
        self.db.save_run({
            "id": test_run_id,
            "session_id": "test_sess",
            "timestamp": 1700000000.0,
            "text_prompt": "পরীক্ষামূলক বাক্য।",
            "text_char_count": 20,
            "model_id": "gemini_tts_flash",
            "model_name": "Gemini 2.5 Flash TTS (Google)",
            "model_type": "api",
            "provider": "google_gemini",
            "voice": "Kore",
            "latency_seconds": 1.45,
            "duration_seconds": 2.5,
            "real_time_factor": 0.58,
            "sample_rate": 24000,
            "audio_format": "wav",
            "estimated_cost": 0.0,
            "audio_file_path": "data/test_audio_cache/test.wav",
            "status": "success",
            "metadata": {}
        })

        self.db.save_rating(
            run_id=test_run_id,
            naturalness=5,
            pronunciation=4,
            intelligibility=5,
            notes="Excellent naturalness",
            tags="Bengali"
        )

        df = self.db.get_dataframe()
        self.assertFalse(df.empty)
        matched = df[df["id"] == test_run_id]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched.iloc[0]["overall_score"], 4.67)

        leaderboard = self.db.get_leaderboard()
        self.assertFalse(leaderboard.empty)


if __name__ == "__main__":
    unittest.main()
