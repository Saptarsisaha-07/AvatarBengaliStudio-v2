"""
SQLite persistence layer for Avatar Bengali TTS runs, audio files, and evaluation ratings.
"""

import sqlite3
import os
import json
import threading
import time
from typing import List, Dict, Any, Optional
import pandas as pd


class Database:
    """Manages SQLite database for TTS benchmarking runs and subjective evaluations."""

    def __init__(self, db_path: str = "data/history.db"):
        self.db_path = db_path
        self._write_lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Create tables and indexes if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Table: runs
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    timestamp REAL,
                    datetime_str TEXT,
                    text_prompt TEXT,
                    text_char_count INTEGER,
                    model_id TEXT,
                    model_name TEXT,
                    model_type TEXT,
                    provider TEXT,
                    voice TEXT,
                    latency_seconds REAL,
                    duration_seconds REAL,
                    real_time_factor REAL,
                    sample_rate INTEGER,
                    audio_format TEXT,
                    estimated_cost REAL,
                    audio_file_path TEXT,
                    status TEXT,
                    error_message TEXT,
                    metadata_json TEXT
                )
            """)

            # Table: ratings
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ratings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT UNIQUE,
                    naturalness INTEGER DEFAULT 0,
                    pronunciation INTEGER DEFAULT 0,
                    intelligibility INTEGER DEFAULT 0,
                    overall_score REAL DEFAULT 0.0,
                    notes TEXT,
                    tags TEXT,
                    timestamp REAL,
                    FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
                )
            """)

            # Indexes for fast querying
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_model_id ON runs(model_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_timestamp ON runs(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ratings_run_id ON ratings(run_id)")
            conn.commit()

    def save_run(self, run_data: Dict[str, Any]) -> str:
        """Insert or replace a synthesis run entry."""
        run_id = run_data["id"]
        ts = run_data.get("timestamp", time.time())
        dt_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
        metadata_json = json.dumps(run_data.get("metadata", {}), ensure_ascii=False)

        with self._write_lock, self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO runs (
                    id, session_id, timestamp, datetime_str, text_prompt, text_char_count,
                    model_id, model_name, model_type, provider, voice,
                    latency_seconds, duration_seconds, real_time_factor, sample_rate,
                    audio_format, estimated_cost, audio_file_path, status, error_message, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                run_data.get("session_id", ""),
                ts,
                dt_str,
                run_data.get("text_prompt", ""),
                run_data.get("text_char_count", 0),
                run_data.get("model_id", ""),
                run_data.get("model_name", ""),
                run_data.get("model_type", ""),
                run_data.get("provider", ""),
                run_data.get("voice", ""),
                run_data.get("latency_seconds", 0.0),
                run_data.get("duration_seconds", 0.0),
                run_data.get("real_time_factor", 0.0),
                run_data.get("sample_rate", 24000),
                run_data.get("audio_format", "wav"),
                run_data.get("estimated_cost", 0.0),
                run_data.get("audio_file_path", ""),
                run_data.get("status", "success"),
                run_data.get("error_message", None),
                metadata_json
            ))
            conn.commit()
        return run_id

    def save_rating(self, run_id: str, naturalness: int, pronunciation: int, intelligibility: int,
                    notes: str = "", tags: str = "") -> int:
        """Insert or update subjective evaluation rating for a run."""
        scores = [s for s in (naturalness, pronunciation, intelligibility) if s > 0]
        overall = round(sum(scores) / len(scores), 2) if scores else 0.0

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO ratings (
                    run_id, naturalness, pronunciation, intelligibility, overall_score, notes, tags, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    naturalness=excluded.naturalness,
                    pronunciation=excluded.pronunciation,
                    intelligibility=excluded.intelligibility,
                    overall_score=excluded.overall_score,
                    notes=excluded.notes,
                    tags=excluded.tags,
                    timestamp=excluded.timestamp
            """, (
                run_id,
                naturalness,
                pronunciation,
                intelligibility,
                overall,
                notes,
                tags,
                time.time()
            ))
            conn.commit()
            return cursor.lastrowid or 0

    def get_runs_with_ratings(self, limit: int = 200, model_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve recent runs joined with their evaluation ratings."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = """
                SELECT 
                    r.id, r.session_id, r.timestamp, r.datetime_str, r.text_prompt, r.text_char_count,
                    r.model_id, r.model_name, r.model_type, r.provider, r.voice,
                    r.latency_seconds, r.duration_seconds, r.real_time_factor, r.sample_rate,
                    r.audio_format, r.estimated_cost, r.audio_file_path, r.status, r.error_message,
                    rat.naturalness, rat.pronunciation, rat.intelligibility, rat.overall_score, rat.notes, rat.tags
                FROM runs r
                LEFT JOIN ratings rat ON r.id = rat.run_id
            """
            params = []
            if model_filter:
                query += " WHERE r.model_id = ?"
                params.append(model_filter)

            query += " ORDER BY r.timestamp DESC LIMIT ?"
            params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_dataframe(self) -> pd.DataFrame:
        """Export all runs and ratings as a clean pandas DataFrame."""
        runs = self.get_runs_with_ratings(limit=5000)
        if not runs:
            return pd.DataFrame()
        return pd.DataFrame(runs)

    def get_leaderboard(self) -> pd.DataFrame:
        """Aggregate model performance metrics and subjective ratings into a leaderboard."""
        with self._get_connection() as conn:
            query = """
                SELECT 
                    r.model_id,
                    r.model_name,
                    r.model_type,
                    COUNT(r.id) as total_runs,
                    ROUND(AVG(r.latency_seconds), 3) as avg_latency_sec,
                    ROUND(AVG(r.real_time_factor), 3) as avg_rtf,
                    ROUND(AVG(rat.overall_score), 2) as avg_user_score,
                    ROUND(AVG(rat.naturalness), 2) as avg_naturalness,
                    ROUND(AVG(rat.pronunciation), 2) as avg_pronunciation,
                    ROUND(AVG(rat.intelligibility), 2) as avg_intelligibility,
                    ROUND(SUM(r.estimated_cost), 4) as total_cost_usd
                FROM runs r
                LEFT JOIN ratings rat ON r.id = rat.run_id
                WHERE r.status = 'success'
                GROUP BY r.model_id, r.model_name, r.model_type
                ORDER BY avg_user_score DESC, avg_latency_sec ASC
            """
            df = pd.read_sql_query(query, conn)
            return df

    def clear_all(self):
        """Clear all historical runs and ratings."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM ratings")
            cursor.execute("DELETE FROM runs")
            conn.commit()
