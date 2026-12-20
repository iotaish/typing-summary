"""Deterministic synthetic SQLite typing database generator for tests and demos."""

import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

_LAYOUT_KEYS: list[tuple[str, str, str, str, int, int]] = [
    ("a", "left", "pinky", "home", 1, 0),
    ("s", "left", "ring", "home", 2, 0),
    ("d", "left", "middle", "home", 3, 0),
    ("f", "left", "index", "home", 4, 0),
    ("r", "left", "index", "top", 4, 0),
    ("t", "left", "index", "top", 5, 0),
    ("e", "left", "middle", "top", 3, 0),
    ("n", "right", "index", "bottom", 6, 0),
    ("j", "right", "index", "home", 7, 0),
    ("k", "right", "middle", "home", 8, 0),
    ("l", "right", "ring", "home", 9, 0),
    ("i", "right", "middle", "top", 8, 0),
    ("o", "right", "ring", "top", 9, 0),
    ("u", "right", "index", "top", 7, 0),
    ("A", "left", "pinky", "home", 1, 1),
    ("S", "left", "ring", "home", 2, 1),
]


def _init_sqlite_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS layouts (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS key_layout (
            key_id TEXT PRIMARY KEY,
            layout_id TEXT NOT NULL,
            key_char TEXT NOT NULL,
            hand TEXT NOT NULL,
            finger TEXT NOT NULL,
            row_name TEXT NOT NULL,
            col_index INTEGER,
            layer TEXT NOT NULL DEFAULT 'base',
            needs_shift INTEGER NOT NULL DEFAULT 0,
            label TEXT,
            source TEXT NOT NULL DEFAULT 'manual',
            physical_code TEXT
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT NOT NULL,
            problem_set_id TEXT NOT NULL,
            problem_title TEXT NOT NULL,
            layout_id TEXT NOT NULL,
            input_mode TEXT NOT NULL DEFAULT 'romaji',
            duration_ms INTEGER NOT NULL,
            sentence_count INTEGER NOT NULL,
            key_count INTEGER NOT NULL,
            correct_count INTEGER NOT NULL,
            mistake_count INTEGER NOT NULL,
            accuracy REAL NOT NULL,
            kps REAL NOT NULL,
            composition_count INTEGER NOT NULL DEFAULT 0,
            backspace_count INTEGER NOT NULL DEFAULT 0,
            thinking_ms INTEGER NOT NULL DEFAULT 0,
            summary_text TEXT
        );
        CREATE TABLE IF NOT EXISTS keystrokes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            sentence_index INTEGER NOT NULL,
            seq_no INTEGER NOT NULL,
            expected_key TEXT NOT NULL,
            actual_key TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            prev_key TEXT,
            iki_ms REAL NOT NULL,
            dwell_ms REAL,
            flight_ms REAL,
            key_category TEXT NOT NULL,
            quartile INTEGER NOT NULL,
            kana_context TEXT NOT NULL,
            layout_id TEXT NOT NULL,
            layout_key_id TEXT NOT NULL,
            prev_layout_key_id TEXT NOT NULL,
            physical_code TEXT,
            shift_key INTEGER NOT NULL DEFAULT 0
        );
        """
    )


def generate_synthetic_db(
    db_path: Path,
    num_sessions: int = 8,
    strokes_per_session: int = 120,
    seed: int = 42,
) -> Path:
    """Creates a reproducible SQLite DB with fatigue drift, SFB/Shift slips, rollover, and 1 legacy NULL session."""
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        _init_sqlite_schema(conn)
        layout_id = "custom-default"
        now_iso = "2026-12-01T00:00:00.000Z"
        conn.execute(
            "INSERT INTO layouts (id, name, description, updated_at) VALUES (?, ?, ?, ?)",
            (layout_id, "Synthetic Layout", "Deterministic synthetic test layout", now_iso),
        )
        key_meta: dict[str, tuple[str, str, str, int]] = {}
        for key_char, hand, finger, row_name, col, needs_shift in _LAYOUT_KEYS:
            key_meta[key_char] = (hand, finger, row_name, needs_shift)
            if needs_shift:
                continue
            conn.execute(
                """
                INSERT INTO key_layout (
                    key_id, layout_id, key_char, hand, finger, row_name, col_index,
                    layer, needs_shift, label, source, physical_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{layout_id}::{key_char.lower()}",
                    layout_id,
                    key_char.lower(),
                    hand,
                    finger,
                    row_name,
                    col,
                    "base",
                    0,
                    key_char,
                    "manual",
                    f"Key{key_char.upper()}",
                ),
            )

        chars = [entry[0] for entry in _LAYOUT_KEYS]
        base_time = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)

        for s_idx in range(num_sessions):
            started = base_time + timedelta(hours=s_idx * 4)
            is_legacy = s_idx == 0
            strokes: list[tuple[object, ...]] = []
            prev_key: str | None = None
            total_ms = 0.0
            mistakes = 0

            for k_idx in range(strokes_per_session):
                progress = k_idx / max(strokes_per_session - 1, 1)
                expected = rng.choice(chars)
                meta = key_meta[expected]
                prev_meta = key_meta.get(prev_key) if prev_key is not None else None
                is_sfb = (
                    prev_meta is not None
                    and prev_key != expected
                    and prev_meta[0] == meta[0]
                    and prev_meta[1] == meta[1]
                )
                needs_shift = meta[3] == 1

                # Fatigue slows typing and elevates slip rate in later quartiles
                slip_prob = (
                    0.025
                    + 0.08 * progress
                    + (0.09 if is_sfb else 0.0)
                    + (0.07 if needs_shift else 0.0)
                )
                is_correct = 0 if rng.random() < slip_prob else 1
                actual = expected if is_correct else ("a" if needs_shift else "x")
                if is_correct == 0:
                    mistakes += 1

                base_iki = (
                    145.0
                    + 75.0 * progress
                    + (55.0 if is_sfb else 0.0)
                    + (45.0 if needs_shift else 0.0)
                )
                iki_ms = 0.0 if k_idx == 0 else max(45.0, rng.gauss(base_iki, 28.0))
                if not is_correct:
                    iki_ms += rng.uniform(25.0, 90.0)
                total_ms += iki_ms

                if is_legacy:
                    dwell_ms: float | None = None
                    flight_ms: float | None = None
                else:
                    if k_idx > 0 and not is_sfb and rng.random() < 0.25:
                        # Realistic rollover overlap: key pressed before previous key released
                        dwell_ms = iki_ms + rng.uniform(8.0, 45.0)
                    else:
                        dwell_ms = max(35.0, rng.gauss(78.0 + 28.0 * progress, 14.0))
                    flight_ms = None if k_idx == 0 else round(iki_ms - dwell_ms, 2)

                quartile = min(4, int(progress * 4) + 1)
                sentence_index = k_idx // 30
                strokes.append(
                    (
                        sentence_index,
                        k_idx + 1,
                        expected,
                        actual,
                        is_correct,
                        prev_key,
                        round(iki_ms, 2),
                        None if dwell_ms is None else round(dwell_ms, 2),
                        flight_ms,
                        "alpha" if needs_shift else "kana",
                        quartile,
                        expected,
                        layout_id,
                        f"{layout_id}::{expected.lower()}",
                        f"{layout_id}::{prev_key.lower()}" if prev_key else "",
                        f"Key{expected.upper()}",
                        1 if needs_shift else 0,
                    )
                )
                prev_key = expected

            ended = started + timedelta(milliseconds=int(total_ms))
            correct = strokes_per_session - mistakes
            accuracy = correct / strokes_per_session
            kps = correct / max(total_ms / 1000.0, 0.1)
            cur = conn.execute(
                """
                INSERT INTO sessions (
                    started_at, ended_at, problem_set_id, problem_title, layout_id,
                    input_mode, duration_ms, sentence_count, key_count, correct_count,
                    mistake_count, accuracy, kps
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started.isoformat().replace("+00:00", "Z"),
                    ended.isoformat().replace("+00:00", "Z"),
                    "synthetic-drill",
                    f"Synthetic #{s_idx + 1}",
                    layout_id,
                    "romaji",
                    int(total_ms),
                    max(1, strokes_per_session // 30),
                    strokes_per_session,
                    correct,
                    mistakes,
                    accuracy,
                    kps,
                ),
            )
            session_id = int(cur.lastrowid or 0)
            conn.executemany(
                """
                INSERT INTO keystrokes (
                    session_id, sentence_index, seq_no, expected_key, actual_key, is_correct,
                    prev_key, iki_ms, dwell_ms, flight_ms, key_category, quartile, kana_context,
                    layout_id, layout_key_id, prev_layout_key_id, physical_code, shift_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(session_id, *row) for row in strokes],
            )

        conn.commit()
    finally:
        conn.close()
    return db_path
