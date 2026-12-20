"""Read-only SQLite -> DuckDB -> Polars loader for Typing Summary sessions."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl

from .contract import FeatureContract


@dataclass
class KeystrokeRow:
    session_id: int
    sentence_index: int
    seq_no: int
    expected_key: str
    actual_key: str
    is_correct: int
    prev_key: str | None
    iki_ms: float
    dwell_ms: float | None
    flight_ms: float | None
    shift_key: int
    hand: str | None
    finger: str | None
    row_name: str | None
    prev_hand: str | None
    prev_finger: str | None
    prev_row_name: str | None
    needs_shift: int
    motion_type: str
    row_jump_abs: float


@dataclass
class SessionSequence:
    session_id: int
    started_at: str
    layout_id: str
    input_mode: str
    rows: list[KeystrokeRow]


def compute_motion_type(
    prev_key: str | None,
    expected_key: str,
    hand: str | None,
    finger: str | None,
    prev_hand: str | None,
    prev_finger: str | None,
) -> str:
    if not prev_key or hand is None or prev_hand is None:
        return "UNMAPPED"
    if prev_key == expected_key:
        return "REPEAT"
    if prev_hand != hand:
        return "ALT"
    if prev_finger == finger:
        return "SFB"
    return "ROLL"


def compute_row_jump_abs(
    row_name: str | None,
    prev_row_name: str | None,
    row_indices: dict[str, int],
    divisor: float,
) -> float:
    if row_name is None or prev_row_name is None:
        return 0.0
    if row_name not in row_indices or prev_row_name not in row_indices:
        return 0.0
    return abs(row_indices[row_name] - row_indices[prev_row_name]) / divisor


def is_shift_expected(expected_key: str, needs_shift_flag: int) -> bool:
    if needs_shift_flag == 1:
        return True
    return (
        len(expected_key) == 1
        and expected_key in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ!?%()_+*<>"#$&~|={}:@^'
    )


class SQLiteSessionLoader:
    """Loads layout-enriched typing sessions from SQLite via DuckDB READ_ONLY attach."""

    def load(
        self,
        db_path: Path,
        contract: FeatureContract,
        min_session_keystrokes: int | None = None,
    ) -> list[SessionSequence]:
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")

        escaped = str(db_path.resolve()).replace("'", "''")
        conn = duckdb.connect(":memory:")
        try:
            try:
                conn.execute("LOAD sqlite;")
            except duckdb.Error:
                conn.execute("INSTALL sqlite; LOAD sqlite;")

            conn.execute(f"ATTACH '{escaped}' AS typing (TYPE sqlite, READ_ONLY);")

            ks_cols = {
                row[1] for row in conn.execute("PRAGMA table_info('typing.keystrokes');").fetchall()
            }
            dwell_expr = "k.dwell_ms::DOUBLE" if "dwell_ms" in ks_cols else "NULL::DOUBLE"
            flight_expr = "k.flight_ms::DOUBLE" if "flight_ms" in ks_cols else "NULL::DOUBLE"
            shift_expr = (
                "COALESCE(k.shift_key, 0)::INTEGER" if "shift_key" in ks_cols else "0::INTEGER"
            )

            sess_cols = {
                row[1] for row in conn.execute("PRAGMA table_info('typing.sessions');").fetchall()
            }
            mode_expr = (
                "COALESCE(s.input_mode, 'romaji')" if "input_mode" in sess_cols else "'romaji'"
            )

            allowed_modes = ", ".join(
                "'" + mode.replace("'", "''") + "'" for mode in contract.scope.input_modes
            )

            query = f"""
                SELECT
                    s.id AS session_id,
                    s.started_at AS started_at,
                    s.layout_id AS layout_id,
                    {mode_expr} AS input_mode,
                    k.sentence_index AS sentence_index,
                    k.seq_no AS seq_no,
                    k.expected_key AS expected_key,
                    k.actual_key AS actual_key,
                    k.is_correct AS is_correct,
                    k.prev_key AS prev_key,
                    k.iki_ms::DOUBLE AS iki_ms,
                    {dwell_expr} AS dwell_ms,
                    {flight_expr} AS flight_ms,
                    {shift_expr} AS shift_key,
                    l.hand AS hand,
                    l.finger AS finger,
                    l.row_name AS row_name,
                    COALESCE(l.needs_shift, 0)::INTEGER AS needs_shift,
                    pl.hand AS prev_hand,
                    pl.finger AS prev_finger,
                    pl.row_name AS prev_row_name
                FROM typing.sessions AS s
                INNER JOIN typing.keystrokes AS k ON k.session_id = s.id
                LEFT JOIN typing.key_layout AS l ON k.layout_key_id = l.key_id
                LEFT JOIN typing.key_layout AS pl ON k.prev_layout_key_id = pl.key_id
                WHERE {mode_expr} IN ({allowed_modes})
                ORDER BY s.started_at ASC, s.id ASC, k.sentence_index ASC, k.seq_no ASC
            """
            frame = pl.from_arrow(conn.sql(query).to_arrow_table())
            if isinstance(frame, pl.Series):
                raise RuntimeError("Expected DataFrame from DuckDB query")
        finally:
            conn.close()

        min_len = (
            contract.scope.min_session_keystrokes
            if min_session_keystrokes is None
            else min_session_keystrokes
        )
        row_indices = contract.categorical_mappings.row_indices
        divisor = contract.categorical_mappings.row_jump_divisor

        grouped: dict[int, SessionSequence] = {}
        for rec in frame.iter_rows(named=True):
            sid = int(rec["session_id"])
            if sid not in grouped:
                grouped[sid] = SessionSequence(
                    session_id=sid,
                    started_at=str(rec["started_at"]),
                    layout_id=str(rec["layout_id"]),
                    input_mode=str(rec["input_mode"]),
                    rows=[],
                )
            prev_key = str(rec["prev_key"]) if rec["prev_key"] is not None else None
            expected_key = str(rec["expected_key"])
            hand = str(rec["hand"]) if rec["hand"] is not None else None
            finger = str(rec["finger"]) if rec["finger"] is not None else None
            row_name = str(rec["row_name"]) if rec["row_name"] is not None else None
            prev_hand = str(rec["prev_hand"]) if rec["prev_hand"] is not None else None
            prev_finger = str(rec["prev_finger"]) if rec["prev_finger"] is not None else None
            prev_row_name = str(rec["prev_row_name"]) if rec["prev_row_name"] is not None else None

            motion = compute_motion_type(
                prev_key, expected_key, hand, finger, prev_hand, prev_finger
            )
            row_jump = compute_row_jump_abs(row_name, prev_row_name, row_indices, divisor)
            grouped[sid].rows.append(
                KeystrokeRow(
                    session_id=sid,
                    sentence_index=int(rec["sentence_index"]),
                    seq_no=int(rec["seq_no"]),
                    expected_key=expected_key,
                    actual_key=str(rec["actual_key"]),
                    is_correct=int(rec["is_correct"]),
                    prev_key=prev_key,
                    iki_ms=float(rec["iki_ms"]),
                    dwell_ms=float(rec["dwell_ms"]) if rec["dwell_ms"] is not None else None,
                    flight_ms=float(rec["flight_ms"]) if rec["flight_ms"] is not None else None,
                    shift_key=int(rec["shift_key"]),
                    hand=hand,
                    finger=finger,
                    row_name=row_name,
                    prev_hand=prev_hand,
                    prev_finger=prev_finger,
                    prev_row_name=prev_row_name,
                    needs_shift=int(rec["needs_shift"]),
                    motion_type=motion,
                    row_jump_abs=row_jump,
                )
            )

        sessions = [s for s in grouped.values() if len(s.rows) >= min_len]
        sessions.sort(key=lambda s: (s.started_at, s.session_id))
        return sessions
