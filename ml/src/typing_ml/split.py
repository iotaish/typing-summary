"""Leak-free temporal session-grouped train/val/test splitter."""

from dataclasses import dataclass

from .data import SessionSequence


@dataclass
class SessionSplit:
    train: list[SessionSequence]
    val: list[SessionSequence]
    test: list[SessionSequence]


class TemporalSessionSplitter:
    """Splits whole sessions ordered chronologically to prevent keystroke leakage."""

    def split(self, sessions: list[SessionSequence]) -> SessionSplit:
        ordered = sorted(sessions, key=lambda s: (s.started_at, s.session_id))
        count = len(ordered)
        if count < 3:
            raise ValueError(
                f"Need at least 3 qualifying romaji sessions for temporal train/val/test split (got {count})"
            )

        if count == 3:
            return SessionSplit(train=[ordered[0]], val=[ordered[1]], test=[ordered[2]])

        n_val = max(1, round(count * 0.2))
        n_test = max(1, round(count * 0.2))
        while count - n_val - n_test < 2 and (n_val > 1 or n_test > 1):
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1

        train_end = count - n_val - n_test
        val_end = count - n_test
        return SessionSplit(
            train=ordered[:train_end],
            val=ordered[train_end:val_end],
            test=ordered[val_end:],
        )
