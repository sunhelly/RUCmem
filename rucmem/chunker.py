"""Turn-aligned sliding chunks (design doc §4.1). Zero LLM involvement."""
from __future__ import annotations

from .config import CFG
from .tokens import count, truncate


def format_turn(role: str, content: str, turn_cap: int | None = None) -> str:
    text = content.strip()
    if turn_cap:
        text = truncate(text, turn_cap)
    return f"{role.upper()}: {text}"


def chunk_session(turns: list[dict]) -> list[tuple[int, int, str]]:
    """Group consecutive turns into chunks of <= chunk_token_cap tokens.

    Returns (turn_start, turn_end, content) with inclusive indices. A single
    oversized turn is split into several chunks sharing the same span.
    """
    chunks: list[tuple[int, int, str]] = []
    buf: list[str] = []
    buf_tokens = 0
    buf_start = 0
    cap = CFG.chunk_token_cap

    def flush(end_idx: int) -> None:
        nonlocal buf, buf_tokens
        if buf:
            chunks.append((buf_start, end_idx, "\n".join(buf)))
            buf, buf_tokens = [], 0

    for i, turn in enumerate(turns):
        text = format_turn(turn["role"], turn["content"])
        n = count(text)
        if n > cap:
            flush(i - 1)
            # split the long turn itself
            words = text.split(" ")
            piece: list[str] = []
            piece_tokens = 0
            for w in words:
                wn = count(w) + 1
                if piece_tokens + wn > cap and piece:
                    chunks.append((i, i, " ".join(piece)))
                    piece, piece_tokens = [], 0
                piece.append(w)
                piece_tokens += wn
            if piece:
                chunks.append((i, i, " ".join(piece)))
            buf_start = i + 1
            continue
        if buf_tokens + n > cap and buf:
            flush(i - 1)
            buf_start = i
        if not buf:
            buf_start = i
        buf.append(text)
        buf_tokens += n
    flush(len(turns) - 1)
    return chunks
