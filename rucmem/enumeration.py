"""Enumeration mode: cross-session event aggregation for counting questions.

Diagnosis (docs/实验记录_entity-link分支_20260728.md): every remaining
multi-session retrieval failure is a counting/aggregation question — "how many
plants / doctors / kits ...". Counting needs 100% instance recall; top-k
similarity retrieval structurally cannot promise completeness, and ~90%
fractional recall means one missed instance = wrong count. Mem0 hits the same
wall at scale (temporal 16.3% / event ordering 20.2% at 10M, "needs
higher-order representations of how events relate").

Approach, kept zero-LLM so it applies corpus-wide with no build cost:
1. detect counting questions (multi-session type + how-many/how-much pattern);
2. pick INSTANCE MARKER terms = content words of the question with the lowest
   document frequency within this question's haystack (rarity = discriminative
   power, computed with two cheap SQL counts);
3. exhaustively scan ALL messages matching any marker (no top-k — completeness
   over precision), group per session;
4. render a compact chronological "instance ledger" (one snippet per mention,
   capped per session) that gets first claim on the evidence budget; the
   remaining budget carries the normal reranked blocks for context.
"""
from __future__ import annotations

import re

from .config import CFG
from .tokens import count, truncate

_ENUM_RE = re.compile(r"\bhow (many|much|often)\b", re.I)

_STOP = set(
    "how many much often i i've i'm did do does have has had am is are was were the a an my me "
    "in on at of to for with from since during last past few weeks week months month days day "
    "year years now currently total different times time up out and or so far all what which "
    "there this that these those been being get got need needs".split()
)


def is_enumeration(question_type: str, question: str) -> bool:
    return question_type == "multi-session" and bool(_ENUM_RE.search(question))


def marker_terms(conn, question_id: str, question: str, k: int = 3) -> list[str]:
    """Content words of the question ranked by document frequency in this
    question's haystack chunks (ascending) — rarest terms mark instances."""
    words = []
    seen = set()
    for w in re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", question.lower()):
        if w not in _STOP and w not in seen:
            seen.add(w)
            words.append(w)
    if not words:
        return []
    scored = []
    for w in words:
        df = conn.execute(
            """
            SELECT count(*) FROM rawstore.chunks c
            JOIN rawstore.haystacks h ON h.session_id = c.session_id AND h.question_id = %s
            WHERE c.tsv @@ plainto_tsquery('english', %s)
            """,
            (question_id, w),
        ).fetchone()[0]
        if df > 0:  # a term with zero hits cannot mark anything
            scored.append((df, w))
    scored.sort()
    return [w for _, w in scored[:k]]


def instance_ledger(conn, question_id: str, terms: list[str], dates: dict[str, str], budget: int, question: str = ""):
    """All turn-level mentions of any marker term, chronological, compact.

    Returns (blocks, n_sessions, n_mentions) where blocks reuse evidence.Block.
    """
    from .dataset import parse_date
    from .evidence import Block

    from .embedder import embed_query

    rows = []
    if terms:
        tsq = " OR ".join(terms)
        rows = conn.execute(
            """
            SELECT m.session_id, m.turn_idx, m.role, m.content
            FROM rawstore.messages m
            JOIN rawstore.haystacks h ON h.session_id = m.session_id AND h.question_id = %s
            WHERE m.tsv @@ websearch_to_tsquery('english', %s)
            ORDER BY m.session_id, m.turn_idx
            """,
            (question_id, tsq),
        ).fetchall()
    # semantic scan bridges the hyponymy gap (question says "doctors", the
    # instance says "dermatologist") — union with the surface-term scan
    qvec = str(list(map(float, embed_query(question))))
    sem = conn.execute(
        """
        SELECT m.session_id, m.turn_idx, m.role, m.content
        FROM rawstore.messages m
        JOIN rawstore.haystacks h ON h.session_id = m.session_id AND h.question_id = %s
        WHERE m.embedding IS NOT NULL
        ORDER BY m.embedding <=> %s::vector LIMIT 30
        """,
        (question_id, qvec),
    ).fetchall()
    seen_keys = {(r[0], r[1]) for r in rows}
    rows = list(rows) + [r for r in sem if (r[0], r[1]) not in seen_keys]
    rows.sort(key=lambda r: (r[0], r[1]))

    per_session: dict[str, list] = {}
    for sid, ti, role, content in rows:
        per_session.setdefault(sid, []).append((ti, role, content))

    # chronological session order; cap mentions per session
    ordered = sorted(
        per_session.items(),
        key=lambda kv: (parse_date(dates.get(kv[0], "")) is None,
                        parse_date(dates.get(kv[0], "")) or 0),
    )
    blocks: list[Block] = []
    used = 0
    n_mentions = 0
    for sid, mentions in ordered:
        mentions = mentions[: CFG.enum_mentions_per_session]
        lines = [f"[Session on {dates.get(sid, 'unknown date')}]"]
        for ti, role, content in mentions:
            lines.append(f"{role.upper()}: {truncate(content.strip(), CFG.enum_snippet_tokens)}")
        text = "\n".join(lines)
        tok = count(text)
        if used + tok > budget:
            continue
        b = Block(sid, dates.get(sid, "unknown date"),
                  mentions[0][0], mentions[-1][0], 99.0, text, tok)
        blocks.append(b)
        used += tok
        n_mentions += len(mentions)
    return blocks, len(blocks), n_mentions


ENUM_HINT = (
    "This is a counting question. The excerpts under 'Mentions across sessions' list, in "
    "chronological order, the places where relevant items may appear — some mentions are "
    "noise. Answer in three steps:\n"
    "Step 1 — build an inventory table with one row per CANDIDATE item/event you find, "
    "with columns: # | item | date(s) | evidence phrase (short quote) | counts? yes/no + why. "
    "Merge rows that refer to the same item mentioned in different sessions (one item counts "
    "once, unless the question asks how many times/occasions). Mark 'no' any row that fails "
    "a condition of the question (wrong owner, outside the asked time range, only planned "
    "but not done, etc.).\n"
    "If the question asks for a total amount (how much money/time), also add an 'amount' "
    "column with the value each yes-row contributes.\n"
    "Step 2 — if the question asks 'how many', count the yes rows; if it asks 'how much', "
    "sum the amount column of the yes rows, showing the addition.\n"
    "Step 3 — state the final answer as a number (with the yes-items briefly named)."
)
