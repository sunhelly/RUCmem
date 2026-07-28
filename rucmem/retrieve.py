"""Query phase, retrieval (design doc §6.2): multi-route recall + RRF fusion.

All routes are local (pgvector cosine + PG full-text); zero API tokens.
Scope is always the question's own haystack (join on rawstore.haystacks).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import CFG
from .db import connect
from .embedder import embed_query


@dataclass
class Candidate:
    session_id: str
    turn_start: int
    turn_end: int
    content: str
    ranks: dict[str, int] = field(default_factory=dict)
    rrf: float = 0.0
    rerank: float = 0.0

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.session_id, self.turn_start, self.turn_end)


def _fuse(routes: dict[str, list[Candidate]]) -> list[Candidate]:
    merged: dict[tuple, Candidate] = {}
    for route, cands in routes.items():
        for rank, c in enumerate(cands, start=1):
            hit = merged.setdefault(c.key, c)
            hit.ranks[route] = rank
            hit.rrf += 1.0 / (CFG.rrf_k + rank)
    return sorted(merged.values(), key=lambda c: -c.rrf)


def retrieve(conn, question_id: str, query_text: str) -> list[Candidate]:
    qvec = str(list(map(float, embed_query(query_text))))
    routes: dict[str, list[Candidate]] = {}

    rows = conn.execute(
        """
        SELECT c.session_id, c.turn_start, c.turn_end, c.content
        FROM rawstore.chunks c
        JOIN rawstore.haystacks h ON h.session_id = c.session_id AND h.question_id = %s
        WHERE c.embedding IS NOT NULL
        ORDER BY c.embedding <=> %s::vector LIMIT %s
        """,
        (question_id, qvec, CFG.vec_chunk_k),
    ).fetchall()
    routes["chunk_vec"] = [Candidate(*r) for r in rows]

    rows = conn.execute(
        """
        SELECT c.session_id, c.turn_start, c.turn_end, c.content
        FROM rawstore.chunks c
        JOIN rawstore.haystacks h ON h.session_id = c.session_id AND h.question_id = %s
        WHERE c.tsv @@ websearch_to_tsquery('english', %s)
        ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)) DESC LIMIT %s
        """,
        (question_id, query_text, query_text, CFG.fts_chunk_k),
    ).fetchall()
    routes["chunk_fts"] = [Candidate(*r) for r in rows]

    rows = conn.execute(
        """
        SELECT m.session_id, m.turn_idx, m.turn_idx, m.content
        FROM rawstore.messages m
        JOIN rawstore.haystacks h ON h.session_id = m.session_id AND h.question_id = %s
        WHERE m.embedding IS NOT NULL
        ORDER BY m.embedding <=> %s::vector LIMIT %s
        """,
        (question_id, qvec, CFG.vec_msg_k),
    ).fetchall()
    routes["msg_vec"] = [Candidate(*r) for r in rows]

    # Memory route is opt-in so experiments control it explicitly (the shared DB
    # may carry memories from feat/memlayer runs).
    import os

    if os.getenv("RUCMEM_USE_MEMORY_ROUTE") == "1" and _memories_populated(conn):
        from .memlayer import memory_route

        routes["memory"] = [Candidate(*r) for r in memory_route(conn, question_id, qvec)]

    # Entity route (feat/entity-link): Mem0-style entity matching channel,
    # zero-LLM — heuristic entity spans from the question, phrase-level FTS
    # over chunks, ranked by (#distinct entities matched, best ts_rank).
    from .entities import entity_route

    ents = entity_route(conn, question_id, query_text)
    if ents:
        routes["entity"] = [Candidate(*r) for r in ents]

    return _fuse(routes)


_MEM_POPULATED: bool | None = None


def _memories_populated(conn) -> bool:
    global _MEM_POPULATED
    if _MEM_POPULATED is None:
        _MEM_POPULATED = bool(
            conn.execute("SELECT 1 FROM memos.memories LIMIT 1").fetchone()
        )
    return _MEM_POPULATED


def session_dates(conn, question_id: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT session_id, session_date FROM rawstore.haystacks WHERE question_id = %s",
        (question_id,),
    ).fetchall()
    return dict(rows)
