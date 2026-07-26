"""Optional MemOS memory layer (design doc §4.3-4.4).

Extracts memory items from sessions with a LOCAL small model (any
OpenAI-compatible endpoint: Ollama / vLLM / MLX / MemReader-4B) and writes them
into MemOS-postgres-backend-compatible tables (memos.memories / memos.edges),
with provenance back to rawstore. Zero billable tokens: the endpoint is local.

This is the "fine-by-local-SLM" profile; the default 500-question run uses the
zero-LLM build and does not require this module.
"""
from __future__ import annotations

import json
import uuid

from openai import OpenAI

from .config import CFG
from .db import connect
from .embedder import embed_passages

NAMESPACE = uuid.UUID("d0a2b9a4-0000-4000-8000-000000000000")

EXTRACT_PROMPT = """You extract long-term memory items from a conversation between a user and an assistant.

Session date: {date}

Conversation:
{transcript}

Extract facts worth remembering about the user (preferences, life events, plans, attributes) and notable assistant contributions. Resolve relative dates against the session date. Write each memory in third person ("The user ...").

Respond with JSON only:
{{"memories": [{{"key": "short title", "value": "one-sentence memory with dates resolved", "type": "user|assistant|event"}}]}}"""


def _local_client() -> OpenAI:
    return OpenAI(base_url=CFG.local_llm_base_url, api_key="local", timeout=300)


def extract_session(client: OpenAI, session_id: str, date: str, turns: list[tuple[int, str, str]]) -> list[dict]:
    transcript = "\n".join(f"{role.upper()}: {content[:1200]}" for _, role, content in turns)
    resp = client.chat.completions.create(
        model=CFG.local_llm_model,
        messages=[{"role": "user", "content": EXTRACT_PROMPT.format(date=date, transcript=transcript[:24000])}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        items = json.loads(resp.choices[0].message.content or "{}").get("memories", [])
    except json.JSONDecodeError:
        return []
    out = []
    for it in items:
        if isinstance(it, dict) and it.get("value"):
            out.append({
                "key": str(it.get("key", ""))[:120],
                "value": str(it["value"])[:1000],
                "type": str(it.get("type", "user")),
                "session_id": session_id,
                "turn_span": [turns[0][0], turns[-1][0]],
                "date": date,
            })
    return out


def extract_all(limit_sessions: int | None = None) -> None:
    client = _local_client()
    with connect() as conn:
        done = {
            r[0] for r in conn.execute(
                "SELECT DISTINCT properties->>'session_id' FROM memos.memories"
            ).fetchall()
        }
        sids = [r for (r,) in conn.execute(
            "SELECT DISTINCT h.session_id FROM rawstore.haystacks h ORDER BY 1"
        ).fetchall() if r not in done]
        if limit_sessions:
            sids = sids[:limit_sessions]
        print(f"memlayer: {len(sids)} sessions to extract via {CFG.local_llm_model}")

        for n, sid in enumerate(sids, 1):
            date = conn.execute(
                "SELECT session_date FROM rawstore.haystacks WHERE session_id=%s LIMIT 1", (sid,)
            ).fetchone()[0]
            turns = conn.execute(
                "SELECT turn_idx, role, content FROM rawstore.messages"
                " WHERE session_id=%s ORDER BY turn_idx", (sid,)
            ).fetchall()
            items = extract_session(client, sid, date, turns)
            if items:
                vecs = embed_passages([it["value"] for it in items])
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO memos.memories (id, memory, properties, embedding) "
                        "VALUES (%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING",
                        [
                            (
                                uuid.uuid5(NAMESPACE, f"{sid}:{it['key']}:{it['value']}"),
                                it["value"],
                                json.dumps(it),
                                str(list(map(float, v))),
                            )
                            for it, v in zip(items, vecs)
                        ],
                    )
            conn.commit()
            if n % 20 == 0:
                print(f"memlayer: {n}/{len(sids)} sessions", flush=True)
    print("memlayer extraction done")


def memory_route(conn, question_id: str, qvec: str, k: int = 20):
    """Optional extra recall route over extracted memories (used when populated)."""
    return conn.execute(
        """
        SELECT m.properties->>'session_id',
               (m.properties->'turn_span'->>0)::int,
               (m.properties->'turn_span'->>1)::int,
               m.memory
        FROM memos.memories m
        JOIN rawstore.haystacks h
          ON h.session_id = m.properties->>'session_id' AND h.question_id = %s
        WHERE m.embedding IS NOT NULL
        ORDER BY m.embedding <=> %s::vector
        LIMIT %s
        """,
        (question_id, qvec, k),
    ).fetchall()
