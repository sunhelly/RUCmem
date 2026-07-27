"""MemOS memory layer (design doc §4.3-4.4) — the "fine-by-local-SLM" profile.

Extracts memory items from sessions with a LOCAL small model (any
OpenAI-compatible endpoint: Ollama / vLLM / MLX / MemReader-4B) and writes them
into MemOS-postgres-backend-compatible tables (memos.memories / memos.edges),
with turn-level provenance back to rawstore. Zero billable tokens: the endpoint
is local. When memos.memories is populated, retrieve.py automatically adds the
R1 memory route to the same RRF leaderboard.
"""
from __future__ import annotations

import json
import re
import time
import uuid

import urllib.request

from .config import CFG
from .db import connect
from .embedder import embed_passages

NAMESPACE = uuid.UUID("d0a2b9a4-0000-4000-8000-000000000000")

EXTRACT_PROMPT = """You extract long-term memory items from a conversation between a user and an assistant. Each turn is prefixed with its index like [3].

Session date: {date}

Conversation:
{transcript}

Extract facts worth remembering long-term: the user's preferences, life events, plans, possessions, relationships, numbers, schedules, and notable assistant recommendations. Resolve relative dates ("yesterday", "next week") against the session date into absolute dates. Write each memory in third person ("The user ..."). For each memory give the turn index range it came from.

Respond with JSON only, no other text:
{{"memories": [{{"key": "short title", "value": "one self-contained sentence with absolute dates", "type": "user|assistant|event", "turns": [start_index, end_index]}}]}}"""


MEM_SCHEMA = {
    "type": "object",
    "properties": {"memories": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "key": {"type": "string"}, "value": {"type": "string"},
            "type": {"type": "string"}, "turns": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["key", "value", "turns"],
    }}},
    "required": ["memories"],
}


def _native_chat(prompt: str) -> tuple[str, int]:
    """Ollama native /api/chat with grammar-constrained JSON output, thinking off."""
    root = CFG.local_llm_base_url.rsplit("/v1", 1)[0]
    payload = {
        "model": CFG.local_llm_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False, "think": False, "format": MEM_SCHEMA,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        root + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    tokens = int(r.get("prompt_eval_count") or 0) + int(r.get("eval_count") or 0)
    return r["message"]["content"] or "", tokens


def _lenient_json(text: str) -> dict:
    """Parse model output that may carry <think> blocks or code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}


def extract_session(session_id: str, date: str, turns: list[tuple[int, str, str]]):
    transcript = "\n".join(f"[{i}] {role.upper()}: {content[:1200]}" for i, role, content in turns)
    content, tokens = _native_chat(EXTRACT_PROMPT.format(date=date, transcript=transcript[:24000]))
    data = _lenient_json(content)
    last_idx = turns[-1][0] if turns else 0
    out = []
    for it in data.get("memories", []):
        if not (isinstance(it, dict) and it.get("value")):
            continue
        span = it.get("turns") or [turns[0][0], last_idx]
        try:
            s, e = int(span[0]), int(span[-1])
        except (TypeError, ValueError, IndexError):
            s, e = turns[0][0], last_idx
        s = max(0, min(s, last_idx))
        e = max(s, min(e, last_idx))
        out.append({
            "key": str(it.get("key", ""))[:120],
            "value": str(it["value"])[:1000],
            "type": str(it.get("type", "user")),
            "session_id": session_id,
            "turn_span": [s, e],
            "date": date,
        })
    return out, tokens


def _subset_qids(n_per_type: int | None) -> list[str] | None:
    """First n questions of each type in dataset order (the paired dev-gate subset)."""
    if not n_per_type:
        return None
    from .dataset import questions

    seen: dict[str, int] = {}
    qids = []
    for q in questions():
        if seen.get(q.question_type, 0) < n_per_type:
            seen[q.question_type] = seen.get(q.question_type, 0) + 1
            qids.append(q.question_id)
    return qids


def extract_all(limit_sessions: int | None = None, questions_per_type: int | None = None) -> None:
    qids = _subset_qids(questions_per_type)
    t0 = time.time()
    local_tokens = 0
    with connect() as conn:
        done = {
            r[0] for r in conn.execute(
                "SELECT DISTINCT properties->>'session_id' FROM memos.memories"
            ).fetchall()
        }
        if qids:
            rows = conn.execute(
                "SELECT DISTINCT session_id FROM rawstore.haystacks WHERE question_id = ANY(%s) ORDER BY 1",
                (qids,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT session_id FROM rawstore.haystacks ORDER BY 1"
            ).fetchall()
        sids = [r for (r,) in rows if r not in done]
        if limit_sessions:
            sids = sids[:limit_sessions]
        print(f"memlayer: {len(sids)} sessions to extract via {CFG.local_llm_model}"
              + (f" (subset: {questions_per_type}/type = {len(qids)} questions)" if qids else ""), flush=True)

        from concurrent.futures import ThreadPoolExecutor

        def fetch_and_extract(sid):
            with connect() as c2:
                date = c2.execute(
                    "SELECT session_date FROM rawstore.haystacks WHERE session_id=%s LIMIT 1", (sid,)
                ).fetchone()[0]
                turns = c2.execute(
                    "SELECT turn_idx, role, content FROM rawstore.messages"
                    " WHERE session_id=%s ORDER BY turn_idx", (sid,)
                ).fetchall()
            items, tok = extract_session(sid, date, turns)
            return items, tok

        n_items = 0
        pool = ThreadPoolExecutor(max_workers=4)
        futures = {pool.submit(fetch_and_extract, sid): sid for sid in sids}
        from concurrent.futures import as_completed

        for n, fut in enumerate(as_completed(futures), 1):
            sid = futures[fut]
            try:
                items, tok = fut.result()
            except Exception as exc:
                print(f"memlayer ERROR {sid}: {exc}", flush=True)
                continue
            local_tokens += tok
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
                n_items += len(items)
            conn.commit()
            if n % 20 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                eta = (len(sids) - n) / max(rate, 1e-9) / 60
                print(f"memlayer: {n}/{len(sids)} sessions | {n_items} items | "
                      f"{local_tokens/1000:.0f}K local tokens | {rate:.2f}/s | ETA {eta:.0f} min", flush=True)
    print(f"memlayer done: {len(sids)} sessions, {n_items} items, {local_tokens/1000:.0f}K local tokens "
          f"(API tokens: 0) in {(time.time()-t0)/60:.1f} min")


def memory_route(conn, question_id: str, qvec: str, k: int = 20):
    """R1 recall route over extracted memories (auto-enabled when populated)."""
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
