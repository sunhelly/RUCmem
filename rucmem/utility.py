"""Utility-Guided Recall (UGR): score evidence by its utility for ANSWER
ACCURACY, not by its similarity to the question.

Motivation (see docs/设计_效用制导证据选择_UGR.md): v1 ablations showed strict
recall 88% but accuracy 75.8% — the binding constraint is which candidates get
loaded under the budget, and relevance-ranked loading admits "question-similar
but answer-useless" distractors. Mem0's token-efficient algorithm fuses three
RELEVANCE signals (semantic / keyword / entity); UGR adds a fourth, orthogonal
signal: a zero-API-cost answerability probe by a local SLM, aggregated with
cross-session answer consistency.

All calls go to the local Ollama endpoint with grammar-constrained JSON output
(thinking disabled), so query-side API tokens stay unchanged.
"""
from __future__ import annotations

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .config import CFG

PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "contains_answer": {"type": "boolean"},
        "quote": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["contains_answer", "quote", "answer"],
}

PROBE_PROMPT = """Excerpt from a user's past conversations:
{excerpt}

Question about the user (asked on {question_date}): {question}

First decide: does any sentence in the excerpt determine the answer to the question? Set "contains_answer" accordingly. If true, copy that exact sentence character-for-character into "quote" and put the answer it supports into "answer". If false, use empty strings."""


def _probe_one(question: str, question_date: str, excerpt: str) -> tuple[dict, int]:
    root = CFG.local_llm_base_url.rsplit("/v1", 1)[0]
    payload = {
        "model": CFG.local_llm_model,
        "messages": [{"role": "user", "content": PROBE_PROMPT.format(
            question=question, question_date=question_date, excerpt=excerpt[:2000])}],
        "stream": False, "think": True, "format": PROBE_SCHEMA,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        root + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    tokens = int(r.get("prompt_eval_count") or 0) + int(r.get("eval_count") or 0)
    try:
        out = json.loads(r["message"]["content"] or "{}")
    except json.JSONDecodeError:
        out = {}
    return out, tokens


_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b|\b(\d{1,2})\s*(am|pm)\b", re.I)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_answer(text: str) -> str:
    """Collapse surface variants so consistency voting can match answers."""
    t = (text or "").strip().lower()
    if not t:
        return ""
    m = _TIME_RE.search(t)
    if m:
        return "time:" + re.sub(r"\s+", "", m.group(0))
    nums = _NUM_RE.findall(t)
    if nums and len(t) < 60:
        return "num:" + nums[0]
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    toks = [w for w in t.split() if w not in {"the", "a", "an", "is", "was", "of", "in", "on", "at", "to", "user"}]
    return " ".join(sorted(set(toks[:8])))


def probe_blocks(question: str, question_date: str, blocks: list) -> tuple[list[dict], int]:
    """Run answerability probes on rendered blocks (4-way parallel, local)."""
    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda b: _probe_one(question, question_date, b.text), blocks
        ))
    probes = []
    for out, tok in results:
        total += tok
        probes.append({
            "contains": bool(out.get("contains_answer")),
            "quote": str(out.get("quote", ""))[:500],
            "answer": str(out.get("answer", ""))[:200],
        })
    return probes, total


def _canon(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def utility_scores(question_type: str, blocks: list, probes: list[dict]) -> list[float]:
    """Verified-quote utility: 1.0 only when the probe's quote is a REAL substring
    of the block (hallucinated quotes fail the check and score 0). Bounded
    intervention: verified blocks are promoted; everything else keeps its rerank
    order. No confidence, no consensus — the signal must be machine-checkable.
    """
    scores = []
    for b, p in zip(blocks, probes):
        quote = p.get("quote", "")
        ok = p.get("contains") and len(quote) >= 15 and _canon(quote) in _canon(b.text)
        scores.append(1.0 if ok else 0.0)
    return scores
