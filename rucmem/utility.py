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
        "answerable": {"type": "string", "enum": ["yes", "partial", "no"]},
        "answer": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["answerable", "answer", "confidence"],
}

PROBE_PROMPT = """You judge whether an excerpt from a user's past conversation contains the information needed to answer a question about the user. Judge STRICTLY from this excerpt alone — do not use outside knowledge or guesses.

Today's date: {question_date}

Excerpt:
{excerpt}

Question: {question}

Rules:
- "yes": the excerpt alone pins down the answer. Put the answer (short, from the excerpt) in "answer".
- "partial": the excerpt gives a real part of the answer or a necessary piece (e.g. one item of a count, one date of a duration). Put that piece in "answer".
- "no": the excerpt is about the topic but does NOT help determine the answer. Leave "answer" empty.
- "confidence": 0.0-1.0, how sure you are the "answer" is what this excerpt supports."""


def _probe_one(question: str, question_date: str, excerpt: str) -> tuple[dict, int]:
    root = CFG.local_llm_base_url.rsplit("/v1", 1)[0]
    payload = {
        "model": CFG.local_llm_model,
        "messages": [{"role": "user", "content": PROBE_PROMPT.format(
            question=question, question_date=question_date, excerpt=excerpt[:3000])}],
        "stream": False, "think": False, "format": PROBE_SCHEMA,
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
        conf = out.get("confidence")
        probes.append({
            "answerable": out.get("answerable", "no"),
            "answer": str(out.get("answer", ""))[:200],
            "confidence": max(0.0, min(1.0, float(conf) if isinstance(conf, (int, float)) else 0.0)),
        })
    return probes, total


BASE_W = {"yes": 1.0, "partial": 0.45, "no": 0.0}


def utility_scores(question_type: str, blocks: list, probes: list[dict]) -> list[float]:
    """u = answerability x confidence + cross-session consensus bonus.

    Consensus: evidence whose extracted answers agree across DIFFERENT sessions
    corroborate each other — agreement is an unsupervised proxy for accuracy.
    Skipped for multi-session questions, whose per-block answers are complementary
    pieces (enumeration items), not competing claims.
    """
    support: dict[str, set[str]] = {}
    keys = []
    for b, p in zip(blocks, probes):
        k = normalize_answer(p["answer"]) if p["answerable"] != "no" else ""
        keys.append(k)
        if k:
            support.setdefault(k, set()).add(b.session_id)

    scores = []
    for b, p, k in zip(blocks, probes, keys):
        u = BASE_W.get(p["answerable"], 0.0) * (0.6 + 0.4 * p["confidence"])
        if k and question_type != "multi-session":
            u += 0.15 * min(len(support[k]) - 1, 3)
        scores.append(round(u, 4))
    return scores
