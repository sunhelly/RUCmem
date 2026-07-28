"""Entity-matching recall route (feat/entity-link).

Mem0's token-efficient algorithm attributes its multi-hop/multi-session gains
(LoCoMo multi-hop 70.2->95.4, LongMemEval multi-session 70.7->88.0, self-reported)
to an entity lookup layer: entities extracted from memories link records about
the same person/place/concept, and query entities boost linked records at
retrieval. Evidence scattered across sessions shares ENTITIES with the question
even when it shares little semantics — an aggregation path vector search lacks.

RUCmem port, tightened to the zero-LLM build constraint: no build-side pass at
all. Entities are extracted from the QUESTION with a capitalization heuristic
(plus quoted phrases), and matched against raw chunks via phrase-level FTS,
ranked by (#distinct entities matched, best ts_rank). Empty-entity questions
make this route a no-op, so the intervention is strictly additive.
"""
from __future__ import annotations

import re

from .config import CFG

# Words that are capitalized for reasons other than being an entity.
_STOP = {
    "i", "i'm", "i've", "i'd", "i'll", "the", "a", "an", "my", "me", "you",
    "what", "when", "where", "which", "who", "how", "why", "did", "do", "does",
    "can", "could", "would", "should", "is", "are", "was", "were", "have", "has",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "user", "assistant",
}

_QUOTED = re.compile(r"[\"'‘’“”]([^\"'‘’“”]{2,60})[\"'‘’“”]")
_CAP = re.compile(r"\b[A-Z][a-zA-Z0-9'&.-]*\b")


def extract_entities(question: str, cap: int = 4) -> list[str]:
    """Quoted phrases + maximal runs of capitalized tokens, stopwords filtered."""
    ents: list[str] = []
    for m in _QUOTED.finditer(question):
        ents.append(m.group(1).strip())

    tokens = question.split()
    run: list[str] = []
    for i, tok in enumerate(tokens):
        word = tok.strip(".,!?;:()")
        if _CAP.fullmatch(word) and word.lower() not in _STOP:
            # skip sentence-initial capitalization unless the run continues
            if i == 0 and len(tokens) > 1 and not _CAP.fullmatch(tokens[1].strip(".,!?;:()")):
                continue
            run.append(word)
        else:
            if run:
                ents.append(" ".join(run))
                run = []
    if run:
        ents.append(" ".join(run))

    seen: set[str] = set()
    out = []
    for e in ents:
        k = e.lower()
        if k not in seen and len(e) >= 2:
            seen.add(k)
            out.append(e)
    # multiword entities first (rarer, more discriminative)
    out.sort(key=lambda e: -len(e.split()))
    return out[:cap]


def entity_route(conn, question_id: str, question: str):
    """Rows shaped like the other routes: (session_id, turn_start, turn_end, content)."""
    ents = extract_entities(question)
    if not ents:
        return []

    hits: dict[int, dict] = {}
    for ent in ents:
        fn = "phraseto_tsquery" if " " in ent else "plainto_tsquery"
        rows = conn.execute(
            f"""
            SELECT c.id, c.session_id, c.turn_start, c.turn_end, c.content,
                   ts_rank_cd(c.tsv, {fn}('english', %s)) AS r
            FROM rawstore.chunks c
            JOIN rawstore.haystacks h ON h.session_id = c.session_id AND h.question_id = %s
            WHERE c.tsv @@ {fn}('english', %s)
            ORDER BY r DESC LIMIT %s
            """,
            (ent, question_id, ent, CFG.entity_per_ent_k),
        ).fetchall()
        for cid, sid, ts, te, content, r in rows:
            h = hits.setdefault(cid, {"row": (sid, ts, te, content), "ents": 0, "rank": 0.0})
            h["ents"] += 1
            h["rank"] = max(h["rank"], float(r))

    ordered = sorted(hits.values(), key=lambda h: (-h["ents"], -h["rank"]))
    return [h["row"] for h in ordered[: CFG.entity_k]]
