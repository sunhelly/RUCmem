"""Evidence assembly (design doc §6.3-6.4): rerank -> expand to raw turns ->
merge spans -> type-aware selection under a hard token budget."""
from __future__ import annotations

from dataclasses import dataclass

from .config import CFG
from .dataset import parse_date
from .embedder import rerank_scores
from .retrieve import Candidate
from .tokens import count, truncate


@dataclass
class Block:
    session_id: str
    session_date: str
    turn_start: int
    turn_end: int
    score: float
    text: str = ""
    tokens: int = 0


def _expand_and_merge(cands: list[Candidate], n_turns: dict[str, int]) -> list[Block]:
    """±expand_turns around each candidate, then merge overlapping spans per session."""
    spans: dict[str, list[tuple[int, int, float]]] = {}
    for c in cands:
        pad = CFG.expand_turns if c.turn_start == c.turn_end else 1
        last = n_turns.get(c.session_id, c.turn_end + 1) - 1
        s = max(0, c.turn_start - pad)
        e = min(last, c.turn_end + pad)
        spans.setdefault(c.session_id, []).append((s, e, c.rerank))

    blocks: list[Block] = []
    for sid, items in spans.items():
        items.sort()
        cur_s, cur_e, cur_score = items[0]
        for s, e, sc in items[1:]:
            if s <= cur_e + 1:
                cur_e = max(cur_e, e)
                cur_score = max(cur_score, sc)
            else:
                blocks.append(Block(sid, "", cur_s, cur_e, cur_score))
                cur_s, cur_e, cur_score = s, e, sc
        blocks.append(Block(sid, "", cur_s, cur_e, cur_score))
    return blocks


def _render(conn, block: Block) -> None:
    rows = conn.execute(
        "SELECT turn_idx, role, content FROM rawstore.messages"
        " WHERE session_id = %s AND turn_idx BETWEEN %s AND %s ORDER BY turn_idx",
        (block.session_id, block.turn_start, block.turn_end),
    ).fetchall()
    lines = [f"[Session on {block.session_date}]"]
    for _, role, content in rows:
        lines.append(f"{role.upper()}: {truncate(content.strip(), CFG.turn_token_cap)}")
    block.text = truncate("\n".join(lines), CFG.block_token_cap)
    block.tokens = count(block.text)


def build_evidence(
    conn,
    question_type: str,
    query_text: str,
    cands: list[Candidate],
    dates: dict[str, str],
    n_turns: dict[str, int],
    budget: int,
    question_id: str | None = None,
) -> list[Block]:
    # 0. enumeration mode (feat/event-agg): counting questions get an exhaustive
    # chronological instance ledger with first claim on the budget.
    ledger: list[Block] = []
    if question_id is not None:
        from .enumeration import instance_ledger, is_enumeration, marker_terms

        if is_enumeration(question_type, query_text):
            terms = marker_terms(conn, question_id, query_text)
            ledger, _, _ = instance_ledger(
                conn, question_id, terms, dates, int(budget * CFG.enum_ledger_frac), query_text
            )
            if ledger:
                ledger[0].text = "=== Mentions across sessions (chronological) ===\n" + ledger[0].text
                ledger[0].tokens = count(ledger[0].text)
                budget = budget - sum(b.tokens for b in ledger)

    # 1. cross-encoder rerank of fused candidates (local, free)
    pool = cands[: max(CFG.rerank_keep * 3, 90)]
    texts = [f"[{dates.get(c.session_id, '')}] {truncate(c.content, 460)}" for c in pool]
    for c, s in zip(pool, rerank_scores(query_text, texts)):
        c.rerank = s
    pool.sort(key=lambda c: -c.rerank)
    # memory-route governance: candidates recalled ONLY by the memory route get
    # at most memory_seat_cap of the rerank_keep seats (budget-squeeze fix, see
    # docs/实验记录_memlayer分支_60题_20260727.md)
    top, mem_seats = [], 0
    for c in pool:
        if len(top) >= CFG.rerank_keep:
            break
        if set(c.ranks) == {"memory"}:
            if mem_seats >= CFG.memory_seat_cap:
                continue
            mem_seats += 1
        top.append(c)

    # 2. expand to raw turns and merge per-session spans
    blocks = _expand_and_merge(top, n_turns)
    for b in blocks:
        b.session_date = dates.get(b.session_id, "unknown date")
    blocks.sort(key=lambda b: -b.score)

    # 3. type-aware selection under hard budget
    selected: list[Block] = []
    used = 0
    if ledger:  # avoid double-spending budget on sessions the ledger covers
        covered = {b.session_id for b in ledger}
        blocks = [b for b in blocks if b.session_id not in covered]
    if question_type == "multi-session":
        # diversity first: best block per distinct session
        seen: set[str] = set()
        ordered = [b for b in blocks if not (b.session_id in seen or seen.add(b.session_id))]
        rest = [b for b in blocks if b not in ordered]
        blocks = ordered + rest

    for b in blocks:
        _render(conn, b)
        if used + b.tokens > budget:
            continue
        selected.append(b)
        used += b.tokens
        if used >= budget * 0.98:
            break

    # 4. presentation order: chronological for time-sensitive types
    if question_type in ("temporal-reasoning", "knowledge-update"):
        selected.sort(key=lambda b: (parse_date(b.session_date) is None, parse_date(b.session_date) or 0))
    if ledger and selected:
        selected[0].text = "=== Additional context ===\n" + selected[0].text
        selected[0].tokens = count(selected[0].text)
    return ledger + selected
