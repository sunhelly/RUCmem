"""End-to-end reader run + judge + report. Resumable via jsonl append."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from .config import CFG
from .dataset import questions
from .db import connect
from .evidence import build_evidence
from .prompts import judge_prompt, reader_messages
from .retrieve import retrieve, session_dates
from .tokens import count


def _client() -> OpenAI:
    return OpenAI(base_url=CFG.api_base_url, api_key=CFG.api_key, timeout=120, max_retries=4)


def _load_done(path) -> dict[str, dict]:
    done = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[row["question_id"]] = row
    return done


def _append(path, row) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_reader(run_id: str, limit: int | None = None, qtypes: set[str] | None = None) -> None:
    CFG.results_dir.mkdir(parents=True, exist_ok=True)
    pred_path = CFG.results_dir / f"{run_id}.predictions.jsonl"
    done = _load_done(pred_path)
    qs = [q for q in questions() if q.question_id not in done]
    if qtypes:
        qs = [q for q in qs if q.question_type in qtypes]
    if limit:
        qs = qs[:limit]
    if not qs:
        print("nothing to do")
        return

    client = _client()
    print(f"reader: {len(qs)} questions to run (run_id={run_id}, budget={CFG.evidence_budget})")

    def call_api(payload):
        q, messages, meta = payload
        t0 = time.time()
        resp = client.chat.completions.create(
            model=CFG.reader_model, messages=messages, max_tokens=CFG.reader_max_out,
            temperature=0,
        )
        return q, resp, meta, time.time() - t0

    n_done = 0
    with connect() as conn, ThreadPoolExecutor(max_workers=CFG.workers) as pool:
        futures = []

        def drain(block: bool) -> None:
            nonlocal n_done
            pending = []
            for fut in futures:
                if block or fut.done():
                    try:
                        q, resp, meta, dt = fut.result()
                    except Exception as exc:  # keep the run alive; rerun picks it up
                        print(f"reader ERROR: {exc}", flush=True)
                        n_done += 1
                        continue
                    choice = resp.choices[0]
                    usage = resp.usage
                    _append(pred_path, {
                        "question_id": q.question_id,
                        "question_type": q.question_type,
                        "prediction": choice.message.content,
                        "prompt_tokens": usage.prompt_tokens if usage else None,
                        "completion_tokens": usage.completion_tokens if usage else None,
                        "evidence_sessions": meta["sessions"],
                        "evidence_tokens": meta["evidence_tokens"],
                        "n_blocks": meta["n_blocks"],
                        "reader_model": CFG.reader_model,
                        "budget": CFG.evidence_budget,
                        "api_seconds": round(dt, 3),
                        "probe": meta.get("probe"),
                    })
                    n_done += 1
                    if n_done % 10 == 0:
                        print(f"reader: {n_done}/{len(qs)} done", flush=True)
                else:
                    pending.append(fut)
            futures[:] = pending

        for q in qs:
            dates = session_dates(conn, q.question_id)
            n_turns = dict(conn.execute(
                "SELECT s.session_id, s.n_turns FROM rawstore.sessions s"
                " JOIN rawstore.haystacks h ON h.session_id = s.session_id"
                " WHERE h.question_id = %s",
                (q.question_id,),
            ).fetchall())
            cands = retrieve(conn, q.question_id, q.question)
            blocks, ev_info = build_evidence(
                conn, q.question_type, q.question, cands, dates, n_turns,
                CFG.evidence_budget, q.question_date,
            )
            messages = reader_messages(q.question_type, q.question, q.question_date, blocks)
            meta = {
                "sessions": sorted({b.session_id for b in blocks}),
                "evidence_tokens": sum(b.tokens for b in blocks),
                "n_blocks": len(blocks),
                "local_prompt_tokens": sum(count(m["content"]) for m in messages),
                "probe": ev_info.get("probe"),
            }
            futures.append(pool.submit(call_api, (q, messages, meta)))
            if len(futures) >= CFG.workers * 3:
                drain(block=False)
        drain(block=True)
    print(f"reader finished: {n_done} new predictions -> {pred_path}")


def run_judge(run_id: str) -> None:
    pred_path = CFG.results_dir / f"{run_id}.predictions.jsonl"
    judge_path = CFG.results_dir / f"{run_id}.judgments.jsonl"
    preds = _load_done(pred_path)
    done = _load_done(judge_path)
    qmap = {q.question_id: q for q in questions()}
    todo = [p for qid, p in preds.items() if qid not in done]
    if not todo:
        print("nothing to judge")
        return
    client = _client()
    print(f"judge: {len(todo)} predictions (model={CFG.judge_model})")

    def judge_one(p):
        q = qmap[p["question_id"]]
        prompt = judge_prompt(q.question_id, q.question_type, q.question, q.answer, str(p["prediction"]))
        resp = client.chat.completions.create(
            model=CFG.judge_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10, temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip().casefold()
        if "yes" not in text and "no" not in text:
            raise ValueError(f"invalid judge output {text!r} for {q.question_id}")
        u = resp.usage
        return {
            "question_id": q.question_id,
            "question_type": q.question_type,
            "correct": "yes" in text,
            "raw_judge_output": resp.choices[0].message.content,
            "judge_model": CFG.judge_model,
            "prompt_tokens": u.prompt_tokens if u else None,
            "completion_tokens": u.completion_tokens if u else None,
        }

    n = 0
    with ThreadPoolExecutor(max_workers=CFG.workers) as pool:
        for row in pool.map(judge_one, todo):
            _append(judge_path, row)
            n += 1
            if n % 25 == 0:
                print(f"judge: {n}/{len(todo)}", flush=True)
    print(f"judge finished: {n} -> {judge_path}")


def report(run_id: str) -> None:
    pred_path = CFG.results_dir / f"{run_id}.predictions.jsonl"
    judge_path = CFG.results_dir / f"{run_id}.judgments.jsonl"
    preds = _load_done(pred_path)
    judges = _load_done(judge_path)
    qmap = {q.question_id: q for q in questions()}

    by_type: dict[str, list[bool]] = {}
    for qid, j in judges.items():
        by_type.setdefault(j["question_type"], []).append(bool(j["correct"]))
    total = sum(len(v) for v in by_type.values())
    correct = sum(sum(v) for v in by_type.values())
    print(f"\n=== {run_id}: accuracy ({total} judged) ===")
    for t in sorted(by_type):
        v = by_type[t]
        print(f"  {t:28s} {sum(v):4d}/{len(v):4d}  {100 * sum(v) / len(v):6.2f}%")
    if total:
        print(f"  {'TOTAL':28s} {correct:4d}/{total:4d}  {100 * correct / total:6.2f}%")

    # token ledger (four quadrants; build API tokens are zero by construction)
    rp = [p.get("prompt_tokens") or 0 for p in preds.values()]
    rc = [p.get("completion_tokens") or 0 for p in preds.values()]
    jp = [j.get("prompt_tokens") or 0 for j in judges.values()]
    jc = [j.get("completion_tokens") or 0 for j in judges.values()]
    n = max(len(preds), 1)
    print(f"\n=== token ledger ===")
    print(f"  build   API tokens : 0 (zero-LLM build; local embeddings only)")
    print(f"  reader  prompt     : total {sum(rp):,}  avg {sum(rp) / n:,.1f}  max {max(rp, default=0):,}")
    print(f"  reader  completion : total {sum(rc):,}  avg {sum(rc) / n:,.1f}")
    print(f"  query   total/question avg: {(sum(rp) + sum(rc)) / n:,.1f} (gate: <= 9,190)")
    print(f"  judge   tokens     : {sum(jp) + sum(jc):,} (evaluation cost, not query cost)")

    # session-level recall vs answer_session_ids (skip abstention per official protocol)
    strict = frac_num = frac_den = n_rec = 0
    for qid, p in preds.items():
        q = qmap.get(qid)
        if not q or q.is_abstention or not q.answer_session_ids:
            continue
        golds = set(q.answer_session_ids)
        got = golds & set(p.get("evidence_sessions", []))
        n_rec += 1
        strict += got == golds
        frac_num += len(got)
        frac_den += len(golds)
    if n_rec:
        print(f"\n=== evidence recall (n={n_rec}, abstention excluded) ===")
        print(f"  strict session recall    : {100 * strict / n_rec:.2f}%")
        print(f"  fractional session recall: {100 * frac_num / frac_den:.2f}%")
