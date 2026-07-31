"""Convert LoCoMo (locomo10.json) into the LongMemEval-S file format so the
entire RUCmem pipeline (ingest/embed/run/judge/report) is reused unchanged.

- one "question" per QA item, its haystack = ALL sessions of its conversation
- category 5 (adversarial) excluded per the standard memory-system protocol
- category mapping to RUCmem routing types:
    1 multi-hop    -> multi-session        (enum ledger applies to how-many)
    2 temporal     -> temporal-reasoning   (date-reference card applies)
    3 open-domain  -> single-session-user
    4 single-hop   -> single-session-user
  original category kept in "locomo_category" for per-category reporting
- question_date = latest session datetime + 1 day (LoCoMo has no ask-date)
- speakers keep their real names in the role field (schema allows any text)

Usage: python scripts/convert_locomo.py <locomo10.json> <out.json>
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta

DATE_FMT = "%Y/%m/%d (%a) %H:%M"
CAT_MAP = {1: "multi-session", 2: "temporal-reasoning",
           3: "single-session-user", 4: "single-session-user"}


def parse_locomo_dt(raw: str) -> datetime:
    # e.g. "1:56 pm on 8 May, 2023"
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+(\w+),?\s*(\d{4})", raw, re.I)
    if not m:
        raise ValueError(f"unparsable LoCoMo datetime: {raw!r}")
    h, mi, ap, day, mon, year = m.groups()
    h = int(h) % 12 + (12 if ap.lower() == "pm" else 0)
    return datetime(int(year), datetime.strptime(mon[:3], "%b").month, int(day), h, int(mi))


def main(src: str, dst: str) -> None:
    data = json.load(open(src))
    out = []
    n_excluded = 0
    for conv in data:
        cid = conv["sample_id"]
        c = conv["conversation"]
        nums = sorted(
            int(k.split("_")[1]) for k in c
            if re.fullmatch(r"session_\d+", k) and isinstance(c[k], list) and c[k]
        )
        sess_ids, sess_dates, sess_turns = [], [], []
        latest = None
        for n in nums:
            dt = parse_locomo_dt(c[f"session_{n}_date_time"])
            latest = max(latest, dt) if latest else dt
            turns = []
            for t in c[f"session_{n}"]:
                content = t.get("text") or ""
                if t.get("blip_caption"):
                    content += f' [shared a photo: {t["blip_caption"]}]'
                turns.append({"role": t["speaker"], "content": content})
            sess_ids.append(f"{cid}_s{n}")
            sess_dates.append(dt.strftime(DATE_FMT))
            sess_turns.append(turns)
        qdate = ((latest or datetime(2023, 6, 1)) + timedelta(days=1)).replace(hour=12, minute=0)

        for i, qa in enumerate(qa for qa in conv["qa"]):
            if qa["category"] == 5:
                n_excluded += 1
                continue
            ev_sessions = sorted({
                f"{cid}_s{m.group(1)}"
                for e in (qa.get("evidence") or [])
                if (m := re.match(r"D(\d+):", str(e)))
            })
            out.append({
                "question_id": f"{cid}_q{i}",
                "question_type": CAT_MAP[qa["category"]],
                "locomo_category": qa["category"],
                "question": qa["question"],
                "answer": str(qa.get("answer", "")),
                "question_date": qdate.strftime(DATE_FMT),
                "answer_session_ids": ev_sessions,
                "haystack_dates": sess_dates,
                "haystack_session_ids": sess_ids,
                "haystack_sessions": sess_turns,
            })
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print(f"converted {len(out)} questions ({n_excluded} adversarial excluded), "
          f"{len(data)} conversations -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
