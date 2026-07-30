"""Deterministic date arithmetic injection for temporal-reasoning questions.

GPT-4.1-mini reliably mis-computes date differences, and asking it to compute
step-by-step makes things worse (docs/实验记录_reader-prompts分支: temporal -2).
So the arithmetic is done HERE, in code: after evidence selection, parse every
absolute date visible to the reader (session headers + in-text dates), and
inject a precomputed reference card — weekday, distance to the question date,
and pairwise gaps — so the reader looks numbers up instead of computing them.
Zero API cost; the card costs ~100-250 prompt tokens inside the same budget.
"""
from __future__ import annotations

import re
from datetime import datetime

from .dataset import parse_date

_MONTHS = "January February March April May June July August September October November December".split()
_MON_RE = "|".join(_MONTHS + [m[:3] for m in _MONTHS])
_TEXT_DATE = re.compile(
    rf"\b({_MON_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?\b", re.I
)
_ISO_DATE = re.compile(r"\b(\d{4})/(\d{1,2})/(\d{1,2})\b")


def _month_num(name: str) -> int:
    name = name[:3].lower()
    for i, m in enumerate(_MONTHS, 1):
        if m[:3].lower() == name:
            return i
    return 0


def dates_in_text(text: str, year_hint: int) -> list[datetime]:
    out = []
    for m in _TEXT_DATE.finditer(text):
        mon, day = _month_num(m.group(1)), int(m.group(2))
        year = int(m.group(3)) if m.group(3) else year_hint
        try:
            out.append(datetime(year, mon, day))
        except ValueError:
            continue
    for m in _ISO_DATE.finditer(text):
        try:
            out.append(datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            continue
    return out


def reference_card(question_date_raw: str, blocks) -> str:
    """Precomputed date facts for the dates the reader can see. '' if no anchor."""
    qd = parse_date(question_date_raw)
    if qd is None:
        return ""
    found: set[datetime] = set()
    for b in blocks:
        sd = parse_date(b.session_date)
        year_hint = (sd or qd).year
        if sd is not None:
            found.add(datetime(sd.year, sd.month, sd.day))
        for d in dates_in_text(b.text, year_hint):
            found.add(d)

    qd0 = datetime(qd.year, qd.month, qd.day)
    dates = sorted(d for d in found if abs((qd0 - d).days) <= 400)[:12]
    if not dates:
        return ""

    lines = ["=== Date reference (precomputed — use these numbers, do not recompute) ==="]
    lines.append(f"Question date: {qd0:%Y/%m/%d} ({qd0:%A})")
    for d in dates:
        delta = (qd0 - d).days
        rel = f"{delta} days before the question date" if delta > 0 else (
            "same day as the question date" if delta == 0 else f"{-delta} days after the question date")
        lines.append(f"{d:%Y/%m/%d} ({d:%A}) — {rel}")
    if 2 <= len(dates) <= 6:
        lines.append("Gaps between these dates:")
        for i in range(len(dates)):
            for j in range(i + 1, len(dates)):
                lines.append(f"  {dates[i]:%Y/%m/%d} → {dates[j]:%Y/%m/%d}: {(dates[j] - dates[i]).days} days")
    return "\n".join(lines)


DATE_HINT = (
    " A 'Date reference' section at the end lists every date with its weekday, its distance "
    "in days from the question date, and the gaps between dates — these are computed by a "
    "calendar program and are exact. Use these numbers directly; never recompute date "
    "arithmetic yourself. In-text dates without a year are assumed to be in the session's year. "
    "The reference lists dates that merely APPEAR in the excerpts — it does not by itself "
    "answer anything: if the excerpts do not actually contain the asked event, still say you "
    "do not have that information."
)
