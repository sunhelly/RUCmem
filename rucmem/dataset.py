"""LongMemEval-S cleaned dataset loading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from .config import CFG

DATE_FMT = "%Y/%m/%d (%a) %H:%M"


def parse_date(raw: str) -> datetime | None:
    try:
        return datetime.strptime(raw.strip(), DATE_FMT)
    except (ValueError, AttributeError):
        return None


@dataclass(frozen=True)
class Question:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    answer_session_ids: tuple[str, ...]

    @property
    def is_abstention(self) -> bool:
        return self.question_id.endswith("_abs")


@lru_cache(maxsize=1)
def load_raw() -> list[dict]:
    with open(CFG.dataset_path) as f:
        return json.load(f)


def questions() -> list[Question]:
    return [
        Question(
            question_id=item["question_id"],
            question_type=item["question_type"],
            question=item["question"],
            answer=str(item["answer"]),
            question_date=item["question_date"],
            answer_session_ids=tuple(item.get("answer_session_ids", [])),
        )
        for item in load_raw()
    ]
