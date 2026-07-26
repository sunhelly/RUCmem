"""Token counting (tiktoken o200k_base, the GPT-4.1/4o tokenizer family)."""
from __future__ import annotations

import tiktoken

_ENC = tiktoken.get_encoding("o200k_base")


def count(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


def truncate(text: str, max_tokens: int) -> str:
    ids = _ENC.encode(text, disallowed_special=())
    if len(ids) <= max_tokens:
        return text
    return _ENC.decode(ids[:max_tokens]) + " …"
