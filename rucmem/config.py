"""Central configuration. Everything overridable via environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    dsn: str = os.getenv("RUCMEM_DSN", "postgresql://rucmem:rucmem@127.0.0.1:54331/rucmem")
    dataset_path: str = os.getenv(
        "RUCMEM_DATASET",
        "/Users/xilin/Documents/Codex/2026-07-16/ni-ge/work/longmemeval_s_download/longmemeval_s_cleaned.json",
    )
    results_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RUCMEM_RESULTS", str(PROJECT_ROOT / "results")))
    )

    # Local models (zero API tokens). MPS on Apple silicon.
    embed_model: str = os.getenv("RUCMEM_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
    embed_dim: int = int(os.getenv("RUCMEM_EMBED_DIM", "768"))
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    rerank_model: str = os.getenv("RUCMEM_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    device: str = os.getenv("RUCMEM_DEVICE", "mps")

    # API models (the ONLY source of billable tokens; via OpenRouter by default).
    api_base_url: str = os.getenv("RUCMEM_API_BASE", "https://openrouter.ai/api/v1")
    reader_model: str = os.getenv("RUCMEM_READER_MODEL", "openai/gpt-4.1-mini")
    judge_model: str = os.getenv("RUCMEM_JUDGE_MODEL", "openai/gpt-4o-2024-08-06")

    # Optional local extraction LLM for the MemOS memory layer (Ollama/vLLM/MLX endpoint).
    local_llm_base_url: str = os.getenv("RUCMEM_LOCAL_LLM_BASE", "http://127.0.0.1:11434/v1")
    local_llm_model: str = os.getenv("RUCMEM_LOCAL_LLM_MODEL", "qwen3:4b")

    # Retrieval / budget knobs (design doc §6). v1 frozen configuration.
    chunk_token_cap: int = 360
    vec_chunk_k: int = 50
    fts_chunk_k: int = 50
    vec_msg_k: int = 60
    rrf_k: int = 60
    rerank_keep: int = 48
    expand_turns: int = 2
    block_token_cap: int = 1600
    turn_token_cap: int = 600
    memory_seat_cap: int = int(os.getenv("RUCMEM_MEMORY_SEAT_CAP", "12"))
    enum_mentions_per_session: int = 4
    enum_snippet_tokens: int = 90
    enum_ledger_frac: float = float(os.getenv("RUCMEM_ENUM_LEDGER_FRAC", "0.6"))
    evidence_budget: int = int(os.getenv("RUCMEM_BUDGET", "6000"))
    reader_max_out: int = int(os.getenv("RUCMEM_READER_MAX_OUT", "900"))
    workers: int = int(os.getenv("RUCMEM_WORKERS", "6"))

    @property
    def api_key(self) -> str:
        key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY or OPENAI_API_KEY is required for reader/judge")
        return key


CFG = Config()
