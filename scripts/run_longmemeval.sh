#!/usr/bin/env bash
# DuoMem — LongMemEval-S 500 题一键测试脚本
#
# 用法:
#   bash scripts/run_longmemeval.sh all              # 全流程(推荐首次)
#   bash scripts/run_longmemeval.sh <stage>          # 单阶段:infra|ingest|embed|run|judge|report
#
# 必需环境变量:
#   OPENROUTER_API_KEY 或 OPENAI_API_KEY   Reader/Judge 的 API key
#   DUOMEM_DATASET                          longmemeval_s_cleaned.json 的绝对路径
# 可选环境变量(默认值见 duomem/config.py):
#   DUOMEM_DSN        PG 连接串(默认 postgresql://duomem:duomem@127.0.0.1:54331/duomem)
#   DUOMEM_DEVICE     mps|cuda|cpu(默认 mps,Linux+NVIDIA 用 cuda)
#   DUOMEM_API_BASE   默认 https://openrouter.ai/api/v1;直连 OpenAI 改为 https://api.openai.com/v1
#   DUOMEM_READER_MODEL / DUOMEM_JUDGE_MODEL
#                     默认 openai/gpt-4.1-mini / openai/gpt-4o-2024-08-06(OpenRouter 命名;
#                     直连 OpenAI 时去掉 "openai/" 前缀)
#   RUN_ID            结果文件名前缀(默认 duomem-v1)
#
# 所有阶段均可断点续跑:中断后重新执行同一阶段即可,已完成的部分自动跳过。

set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"
RUN_ID="${RUN_ID:-duomem-v1}"
PY=".venv/bin/python"
DATASET_SHA_EXPECTED="d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"

say()  { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

preflight() {
  say "前置检查"
  command -v docker >/dev/null || die "需要 docker(用于 pgvector 容器)"
  command -v uv >/dev/null || command -v python3 >/dev/null || die "需要 uv 或 python3"
  [ -n "${DUOMEM_DATASET:-}" ] || die "请设置 DUOMEM_DATASET=/path/to/longmemeval_s_cleaned.json(下载方式见 docs/测试说明_LongMemEval-S.md)"
  [ -f "$DUOMEM_DATASET" ] || die "数据集文件不存在: $DUOMEM_DATASET"
  sha=$(shasum -a 256 "$DUOMEM_DATASET" 2>/dev/null | cut -d' ' -f1 || sha256sum "$DUOMEM_DATASET" | cut -d' ' -f1)
  if [ "$sha" != "$DATASET_SHA_EXPECTED" ]; then
    printf '\033[1;33mWARN: 数据集 SHA-256 与本项目冻结实验(%s)不一致,成绩不可直接对比\033[0m\n' "${DATASET_SHA_EXPECTED:0:12}"
  fi
  if [ "$STAGE" = "all" ] || [ "$STAGE" = "run" ] || [ "$STAGE" = "judge" ]; then
    [ -n "${OPENROUTER_API_KEY:-}${OPENAI_API_KEY:-}" ] || die "run/judge 阶段需要 OPENROUTER_API_KEY 或 OPENAI_API_KEY"
  fi
  echo "OK"
}

stage_infra() {
  say "阶段 infra:PG 容器 + Python 环境"
  if ! docker ps --format '{{.Names}}' | grep -q '^duomem-pg$'; then
    docker rm -f duomem-pg >/dev/null 2>&1 || true
    docker run --name duomem-pg -e POSTGRES_DB=duomem -e POSTGRES_USER=duomem \
      -e POSTGRES_PASSWORD=duomem -p 54331:5432 -v duomem_pgdata:/var/lib/postgresql/data \
      -d pgvector/pgvector:pg16 postgres -c shared_buffers=1GB -c work_mem=64MB
    sleep 5
  fi
  docker exec duomem-pg pg_isready -U duomem >/dev/null || die "PG 未就绪"
  if [ ! -x "$PY" ]; then
    command -v uv >/dev/null || die "缺少 uv(安装: curl -LsSf https://astral.sh/uv/install.sh | sh)"
    uv venv --python 3.12 .venv
    uv pip install -p .venv/bin/python -e .
  fi
  "$PY" -m duomem.cli initdb
}

stage_ingest() { say "阶段 ingest:解析入库(零 API token,约 2 分钟)"; "$PY" -m duomem.cli ingest; "$PY" -m duomem.cli stats; }

stage_embed() {
  say "阶段 embed:本地 embedding(零 API token;Apple M 系约 35 分钟,CUDA 更快,纯 CPU 数小时)"
  "$PY" -m duomem.cli embed --kind all
  "$PY" -m duomem.cli stats
}

stage_run()    { say "阶段 run:500 题 Reader(唯一消耗 API token 的查询环节,约 25-40 分钟)"; "$PY" -m duomem.cli run --run-id "$RUN_ID"; }
stage_judge()  { say "阶段 judge:官方分题型 LLM Judge(约 5 分钟)"; "$PY" -m duomem.cli judge --run-id "$RUN_ID"; }
stage_report() { say "阶段 report:精度分项 + token 账本 + 召回"; "$PY" -m duomem.cli report --run-id "$RUN_ID" | tee "results/${RUN_ID}.report.txt"; }

preflight
case "$STAGE" in
  infra)  stage_infra ;;
  ingest) stage_ingest ;;
  embed)  stage_embed ;;
  run)    stage_run ;;
  judge)  stage_judge ;;
  report) stage_report ;;
  all)    stage_infra; stage_ingest; stage_embed; stage_run; stage_judge; stage_report ;;
  *)      die "未知阶段: $STAGE(可选 infra|ingest|embed|run|judge|report|all)" ;;
esac
say "完成(RUN_ID=$RUN_ID,结果在 results/ 目录)"
