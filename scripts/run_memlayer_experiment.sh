#!/usr/bin/env bash
# RUCmem feat/memlayer 分支 — 四路召回(+R1 记忆路)配对实验一键脚本
#
# 前置依赖:必须先在本机完成基础构建(scripts/run_longmemeval.sh 的
#   infra/ingest/embed 三个阶段),即 PG 中已有 rawstore 原文层与向量。
#   若要做配对对比,还需存在基线 run(默认 rucmem-v1 的 judgments)。
#
# 用法:
#   bash scripts/run_memlayer_experiment.sh all        # 全流程(推荐)
#   bash scripts/run_memlayer_experiment.sh <stage>    # 单阶段:check|extract|run|judge|report|compare
#
# 必需环境变量(run/judge 阶段):
#   OPENROUTER_API_KEY 或 OPENAI_API_KEY
# 可选环境变量:
#   N_PER_TYPE        每题型抽取/评测的题数(默认 10 → 60 题;全量 500 题用 84,耗时约 31h)
#   RUN_ID            本实验结果前缀(默认 rucmem-memlayer-60)
#   BASELINE_RUN_ID   配对对比的基线(默认 rucmem-v1;需已存在其 judgments 文件)
#   RUCMEM_LOCAL_LLM_MODEL  抽取小模型(默认 qwen3:4b,经 Ollama 原生 API 约束解码调用)
#
# 所有阶段可断点续跑(extract 按 session、run/judge 按题续跑)。

set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"
N_PER_TYPE="${N_PER_TYPE:-10}"
RUN_ID="${RUN_ID:-rucmem-memlayer-60}"
BASELINE_RUN_ID="${BASELINE_RUN_ID:-rucmem-v1}"
MODEL="${RUCMEM_LOCAL_LLM_MODEL:-qwen3:4b}"
PY=".venv/bin/python"
TYPES="single-session-user single-session-assistant single-session-preference multi-session temporal-reasoning knowledge-update"

say() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

stage_check() {
  say "前置检查"
  [ -x "$PY" ] || die "缺少 .venv,请先跑 scripts/run_longmemeval.sh infra"
  git rev-parse --abbrev-ref HEAD | grep -q memlayer || \
    printf '\033[1;33mWARN: 当前不在 feat/memlayer 分支(四路召回代码在该分支)\033[0m\n'
  "$PY" -m rucmem.cli stats | grep -q "messages embedded.*[1-9]" || \
    die "rawstore 向量未就绪,请先完成 run_longmemeval.sh 的 ingest+embed 阶段"
  curl -sf http://127.0.0.1:11434/api/version >/dev/null || \
    die "Ollama 未运行。安装并启动:brew install ollama && (OLLAMA_FLASH_ATTENTION=1 OLLAMA_NUM_PARALLEL=4 ollama serve &)"
  ollama list | grep -q "${MODEL%%:*}" || die "缺少模型,请执行:ollama pull $MODEL"
  if [ "$STAGE" = "all" ] || [ "$STAGE" = "run" ] || [ "$STAGE" = "judge" ]; then
    [ -n "${OPENROUTER_API_KEY:-}${OPENAI_API_KEY:-}" ] || die "run/judge 需要 OPENROUTER_API_KEY 或 OPENAI_API_KEY"
  fi
  echo "OK  (model=$MODEL, subset=${N_PER_TYPE}/type, run_id=$RUN_ID)"
}

stage_extract() {
  say "阶段 extract:本地小模型抽取记忆入 memos 层(零 API token)"
  echo "预估:每题型 ${N_PER_TYPE} 题的 session 全集,约 4-5s/session(Apple M 系 + 4 并发)"
  "$PY" -m rucmem.cli memlayer --questions-per-type "$N_PER_TYPE"
}

stage_run() {
  say "阶段 run:四路召回(R1 记忆 + R2 块向量 + R3 BM25 + R4 消息向量)Reader"
  for t in $TYPES; do
    "$PY" -m rucmem.cli run --run-id "$RUN_ID" --limit "$N_PER_TYPE" --qtypes "$t"
  done
}

stage_judge()  { say "阶段 judge:官方分题型 Judge"; "$PY" -m rucmem.cli judge --run-id "$RUN_ID"; }
stage_report() { say "阶段 report"; "$PY" -m rucmem.cli report --run-id "$RUN_ID" | tee "results/${RUN_ID}.report.txt"; }

stage_compare() {
  say "阶段 compare:与基线($BASELINE_RUN_ID)同题配对对比"
  [ -f "results/${BASELINE_RUN_ID}.judgments.jsonl" ] || die "找不到基线判分文件 results/${BASELINE_RUN_ID}.judgments.jsonl"
  RUN_ID="$RUN_ID" BASELINE_RUN_ID="$BASELINE_RUN_ID" "$PY" - <<'EOF'
import json, os
rid, bid = os.environ['RUN_ID'], os.environ['BASELINE_RUN_ID']
def load(p): return {json.loads(l)['question_id']: json.loads(l)['correct'] for l in open(p) if l.strip()}
mem, base = load(f'results/{rid}.judgments.jsonl'), load(f'results/{bid}.judgments.jsonl')
common = sorted(set(mem) & set(base))
up = [q for q in common if mem[q] and not base[q]]
dn = [q for q in common if not mem[q] and base[q]]
print(f"配对对比({len(common)} 题):")
print(f"  基线 {bid}(三路): {sum(base[q] for q in common)}/{len(common)}")
print(f"  本次 {rid}(四路): {sum(mem[q] for q in common)}/{len(common)}")
print(f"  翻转: +{len(up)} 错→对 {up} / -{len(dn)} 对→错 {dn}")
EOF
}

stage_check
case "$STAGE" in
  check)   ;;
  extract) stage_extract ;;
  run)     stage_run ;;
  judge)   stage_judge ;;
  report)  stage_report ;;
  compare) stage_compare ;;
  all)     stage_extract; stage_run; stage_judge; stage_report; stage_compare ;;
  *)       die "未知阶段: $STAGE(可选 check|extract|run|judge|report|compare|all)" ;;
esac
say "完成"
