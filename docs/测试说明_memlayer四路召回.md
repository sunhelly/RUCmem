# feat/memlayer 分支 — 四路召回配对实验说明

> 四路召回(R1 memos 记忆路 + R2 块向量 + R3 BM25 + R4 消息向量)的代码在
> **`feat/memlayer` 分支**;main 分支是三路冻结版(v1,75.80%)。
> 本文说明如何复现 60 题配对实验(已有结果:三路 46/60 → 四路 47/60,净 +1),
> 或扩到任意规模。一键脚本:`bash scripts/run_memlayer_experiment.sh all`。

## 1. 与主实验的关系(必读)

本实验**叠加在基础构建之上**,不是独立流程:

```
run_longmemeval.sh infra+ingest+embed     ← 必须先完成(原文层+向量,见 测试说明_LongMemEval-S.md)
        │
        ├── run_longmemeval.sh run/judge  → 基线三路结果(rucmem-v1)   ┐
        │                                                              ├─ compare 阶段做同题配对
        └── run_memlayer_experiment.sh    → 四路结果(含记忆抽取)      ┘
```

## 2. 额外前置:本地小模型(Ollama)

记忆抽取由本地小模型完成(构建 API token 恒为 0),需要 Ollama:

```bash
brew install ollama
OLLAMA_FLASH_ATTENTION=1 OLLAMA_NUM_PARALLEL=4 ollama serve &   # 并行度 4 与抽取端并发匹配
ollama pull qwen3:4b                                            # ~2.5GB
```

**关键实现细节(踩坑记录)**:qwen3:4b 是混合思考模型,常规调用会生成上万 token
的思考内容(150s/session,不可用)。本分支通过 **Ollama 原生 `/api/chat` 的
JSON Schema 约束解码 + `think:false`** 调用(见 `rucmem/memlayer.py` 的
`_native_chat`),压到 **4.75s/session** 且输出严格合法 JSON。因此抽取模型必须经
Ollama 原生 API 调用;换 vLLM 部署时用其 `guided_json` 等价物即可。

## 3. 运行

```bash
git checkout feat/memlayer
export OPENROUTER_API_KEY=sk-or-...        # 仅 run/judge 阶段需要
bash scripts/run_memlayer_experiment.sh all
```

| 阶段 | 做什么 | 耗时(M5 Pro 实测,60 题子集) | API token |
|---|---|---|---|
| check | 依赖与前置状态检查 | 秒级 | 0 |
| extract | 子集 session 抽取记忆 → `memos.memories`(带轮次级 provenance) | 2,806 session / **268 min** | **0**(本地 5.7M token) |
| run | 四路召回 Reader(R1 自动启用:`memos.memories` 非空即并入 RRF) | ~8 min | ~360K 入 |
| judge | 官方分题型 Judge | ~2 min | ~15K |
| report | 精度分项 + token 账本 + 召回 | 秒级 | 0 |
| compare | 与基线 run 同题配对(翻转题清单) | 秒级 | 0 |

**规模旋钮**:`N_PER_TYPE=10`(默认,60 题)。改成 `N_PER_TYPE=84` 即全量 500 题,
但抽取需覆盖全部 19,195 个 session,当前单机配置约 **31 小时**,建议先用默认规模验证。

## 4. 已有结果与解读(2026-07-27,60 题)

| 指标 | 三路(v1) | 四路(+R1) |
|---|---:|---:|
| 精度 | 46/60 = 76.67% | **47/60 = 78.33%**(+3 错→对 / −2 对→错) |
| strict / fractional 召回 | 86.67% / 87.25% | 86.67% / **89.22%** |
| 查询 token/题 | ~6,003 | ~6,069(同 6K 预算) |

- 收益形态:R1 在 **multi-session 跨会话聚合**上补齐缺失的 gold session
  (fractional +2pp),典型翻转题是跨会话计数;
- 已知风险(−2 的来源):记忆候选**挤占预算**顶掉含答案的原文块;记忆抽取错误
  **传导**给 Reader。治理方向:R1 席位上限、Reader 中将记忆标注为二手线索;
- **60 题样本只做方向判断**,对外引用精度请用 main 分支 500 题冻结值(75.80%),
  四路数字必须带"60 题配对"限定语。
- 详细分析:[实验记录_memlayer分支_60题_20260727.md](实验记录_memlayer分支_60题_20260727.md)

## 5. 排障

- `Ollama 未运行` / `缺少模型`:按 §2 安装;`ollama list` 应能看到 qwen3:4b。
- 抽取极慢(>60s/session):大概率没走约束解码(检查是否直连了 OpenAI 兼容端点
  而非原生 `/api/chat`),或 Ollama 未开 `OLLAMA_NUM_PARALLEL=4`。
- compare 报找不到基线:先在 main 或本分支跑出 `results/rucmem-v1.judgments.jsonl`
  (见主测试说明),或用 `BASELINE_RUN_ID=<你的基线>` 指定。
- 想清空记忆层重抽:`psql ... -c "TRUNCATE memos.memories;"`(不影响 rawstore)。
