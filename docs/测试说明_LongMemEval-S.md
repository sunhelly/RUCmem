# RUCmem — LongMemEval-S 500 题测试说明

> 交付给第三方复测用。按本文操作,可从零复现 RUCmem 在 LongMemEval-S 上的
> 冻结结果:**v2:总精度 77.20%(386/500),构建 API token = 0,查询平均 5,940 token/题**。
> 一键脚本:`bash scripts/run_longmemeval.sh all`;本文是脚本每一步的展开说明。

## 1. 系统与硬件要求

| 项 | 要求 | 说明 |
|---|---|---|
| 操作系统 | macOS(Apple Silicon)/ Linux | 冻结实验在 Apple M5 Pro / 48GB 上完成 |
| GPU | Apple MPS 或 NVIDIA CUDA;纯 CPU 也可 | 只影响本地 embedding/重排速度,不影响成绩 |
| 磁盘 | ≥ 10 GB | PG 数据卷约 4 GB + 模型缓存约 3 GB |
| 软件 | Docker、[uv](https://docs.astral.sh/uv/)、Python 3.11+ | PG 用 `pgvector/pgvector:pg16` 容器,无需本机装 PG |
| 网络 | 可访问 HuggingFace(下载 2 个模型)与 API 端点 | 模型:`BAAI/bge-base-en-v1.5`(~0.4GB)、`BAAI/bge-reranker-v2-m3`(~2.3GB),首次运行自动下载 |
| API key | OpenRouter(默认)或 OpenAI | 只用于 Reader(gpt-4.1-mini)与 Judge(gpt-4o-2024-08-06);全量 500 题约 **$2–3** |

设备选择:`export RUCMEM_DEVICE=mps`(Mac 默认)/ `cuda` / `cpu`。

## 2. 数据集获取与校验

使用 **LongMemEval-S cleaned** 版(500 题 JSON 单文件,约 240MB)。两种获取方式:

```bash
# 方式 A:ModelScope(国内快;evalscope 整理的 cleaned 版)
pip install modelscope
modelscope download --dataset evalscope/longmemeval-cleaned longmemeval_s_cleaned.json --local_dir ./data

# 方式 B:官方仓库(原始发布,Google Drive/HF 链接见 README)
# https://github.com/xiaowu0162/LongMemEval
```

**必须校验 SHA-256**(与本项目冻结实验一致,否则成绩不可对比):

```bash
shasum -a 256 data/longmemeval_s_cleaned.json
# 期望:d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
export RUCMEM_DATASET=$PWD/data/longmemeval_s_cleaned.json
```

## 3. 测试流程(六阶段)

```bash
export OPENROUTER_API_KEY=sk-or-...     # 或 OPENAI_API_KEY(并按 §5 改模型名/端点)
export RUCMEM_DATASET=/abs/path/longmemeval_s_cleaned.json
bash scripts/run_longmemeval.sh all
```

各阶段作用、耗时(Apple M5 Pro 实测)与产出:

| 阶段 | 命令(可单独执行) | 耗时 | API token | 产出 |
|---|---|---|---|---|
| infra | `run_longmemeval.sh infra` | ~3 min | 0 | PG 容器(端口 54331)+ venv + schema |
| ingest | `run_longmemeval.sh ingest` | ~2 min | 0 | 去重后 19,195 sessions / 199,509 messages / 253,956 chunks 入库(rawstore schema),含全文索引 |
| embed | `run_longmemeval.sh embed` | ~35 min | 0 | 全部 messages/chunks 的本地向量(bge-base-en-v1.5 fp16) |
| run | `run_longmemeval.sh run` | ~30 min | ~3.0M 入 / 33K 出 | `results/rucmem-v1.predictions.jsonl`(500 行) |
| judge | `run_longmemeval.sh judge` | ~5 min | ~105K | `results/rucmem-v1.judgments.jsonl`(500 行) |
| report | `run_longmemeval.sh report` | 秒级 | 0 | `results/rucmem-v1.report.txt` |

**断点续跑**:任一阶段中断后重新执行同一命令即可;ingest/embed 按行级状态续跑,
run/judge 按 question_id 跳过已完成的题。**重跑一个全新实验**:换 `RUN_ID=xxx` 环境变量
(predictions/judgments 按 run-id 分文件)。

## 4. 结果解读

`report` 输出三部分(即验收口径):

1. **accuracy**:官方 LongMemEval judge 协议——分题型 prompt(基础/temporal/
   knowledge-update/preference 四种 + `_abs` 弃答题专用),judge 模型
   `gpt-4o-2024-08-06`,温度 0,严格 yes/no。六类题型分项 + TOTAL。
2. **token ledger**(四象限账本):
   - `build API tokens: 0` —— 构建阶段零生成调用(题目"构建 token 降 50%"指标的证据);
   - `reader prompt/completion` —— 查询阶段唯一 API 调用的进出 token,
     avg 应在 6,100 以内(对标门限 9,190);
   - `judge tokens` —— 评测自身开销,不计入查询成本。
3. **evidence recall**:预测所用证据 session 对 gold `answer_session_ids` 的
   strict/fractional 召回(弃答题按官方协议剔除),用于定位"检索丢"还是"作答错"。

冻结参考值(RUN_ID=rucmem-v1,2026-07-26):

```
TOTAL 386/500 = 77.20%  (v2;v1 历史基线为 379/500 = 75.80%)
  single-session-assistant 98.21 | single-session-user 87.14 | knowledge-update 83.33
  single-session-preference 73.33 | temporal-reasoning 71.43 | multi-session 60.90
reader prompt avg 5,937 / max 6,216;query total avg 6,003
strict recall 88.09% / fractional 90.67%
```

由于 Reader/Judge 是 LLM,复测总分存在 ±1% 左右的正常抖动;结构性偏差(某题型
差 5 个点以上)才值得排查。

## 5. 常用配置变更

| 需求 | 做法 |
|---|---|
| 直连 OpenAI 而非 OpenRouter | `export RUCMEM_API_BASE=https://api.openai.com/v1 RUCMEM_READER_MODEL=gpt-4.1-mini RUCMEM_JUDGE_MODEL=gpt-4o-2024-08-06 OPENAI_API_KEY=sk-...` |
| 换 PG 端口/实例 | `export RUCMEM_DSN=postgresql://user:pass@host:port/db`(需 pgvector 扩展) |
| 调查询预算 | `export RUCMEM_BUDGET=6000`(默认;消融显示 8000 反而降精度,不建议改) |
| 提高 API 并发 | `export RUCMEM_WORKERS=6`(默认;OpenRouter 免费档限速时降为 2-3) |

## 6. 排障

- **`connection refused` (PG)**:`docker ps` 确认 `rucmem-pg` 在跑;端口冲突时改
  `-p 54332:5432` 并同步改 `RUCMEM_DSN`。
- **HuggingFace 下载慢/失败**:`export HF_ENDPOINT=https://hf-mirror.com` 后重试。
- **MPS 报错(非 Apple 机器)**:`export RUCMEM_DEVICE=cpu`(或 `cuda`)。
- **API 429/超时**:客户端自带 4 次退避重试;个别题失败会打印 `reader ERROR`
  并跳过,**重新执行 run 阶段即可补齐缺题**(按 question_id 续跑)。
- **judge 输出非 yes/no**:该题会报错跳过,重跑 judge 阶段补齐。
- **成绩与冻结值差距大**:依次核对——数据集 SHA、Reader/Judge 模型名、
  `RUCMEM_BUDGET` 与检索参数是否为默认、`report` 中 judged 数是否为 500。

## 7. 方法说明(评审者视角,1 段话)

RUCmem 采用"双层存储 + 预算硬约束"设计:构建期**不调用任何生成式模型**
(原文全量入 PostgreSQL,本地 bge 向量 + PG 全文索引,故构建 API token 恒为 0);
查询期在题目 haystack 范围内做三路召回(块向量 / 块 BM25 / 消息向量,RRF 融合),
bge-reranker-v2-m3 本地交叉重排,按命中回填原文邻近轮次,经题型路由
(temporal/knowledge-update 按时间排序、multi-session 会话多样性优先、
证据不足显式弃答提示)后在 6,000 token 硬预算内装载证据,最后由 GPT-4.1-mini
单次作答——这是全链路唯一的 API 调用。评测用官方分题型 judge prompt,与
LongMemEval 官方 `evaluate_qa.py` 逐字一致。
