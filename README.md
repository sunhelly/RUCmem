# RUCmem — 双层记忆系统(MemOS + PostgreSQL)

面向华为「难题5:面向长期运行 LLM Agent 的高效记忆构建和查询算法」的实现。

- 设计方案:[docs/设计方案_MemOS+PG长期记忆系统.md](docs/设计方案_MemOS+PG长期记忆系统.md)
- 测试结果报告(LongMemEval-S):[docs/测试结果_LongMemEval-S_500题_20260726.md](docs/测试结果_LongMemEval-S_500题_20260726.md)
- 测试结果报告(LoCoMo):[docs/测试结果_LoCoMo_1540题_20260730.md](docs/测试结果_LoCoMo_1540题_20260730.md)
- 复测指南:[docs/测试说明_LongMemEval-S.md](docs/测试说明_LongMemEval-S.md)
- 汇报 PPT:[docs/RUCmem_三页汇报.pptx](docs/RUCmem_三页汇报.pptx)

核心思想(与设计方案 §3 对应):

- **构建零 API token**:原文全量入 PostgreSQL(rawstore schema),本地 embedding(MPS)
  + PG 全文检索索引;可选的记忆抽取层用本地小模型(OpenAI-compatible 端点,如
  Ollama/vLLM/MLX),不消耗任何计费 token。
- **双层存储**:摘要/记忆条目只做索引键(memos schema,MemOS postgres 后端表结构),
  原文才是证据;回答前沿 provenance 回填原文。
- **查询预算硬约束**:向量+BM25(RRF)混合召回 → bge-reranker 交叉重排 → 邻近轮证据
  回填 → 题型路由 → token 预算装载(默认 6K)→ GPT-4.1-mini 单次作答(全链路唯一
  API 调用)。
- **评测口径**:LongMemEval-S cleaned 500 题,官方分题型 judge prompt
  (gpt-4o-2024-08-06),与本机既有 MemOS-LedgerMem-PG 项目的冻结实验完全同口径,
  可直接对比(其 main 底座为 78.6%)。

## 给复测者:一键测试

```bash
export OPENROUTER_API_KEY=sk-or-...
export RUCMEM_DATASET=/abs/path/longmemeval_s_cleaned.json
bash scripts/run_longmemeval.sh all
```

完整说明(环境要求、数据集下载与 SHA 校验、分阶段命令、结果解读、排障):
[docs/测试说明_LongMemEval-S.md](docs/测试说明_LongMemEval-S.md)。

## 快速开始

```bash
# 1. 基础设施:PG(pgvector)+ venv(本机 docker compose 插件不可用,直接 docker run)
docker run --name rucmem-pg -e POSTGRES_DB=rucmem -e POSTGRES_USER=rucmem \
  -e POSTGRES_PASSWORD=rucmem -p 54331:5432 -v rucmem_pgdata:/var/lib/postgresql/data \
  -d pgvector/pgvector:pg16
uv venv --python 3.12 && uv pip install -p .venv/bin/python -e .

# 2. 构建(零 API token;embedding 在 Apple MPS 上本地计算)
python -m rucmem.cli initdb
python -m rucmem.cli ingest          # 解析数据集、session 去重入库、分块、FTS
python -m rucmem.cli embed           # 本地 embedding(可中断续跑)

# 3. 查询 + 评测
export OPENROUTER_API_KEY=...        # Reader/Judge 经 OpenRouter
python -m rucmem.cli run --limit 12  # 12 题冒烟
python -m rucmem.cli run             # 全量 500 题 Reader
python -m rucmem.cli judge           # 官方 judge
python -m rucmem.cli report          # 精度分项 + 四象限 token 账本
```

## 冻结结果(v4,2026-07-29)

LongMemEval-S cleaned 500 题,官方分题型 judge(gpt-4o-2024-08-06):

- **总精度 78.00%(390/500),超过出题方 RecMem 论文方法(76.8)**;分项:
  assistant 98.2 / user 85.7 / knowledge-update 84.6 / preference 76.7 /
  temporal 73.7 / multi-session 66.2
- **构建 API token = 0**(本地 embedding:19,195 sessions / 199,509 messages / 253,956 chunks)
- **查询 token**:平均 6,076/题(门限 9,190)
- strict session recall **93.62%** / fractional **95.28%**(弃答题除外)
- 产物:`results/rucmem-v4-500.{predictions,judgments}.jsonl`
- **LoCoMo(1,540 题,剔除 adversarial):83.77%**,temporal 85.1 / single-hop 91.1,
  查询均 6,171/题、构建 0 API token —— 见 [docs/测试结果_LoCoMo_1540题_20260730.md](docs/测试结果_LoCoMo_1540题_20260730.md)

## 答辩口径提醒(对外表述边界)

1. **"MemOS + PostgreSQL" 的准确含义**:本项目采用的是 **MemOS postgres 后端
   兼容的存储契约**(`memos.memories`/`memos.edges` 表结构与记忆条目格式,与
   MemOS 官方 `graph_dbs/postgres.py` 对齐)**+ 自研检索管线**(三路召回/RRF/
   重排/回填/预算控制,见 PPT 第 2 页"表结构"措辞),并非运行 MemOS 框架本体。
   若评审要求接入 MemOS 本体检索:将 MemOS TreeTextMemory 指向同一 postgres
   后端、以 `search(mode="fast")` 并联召回路即可,管线其余部分不变。
2. **召回率的基准口径**:strict session recall 93.62% 为 LongMemEval-S 口径;
   LoCoMo 为 92.25%(见 docs/测试结果_LoCoMo_1540题_20260730.md)。PPT 第 3 页指标块
   因空间未区分,引用时请注明基准。
3. **记忆抽取层为可选档**:v4 交付版默认关闭(闸门实验证明其在当前体系无增量,
   docs/实验记录_memagg分支_20260729.md);构建 API token = 0 的结论不依赖该层。

版本史:v1(75.80%)→ +Reader 题型强化 76.80% → +计数题穷举台账 77.20%(v2)
→ +结构化盘点表 77.60%(v3)→ +代码化日期算术 **78.00%**(tag v4-78.00)。
四级改进均经 500 题配对验证;消融与各分支实验见 docs/ 实验记录。

## 目录

- `rucmem/` 包:`ingest`(构建)、`retrieve`/`rerank`/`evidence`(查询)、
  `reader`/`judge`(评测)、`memlayer`(MemOS 记忆抽取层,可选档)
- `results/` 运行产物(预测、判分、账本;gitignored)
