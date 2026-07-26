# 面向长期运行 LLM Agent 的高效记忆构建与查询算法
## —— 基于 MemOS + PostgreSQL 的低成本记忆系统设计方案

> 针对华为理论研究部「难题5」。方案定稿日期:2026-07-26。
> 核心思路:**构建阶段用本地小模型(零 API token)做懒惰式批量抽取,摘要/事实入 MemOS(PG 后端),原文全量入 PostgreSQL;查询阶段纯 embedding 多路召回 + 交叉重排 + 原文证据回填,并施加硬性 token 预算**,使唯一的 API 开销只剩最终作答一次调用。

---

## 0. 摘要(TL;DR)

| 维度 | 题目要求 | 本方案目标 | 达成手段 |
|---|---|---|---|
| 构建 token | 比现有 SOTA 降 ≥50%(MemoryOS 669.2K → ≤334.6K) | **API token ≈ 0(降幅 ~100%);若计本地小模型 token,约 150–250K(降 60%+)** | 抽取/摘要/固化全部由本地部署的小模型完成(MemReader-4B / Qwen3-4B),且采用话题级批量抽取而非逐轮抽取 |
| 查询 token | 不高于现有 SOTA(MemoryOS 9.19K/题) | **≤8K/题(预算硬约束,可调至 2K)** | 查询理解与重排均在本地完成;仅最终作答调用 GPT-4.1-mini,注入上下文由 token 预算控制器裁剪 |
| 精度 | 比 SOTA 提升 20%(74.4 → 89.3?) | **分阶段:P1 ≥77(超 RecMem 76.8)→ P2 ≥83 → P3 冲击 87+**;并向出题方澄清 20% 的口径(见 §7.3) | 摘要索引 + 原文证据双层检索、混合召回(向量+BM25+RRF)、交叉编码重排、按题型路由(时间推理/知识更新/弃答专项策略) |

关键依据:题目表格数据与华为参与的 RecMem 论文(arXiv:2605.16045,LongMemEval-S + GPT-4.1-mini)Table 2 完全一致,RecMem 本身做到 76.8 精度 / 365.5K 构建 / 5.89K 查询——这是本方案的直接对标线。

---

## 1. 题目拆解与量化目标

### 1.1 题目给出的基线(LongMemEval-S,GPT-4.1-mini 后端,按 conversation 平均)

| 算法 | 精度 | 构建 Token (K) | 查询 Token (K) |
|---|---|---|---|
| Full Context | 66.2 | 0 | 112.5 |
| Naive RAG | 67.0 | 0 | 11.93 |
| MemoryOS | 74.4 | 669.2 | 9.19 |
| A-Mem | 71.6 | 1264.3 | 15.46 |
| Mem0 | 71.2 | 1626.5 | 2.0 |

**数据溯源**:这组数字与 RecMem 论文([arXiv:2605.16045](https://arxiv.org/html/2605.16045v1),作者含华为云、华为理论实验室)Table 2 逐格一致(Full Context 112.5K 应为原文 112.25K 的四舍五入)。该文自己的方法 RecMem:**精度 76.8,构建 365.49K,查询 5.89K**。这说明:

1. 出题方已有内部方案做到 76.8,我们的方案应以**明显超过 76.8** 为底线目标;
2. "现有 SOTA" 的合理解读是 **MemoryOS(精度 74.4)**:构建目标 ≤ 669.2K×50% = **334.6K**,查询目标 ≤ **9.19K**;
3. 题目口径中,构建/查询 token 都是**发给 GPT-4.1-mini(计费 API)的 token**——这正是"本地小模型抽取"能釜底抽薪的原因。

### 1.2 精度 +20% 的可行性边界(必须提前说清楚)

- 若理解为**相对提升 20%**:74.4 × 1.2 = **89.3**。
- 但 LongMemEval 原论文的 Oracle 实验(给模型只喂标准证据 session,检索完美)下 GPT-4o 也只有 **87.0%**([arXiv:2410.10813](https://arxiv.org/abs/2410.10813))。也就是说,**89.3 大概率超过了 GPT-4.1-mini 这个作答模型自身的天花板**——无论记忆系统多好,答错的那部分是模型理解/推理错,不是检索错。
- 公开文献中 LongMemEval-S 最好成绩:Emergence AI 86%(GPT-4o 作答)、Zep 71.2(GPT-4o)、LiCoMemory 73.8(GPT-4o-mini)、RecMem 76.8(GPT-4.1-mini)。
- **结论**:向出题方澄清口径(是 89.3,还是"消化 SOTA 与 Oracle 差距的大部分",还是允许换更强作答模型)。本方案按"检索侧做到接近 Oracle(证据 session 级 Recall→95%+),作答侧用题型路由榨干 GPT-4.1-mini"设计,分阶段目标 77 → 83 → 87+;若允许在同等查询 token 预算下换用更强作答模型(题目未限定作答模型),89+ 是可达的。

### 1.3 基准测试对象

- **LongMemEval-S**(ICLR 2025):500 题,每题 haystack ≈ 40 个 session / ~115k token;七类问题:single-session-user 70、single-session-assistant 56、single-session-preference 30、multi-session 133、knowledge-update 78、temporal-reasoning 133,其中 30 题为弃答(abstention)变体。判分为 GPT-4o LLM-as-judge(官方脚本,与人一致率 >97%)。
- **LoCoMo**(Snap Research):10 个标注超长对话(拼接后 ~26k token/对话),QA 分 single-hop / multi-hop / temporal / open-domain 等,主流用 LLM-as-Judge J 分数。注意各家自报成绩口径通胀严重(62~92 都有),自验证时必须固定 judge 模型与 prompt。

---

## 2. 现有系统为什么贵:构建开销的第一性分析

四份调研(详见 §10 参考文献)汇总出的结论:现有系统构建贵的根源是**"贪心式逐轮固化 + 上下文重放 + 级联改写"**:

| 系统 | 构建机制 | 贵在哪 |
|---|---|---|
| Mem0 | 每对消息:抽取调用(带滚动摘要+10条历史)→ 每个事实再做 ADD/UPDATE/DELETE/NOOP 裁决调用(带10条相似记忆) | 逐轮触发 ×2 次调用,摘要与相似记忆被反复重放 → 1626.5K |
| A-Mem | 每条记忆:生成结构化笔记 → LLM 链接生成 → 触发邻居记忆演化改写 | 一条新记忆引发多次调用且级联改写旧记忆 → 1264.3K |
| MemoryOS | STM→MTM→LPM 三级搬运,页摘要、段合并、画像更新均调 LLM | 分层搬运的每一跳都是 LLM 调用 → 669.2K |

反例证明这条路不必走:**LightMem**(ICLR 2026,[arXiv:2510.18866](https://arxiv.org/abs/2510.18866))用"小模型预压缩 → 话题分段 → 攒批摘要 → 在线软插入 + 睡眠时离线固化",在 LongMemEval 上把总 token 从 Mem0 的 1152.6K 压到 **28.3K(降 ~40×)**、API 调用从 811 次降到 18 次,精度反而从 53.6 升到 **68.6**(GPT-4o-mini 口径)。**Nemori、SeCom、PREMem、Sleep-time Compute 等 2025-2026 的一批工作都收敛到同一组原则**——本方案把这些原则落到 MemOS+PG 工程栈上:

1. **批量化**:按话题/episode 攒批抽取,不逐轮调用;
2. **小模型化**:抽取、摘要、压缩、重排交给 <4B 本地模型(1–3B 小模型 + 轻量微调即可胜任在线记忆抽取,证据见 [arXiv:2604.07798](https://arxiv.org/html/2604.07798v3)、NuExtract 系列);
3. **双层存储**:摘要/事实只做**索引键**,原文才是**证据**——回答前回填原文,避免"抽取丢细节"(题目痛点 2);
4. **离线固化**:去重、矛盾消解、跨会话链接放到"睡眠时段"异步做,不占在线路径;
5. **查询预算硬约束**:注入上下文受预算控制器裁剪(题目痛点 3 的对策是用"便宜的本地多路召回+重排"替代"贵的多跳 LLM 查询")。

---

## 3. 总体架构

```mermaid
flowchart LR
    subgraph 在线构建["构建链路(全本地,0 API token)"]
        A[对话消息流] --> B["原文直存 PG<br/>raw_messages(逐轮, 带时间戳)"]
        A --> C["话题分段器<br/>(embedding 相似度低谷, 无 LLM)"]
        C --> D["小模型批量抽取<br/>MemReader-4B / Qwen3-4B @vLLM<br/>每话题段 1 次调用"]
        D --> E["MemOS TreeTextMemory<br/>(postgres 后端: memories+edges)"]
        E -. "provenance: session_id + turn_span" .-> B
    end
    subgraph 离线固化["睡眠时固化(空闲时段, 全本地)"]
        E --> F["去重/矛盾标记/时间线链接<br/>知识更新链 (INVALIDATED_BY)"]
        F --> E
    end
    subgraph 查询链路["查询链路(仅最终作答 1 次 API 调用)"]
        Q[用户问题] --> R["查询理解(本地小模型):<br/>改写/时间窗解析/题型路由"]
        R --> S1["MemOS search(fast, 纯向量)"]
        R --> S2["PG 混合检索:<br/>pgvector HNSW + BM25/zhparser + RRF"]
        S1 --> T["bge-reranker-v2-m3 交叉重排(本地)"]
        S2 --> T
        T --> U["证据回填:命中记忆 → 拉取 PG 原文邻近轮次"]
        U --> V["Token 预算控制器 (B≤8K)"]
        V --> W["GPT-4.1-mini 作答(唯一 API 调用)"]
    end
```

**技术栈选定**(全部经调研核实,2026-07 时点):

| 组件 | 选型 | 理由 |
|---|---|---|
| 记忆框架 | **MemOS 2.0.25**(PyPI 包名 `MemoryOS`,Apache-2.0,Python≥3.10) | 题目指定方向;官方 main 分支**已内置 `postgres` 图后端**(`src/memos/graph_dbs/postgres.py`,基于 pgvector,`memories`+`edges` 两表模拟图,无需 Neo4j/Qdrant/Apache AGE) |
| 数据库 | **PostgreSQL 16/17 + pgvector 0.8.x**(HNSW + 迭代索引扫描)+ zhparser(中文 FTS) | 单实例同时承载 MemOS 记忆库与原文库;0.8 的 `iterative_scan` 解决过滤后召回不足;注意避开 CVE-2026-3172,用修复版 |
| 抽取小模型 | **首选 MemTensor/MemReader-4B**(Qwen3-4B 微调、专做对话记忆抽取的官方配套模型);备选 Qwen3-4B-Instruct-2507(质量)/ Qwen3-1.7B(吞吐),vLLM 部署 + JSON 约束解码 | 零 API 成本;MemOS 的 LLM 工厂支持 openai-compatible/vllm/ollama 后端,直接把 MemReader 的抽取 LLM 指到本地端点 |
| Embedding | **Qwen3-Embedding-0.6B(1024 维,Apache 2.0)**;备选 BGE-M3 | 1024 维与 pgvector HNSW 完全兼容;MemOS embedder 工厂支持 sentence_transformer / universal_api |
| Reranker | **bge-reranker-v2-m3**(0.57B,MIT) | 轻量本地交叉重排;Qwen3-Reranker-0.6B 有社区反馈欠佳,慎用小尺寸 |
| 作答模型 | GPT-4.1-mini(与题目基线一致) | 保证对比公平;这是全链路**唯一**消耗 API token 的环节 |

> 关于 "FNL":调研未能在公开渠道找到名为 FNL 的模型(最接近的是气象数据 NCEP FNL 与复旦 fnlp 组织名)。本方案把它抽象为"本地部署的抽取小模型"插槽,默认落位 MemReader-4B;若 FNL 是内部模型,只要暴露 OpenAI-compatible 接口即可原位替换,方案不变。

---

## 4. 构建链路详细设计(对应题目痛点 1:构建费 token)

### 4.1 原文直存(无 token 成本)

每条消息原样写入 PG(见 §5 schema),同步做两件便宜的事:

- 用本地 embedding 模型为**逐轮消息**和**滑窗块(~512 token,重叠 128)**各生成向量;
- 生成 zhparser/英文 `tsvector` 全文索引字段。

这一层保证**细节零丢失**——任何后续检索都能回到原文取证,直接回应题目"记忆抽取丢失细节"的痛点。

### 4.2 话题分段(无 LLM)

参照 LightMem/SeCom 的结论(记忆粒度取"话题段"优于逐轮或整会话,SeCom, ICLR 2025):用**相邻轮次 embedding 相似度低谷 + 轮数/token 上限(如 25 轮或 1024 token)**切分话题段。纯向量计算,不调用任何 LLM。

### 4.3 小模型批量抽取(本地,API token = 0)

- 复用 MemOS 的 `SimpleStructMemReader`:它按窗口(默认 `chat_window_max_tokens≈1024`,重叠 200)**每窗口只调 1 次 LLM**,单次调用同时产出记忆条目列表(key/value/tags/memory_type)+ 120–200 词摘要,并做相对时间→绝对日期、指代消解、第一人称→第三人称改写——prompt 已内置中英双语。
- 把 MemReader 的 LLM 配置指向本地 vLLM 上的 **MemReader-4B**;窗口大小对齐 §4.2 的话题段边界(改造点 C1,见 §8)。
- **fast/fine 两档**:MemOS 原生支持 fast 模式(不调 LLM,只切窗+embedding)。我们的默认档位是 "fine-by-local-SLM":质量接近 fine,成本等于 fast(因为 SLM 免费)。
- 吞吐可行性:LongMemEval-S 全量 500 题 × ~115K token ≈ 5750 万 token 输入。vLLM 上 4B 模型批量推理约 1000+ tok/s 生成,抽取输出约为输入的 1/5~1/4;单张 A100/4090 数小时~1 天内可完成全量构建,纯本地零 API 成本。

### 4.4 在线软插入 + 睡眠时固化

- **在线**:抽取出的记忆条目直接 ADD 进 MemOS(带时间戳与 provenance),**不做**实时的相似记忆检索 + LLM 冲突裁决(这正是 Mem0 构建贵的另一半原因)。
- **离线(睡眠时段)**:空闲时批量执行——
  1. **去重**:embedding 相似度 > 阈值的条目对,交给本地小模型合并(MemOS 自带 `MEMORY_MERGE_PROMPT`);
  2. **知识更新链**:同一实体/属性的新旧值,建立 `INVALIDATED_BY` 边(存 MemOS `edges` 表),旧记忆不删、标记失效时间——knowledge-update 题型(78/500)靠它;
  3. **时间线链接**:同一话题跨 session 的记忆按时间串链——temporal-reasoning 题型(133/500)靠它。
- 理论依据:Letta Sleep-time Compute([arXiv:2504.13171](https://arxiv.org/abs/2504.13171))证明离线固化可降同等精度所需测试时算力 ~5×;LightMem 消融显示"在线硬更新"变体 token 高 3–4 倍且精度更低。

### 4.5 构建阶段 token 账本(预估,LongMemEval-S 单 conversation ≈115K token 历史)

| 环节 | API token(GPT-4.1-mini) | 本地小模型 token |
|---|---|---|
| 原文入库 + embedding | 0 | 0(embedding 模型不计 LLM token) |
| 话题分段 | 0 | 0 |
| 批量抽取(~115K 输入 ÷ 1024/窗 ≈ 112 次本地调用) | **0** | ~130K 输入 + ~30K 输出 |
| 睡眠时固化(去重/链接,只处理相似对) | **0** | ~20–60K |
| **合计** | **≈0(相比 MemoryOS 669.2K 降幅 ~100%)** | **~180–220K(即使按"总 token"口径也比 SOTA 降 ~67%)** |

两种统计口径都满足"降 ≥50%":题目口径(API/计费 token)下降幅接近 100%;最严苛口径(把本地模型 token 一并计入)下约降 67%,且本地 token 的**货币成本为零**。

---

## 5. PostgreSQL 存储设计

单实例、两个 schema:`memos`(MemOS postgres 后端自管,`memories` + `edges` 两表)+ `rawstore`(本方案自管原文层)。

```sql
-- ========== rawstore:原文证据层 ==========
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS zhparser;          -- 中文分词(LoCoMo/英文场景可仅用 english 配置)
CREATE TEXT SEARCH CONFIGURATION zh (PARSER = zhparser);
ALTER TEXT SEARCH CONFIGURATION zh ADD MAPPING FOR n,v,a,i,e,l WITH simple;

CREATE TABLE rawstore.sessions (
    session_id   TEXT PRIMARY KEY,
    conv_id      TEXT NOT NULL,                   -- 所属 conversation(基准评测的分组单位)
    started_at   TIMESTAMPTZ NOT NULL,            -- LongMemEval 每个 session 自带时间戳,必须保留
    meta         JSONB DEFAULT '{}'
);

CREATE TABLE rawstore.raw_messages (
    id           BIGSERIAL PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES rawstore.sessions(session_id),
    turn_idx     INT  NOT NULL,
    role         TEXT NOT NULL CHECK (role IN ('user','assistant')),
    content      TEXT NOT NULL,
    ts           TIMESTAMPTZ NOT NULL,
    tsv          TSVECTOR,                        -- 触发器维护:to_tsvector('zh'/'english', content)
    embedding    HALFVEC(1024),                   -- Qwen3-Embedding-0.6B;halfvec 省一半内存
    UNIQUE(session_id, turn_idx)
);
CREATE INDEX ON rawstore.raw_messages USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX ON rawstore.raw_messages USING gin (tsv);
CREATE INDEX ON rawstore.raw_messages (session_id, turn_idx);

-- 滑窗块表(粗粒度召回单元,~512 token/块)
CREATE TABLE rawstore.chunks (
    id           BIGSERIAL PRIMARY KEY,
    session_id   TEXT NOT NULL,
    turn_span    INT4RANGE NOT NULL,              -- 覆盖的轮次区间,证据回填用
    content      TEXT NOT NULL,
    tsv          TSVECTOR,
    embedding    HALFVEC(1024)
);
CREATE INDEX ON rawstore.chunks USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX ON rawstore.chunks USING gin (tsv);
```

**MemOS 侧**(`memos` schema,由 `GraphDBConfigFactory(backend="postgres", config={...})` 自动建表):`memories(id, memory, properties JSONB, embedding vector(dim), user_name)` + `edges(source_id, target_id, edge_type)`。两个关键约定:

1. `properties.sources = [{"session_id": ..., "turn_span": [s,e]}]` —— **每条记忆强制携带 provenance**,这是"摘要作索引、原文作证据"的桥;
2. `embedding_dimension = 1024`,与 Qwen3-Embedding-0.6B 对齐(MemOS 默认示例是 768,需显式配置)。

**混合检索 SQL(RRF 融合,k=60)**:

```sql
WITH vec AS (
  SELECT id, RANK() OVER (ORDER BY embedding <=> $qvec) AS r
  FROM rawstore.chunks ORDER BY embedding <=> $qvec LIMIT 50
), fts AS (
  SELECT id, RANK() OVER (ORDER BY ts_rank(tsv, $q) DESC) AS r
  FROM rawstore.chunks WHERE tsv @@ plainto_tsquery('zh', $qtext) LIMIT 50
)
SELECT COALESCE(vec.id, fts.id) AS id,
       COALESCE(1.0/(60+vec.r),0) + COALESCE(1.0/(60+fts.r),0) AS rrf
FROM vec FULL OUTER JOIN fts USING (id)
ORDER BY rrf DESC LIMIT 24;
```

---

## 6. 查询链路详细设计(对应题目痛点 2、3:精度与查询 token)

### 6.1 查询理解(本地小模型,API token = 0)

单次本地调用产出三样东西:

1. **改写**:指代消解、补全省略(多轮对话中的短问题);
2. **时间窗解析**:"去年五月""上周"→ 绝对时间区间(temporal-reasoning 133 题的先决条件);
3. **题型路由标签**:`{factual | multi_session | temporal | knowledge_update | preference | abstention_risk}` —— 决定下游策略。

### 6.2 多路召回(全本地、纯 embedding/词法,无 LLM)

并行四路,各取 top-k:

| 路 | 数据源 | 命中什么 |
|---|---|---|
| R1 | MemOS `search(mode="fast", top_k=15)` | 抽取后的记忆条目(事实/偏好/画像)——**注意强制 fast 模式**:MemOS TreeTextMemory 的 fine 检索会走 TaskGoalParser 产生 LLM 调用,若接 API 会吃掉查询预算,我们的查询理解已在 §6.1 本地完成,故关闭 |
| R2 | PG chunks 混合检索(向量+BM25+RRF) | 原文粗块——兜住抽取遗漏的细节 |
| R3 | PG raw_messages 逐轮向量检索 | 精确到轮的细节(single-session-assistant 类题常考 assistant 说过的原话) |
| R4 | 时间窗过滤检索(R2/R3 加 `ts` 谓词;pgvector 0.8 迭代扫描保召回) | temporal / knowledge-update 题 |

### 6.3 重排与证据回填(本地)

1. 四路结果合并去重(按 provenance 归并到 session/turn 粒度),bge-reranker-v2-m3 交叉重排;
2. **证据回填**:排名靠前的"记忆条目"沿 `properties.sources` 回 PG 拉取原文邻近轮次(±2 轮)——摘要负责"找得到",原文负责"答得准";
3. 题型特化:
   - `temporal`:证据按时间排序注入,并在 prompt 中显式给出每段的绝对时间戳;
   - `knowledge_update`:沿 `INVALIDATED_BY` 链取最新值,同时附旧值与变更时间(题目常问"改之前是什么");
   - `abstention_risk`:若重排最高分低于阈值 τ,在 prompt 中指示"若证据不足请明确说不知道"(30 道弃答题的得分点);
   - `multi_session`:保证注入证据覆盖 ≥2 个不同 session(多样性约束,MMR 式选择)。

### 6.4 Token 预算控制器(硬约束)

贪心装载:按重排分从高到低装入上下文,直到预算 B 用尽(默认 **B=6K**,总查询 prompt ≤8K);单条证据超长则截断到轮级。B 是唯一需要调的旋钮:

| B(注入预算) | 预期总查询 token | 对标 |
|---|---|---|
| 1.5K | ~2K | Mem0(2K)口径也能达到,精度换成本 |
| 6K(默认) | ~7–8K | < MemoryOS 9.19K ✅,≈ Naive RAG 11.93K 的 2/3 |
| 10K | ~11K | 消融实验用,验证精度-预算曲线 |

### 6.5 作答(唯一 API 调用)

GPT-4.1-mini 单次调用:题型定制的系统 prompt + 预算内证据 + 问题。不做多跳 LLM 查询、不做自洽采样(那会破坏查询 token 约束)——**多跳的精度收益已经在"便宜侧"(多路召回+重排+证据回填)拿到了**,这正是对题目痛点 3("多跳查询提精度但费 token")的回答:把多跳从 API 侧搬到本地侧。

---

## 7. 达标论证

### 7.1 构建 token:✅(见 §4.5 账本)

API 口径 ≈0(降幅 ~100%);全口径 ~200K(降 ~67%)。均超额满足"降 50%"。LightMem 已实证此路线可行(总 token 降 20–40×,精度反升)。

### 7.2 查询 token:✅

默认配置 ~7–8K < MemoryOS 9.19K;且有 B 旋钮可压到 2K 对齐 Mem0 口径。查询链路上除作答外无任何 API 调用。

### 7.3 精度:分阶段冲击,并管理口径预期

各技术杠杆的预期增益(依据公开文献的可比消融):

| 杠杆 | 预期增益(百分点) | 依据 |
|---|---|---|
| 话题段粒度索引(vs 轮/会话粒度) | +3~5 | SeCom 消融;LightMem 去掉话题分段掉 5.4–6.3 |
| 摘要索引 + 原文证据回填(vs 只用抽取记忆) | +4~8 | LongMemEval 原论文:round 粒度 + fact 扩展检索最优;Naive RAG(纯原文)67 与 MemoryOS(纯记忆)74.4 各有短板,双层取并集 |
| 混合召回(dense+BM25+RRF)+ 交叉重排 | +2~4 | BGE-M3 混合检索较单路 +2~5 nDCG;重排对 top-k 命中率的提升直接传导到 QA |
| 时间窗解析 + 时间线链接 | +3~6(temporal 占 133/500,是最大短板题型) | Zep 时序图对 LongMemEval 部分题型最高 +18.5%;RecMem 也重点做了时序 |
| 知识更新链 + 最新值路由 | +1~2(78/500) | knowledge-update 题的典型失误是新旧值混淆 |
| 弃答阈值策略 | +0.5~1(30/500) | abstention 题不设防几乎全丢 |

- **P1(复现+底座,预计 74~78)**:双层检索 + 重排 + 预算控制,超过 RecMem 76.8 即达成"超越出题方内部线";
- **P2(题型路由,预计 80~84)**:时间/更新/弃答专项策略落地;
- **P3(冲 87+)**:检索侧逼近 Oracle(session 级 Recall@budget → 95%+),抽取侧对 MemReader-4B 做 LoRA 微调(用 LongMemEval 训练侧数据蒸馏);87 已是 GPT-4.1-mini 量级作答模型的实际天花板区间。
- **若坚持 89.3**:需与出题方确认允许更强作答模型或以 LoCoMo(J 分数天花板更高,公开自报 85–92 常见)作为 20% 提升的载体——在 LoCoMo 上,以第三方复现口径的 SOTA(MemOS-0630 73.31,GPT-4o-mini)×1.2 ≈ 88,处于可达区间(MIRIX 85.38、MemMachine 自报 91.7)。

### 7.4 诚实的风险表

| 风险 | 概率 | 对策 |
|---|---|---|
| 精度 +20%(89.3)超过作答模型天花板 | 高 | §7.3 的口径澄清;分阶段汇报;LoCoMo 上冲 88+ |
| 小模型抽取质量不足(漏抽/幻觉) | 中 | 首选官方微调过的 MemReader-4B;JSON 约束解码;抽取仅作索引、原文兜底,漏抽由 R2/R3 原文召回补偿;必要时 LoRA 微调(NuExtract 证明 <4B 微调后抽取可超 GPT-4o) |
| "构建 token"统计口径争议(本地模型算不算) | 中 | 两种口径都汇报(§4.5);本地 token 也比 SOTA 降 67% |
| MemOS postgres 后端成熟度(较新代码路径) | 中 | 冒烟测试先行;备选:Neo4j-community+Qdrant(官方默认 compose),或仿 `qdrant.py` 写 pgvector VecDB 适配器走 GeneralTextMemory;我们的原文层(rawstore)不依赖 MemOS,风险隔离 |
| MemOS fine 检索隐性 LLM 调用污染查询 token 账本 | 低 | 强制 `mode="fast"`;CI 中加 token 计量断言(见 §9) |
| 评测 judge 口径不一致导致成绩不可比 | 中 | 严格用 LongMemEval 官方 `evaluate_qa.py`(GPT-4o judge)与 RecMem 相同设置;LoCoMo 固定 judge prompt 并公开 |

---

## 8. 工程实施计划

**改造/开发点(MemOS 侧尽量零侵入,均为配置或外挂):**

- C1:MemReader 窗口边界对齐话题分段(继承 `SimpleStructMemReader` 覆写切窗逻辑,~200 行);
- C2:抽取 LLM/embedder 配置指向本地 vLLM(纯配置);
- C3:provenance 写入 `properties.sources`(MemOS 记忆元数据已有 sources 字段,补齐 turn_span);
- C4:rawstore schema + 混合检索 SQL + RRF(独立模块,~500 行);
- C5:查询编排器(查询理解→四路召回→重排→回填→预算控制→作答,~800 行);
- C6:睡眠时固化 worker(去重/更新链/时间线,定时任务,~400 行);
- C7:token 计量器(拦截所有 LLM 客户端,分"API/本地 × 构建/查询"四象限记账——这是自验证报告的核心证据)。

**里程碑(6 周)**:

| 周 | 交付 |
|---|---|
| W1 | 环境冒烟:MemOS 2.0.25 + PG(pgvector 0.8/zhparser)+ vLLM(MemReader-4B、Qwen3-Embedding、bge-reranker);MemOS postgres 后端写读通;token 计量器上线 |
| W2 | 构建链路全通:LongMemEval-S 全量入库(原文层+记忆层),出构建 token 报告 |
| W3 | 查询链路 P1:双层检索+重排+预算控制,LongMemEval-S 跑分(目标 ≥77) |
| W4 | 题型路由 P2(时间/更新/弃答),消融:B∈{1.5K,6K,10K} 精度-预算曲线(目标 ≥83) |
| W5 | LoCoMo 适配与跑分;睡眠时固化收益消融;MemReader-4B LoRA 微调(视 P2 缺口决定) |
| W6 | P3 调优冲刺;自验证报告(精度表+四象限 token 账本+消融)与复现脚本打包,交华为验证 |

**硬件需求**:1× A100/H20(或 2× 4090)跑 vLLM(4B 抽取模型 + embedding + reranker 可同卡);PG 单实例(千万级向量以内 HNSW+halfvec 无压力)。全量构建(5750 万 token 输入)在单卡上数小时~1 天。

---

## 9. 自验证评测方案(对齐"测试步骤:自验证 → 华为验证")

1. **数据**:LongMemEval-S(官方 GitHub 下载,500 题)+ LoCoMo(10 对话标注子集)。
2. **精度**:LongMemEval 用官方 `evaluate_qa.py`(GPT-4o judge);LoCoMo 用 LLM-Judge J 分数(judge=GPT-4o,prompt 随代码公开)。同时报告七类题型分项——分项表能直接展示题型路由的贡献,也便于华为复核。
3. **Token**:C7 计量器输出四象限账本(API-构建 / API-查询 / 本地-构建 / 本地-查询),按 conversation 平均,与题目表格同口径对齐;附每次 LLM 调用的原始日志供审计。
4. **消融**(证明每个设计点的必要性):去掉原文回填 / 去掉混合召回 / 去掉题型路由 / 去掉睡眠固化 / B 预算扫描 / 抽取模型换档(MemReader-4B vs Qwen3-1.7B vs GPT-4.1-mini 上限对照)。
5. **可复现交付**:docker compose(PG+vLLM)+ 构建/查询/评测三条命令 + 固定随机种子与模型版本号。

---

## 10. 参考文献与调研来源

**题目直接相关**
- RecMem(题目基线数据出处,华为云/理论实验室参与):arXiv:2605.16045
- LongMemEval:arXiv:2410.10813,github.com/xiaowu0162/LongMemEval
- LoCoMo:arXiv:2402.17753

**记忆系统**
- MemOS:arXiv:2507.03724(完整版)/ 2505.22101,github.com/MemTensor/MemOS(2.0.25,Apache-2.0;postgres 后端:`src/memos/graph_dbs/postgres.py`);配套模型 huggingface.co/MemTensor/MemReader-4B、MemOperator-0.6B
- Mem0:arXiv:2504.19413;A-Mem:arXiv:2502.12110;MemoryOS:arXiv:2506.06326;Nemori:arXiv:2508.03341
- LightMem(低成本构建核心依据):arXiv:2510.18866,github.com/zjunlp/LightMem
- Sleep-time Compute:arXiv:2504.13171;Zep/Graphiti:arXiv:2501.13956;SeCom:arXiv:2502.05589;RMM:arXiv:2503.08026;PREMem:arXiv:2509.10852;Mem-α:arXiv:2509.25911;MemoRAG:arXiv:2409.05591;HippoRAG 2:arXiv:2502.14802;SLM 记忆系统:arXiv:2604.07798
- LLMLingua-2:arXiv:2403.12968

**模型与基础设施**
- Qwen3-Embedding/Reranker:qwenlm.github.io/blog/qwen3-embedding;BGE-M3:arXiv:2402.03216;NuExtract(小模型抽取超 GPT-4o 证据):numind.ai/blog/nuextract-a-foundation-model-for-structured-extraction
- pgvector 0.8(迭代索引扫描/halfvec):postgresql.org/about/news/pgvector-080-released-2952;混合检索 RRF 实践:jkatz05.com/post/postgres/hybrid-search-postgres-pgvector
