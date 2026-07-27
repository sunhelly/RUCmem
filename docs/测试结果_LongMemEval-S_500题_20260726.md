# RUCmem 测试结果报告 — LongMemEval-S 500 题(2026-07-26)

> 实验主机:Apple M5 Pro / 48GB RAM / macOS(Darwin 25.5)。
> 数据集:LongMemEval-S cleaned 500 题,SHA-256
> `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`。
> Reader:`openai/gpt-4.1-mini`(经 OpenRouter,温度 0);
> Judge:`openai/gpt-4o-2024-08-06`,官方分题型 prompt(与 LongMemEval
> `evaluate_qa.py` 逐字一致),500/500 判分成功,无执行错误。
> 复现方式见 [测试说明_LongMemEval-S.md](测试说明_LongMemEval-S.md);
> 方法设计见 [设计方案_MemOS+PG长期记忆系统.md](设计方案_MemOS+PG长期记忆系统.md)。

## 1. 冻结结果(v1,默认配置)

### 1.1 精度(官方 LLM Judge)

| 题型 | 正确/总数 | 准确率 |
|---|---:|---:|
| single-session-assistant | 55/56 | 98.21% |
| single-session-user | 61/70 | 87.14% |
| knowledge-update | 65/78 | 83.33% |
| single-session-preference | 22/30 | 73.33% |
| temporal-reasoning | 95/133 | 71.43% |
| multi-session | 81/133 | 60.90% |
| **TOTAL** | **379/500** | **75.80%** |

### 1.2 Token 账本(四象限)

| 象限 | 数值 | 说明 |
|---|---|---|
| 构建 · API | **0** | 构建期零生成式调用(设计目标,代码层保证) |
| 构建 · 本地 | 19,195 sessions / 199,509 messages / 253,956 chunks 的 bge 向量 | Apple MPS fp16,约 35 分钟,零货币成本 |
| 查询 · API(Reader) | prompt 总 2,968,460(**均 5,937/题**,最大 6,216);completion 总 32,833(均 66) | **查询总量均 6,003/题,门限 9,190 内**,唯一 API 调用点 |
| 评测 · API(Judge) | 105,237 | 评测自身开销,不计入查询成本 |

### 1.3 证据召回(n=470,弃答题按官方协议剔除)

- strict session recall:**88.09%**(gold session 全部进入 Reader 证据)
- fractional session recall:**90.67%**

### 1.4 对题目三项指标

| 题目指标 | 参照(RecMem 论文 Table 2,GPT-4.1-mini) | RUCmem v1 | 判定 |
|---|---|---|---|
| 构建 token 降 ≥50% | SOTA MemoryOS 669.2K | **0(API 口径,-100%)** | ✅ |
| 查询 token 不增加 | MemoryOS 9.19K / RecMem 5.89K | **6.00K** | ✅(< MemoryOS;≈ RecMem) |
| 精度 +20%(74.4→89.3) | MemoryOS 74.4(基线最高) | **75.80** | 超全部公开基线,未达 89.3(见 §3) |

## 2. 消融实验(产物已清理,结论存档)

| 配置 | 总精度 | strict recall | 查询 token 均值 |
|---|---:|---:|---:|
| **v1:候选池 50/50/60,重排留 48,B=6K(冻结)** | **75.80%** | 88.09% | 6,003 |
| v2:池 ×2,B=8K | 74.80% | 91.49% | 8,082 |
| v3:池 ×2,B=6K | 73.40% | 87.45% | 6,090 |

**结论:**

1. 召回已不是瓶颈:v2 有 91.5% 的题 gold session 全部在证据内,精度反而更低——
   多喂 2K token/题 的额外证据对 temporal(-4)与 knowledge-update(-2)构成干扰。
2. 深池伤排序:池加倍、预算不变(v3)时,重排器从深池捞起的"似相关"候选把
   gold 证据挤出预算,recall 反降(88.1→87.5),精度掉 2.4 个点。
   **当前精度上限卡在 bge-reranker-v2-m3 的深池排序精度,不在召回量与预算。**
3. v1 为最优冻结配置;数量类旋钮(池、预算)已无收益。

## 3. 横向对比与差距分析

| 系统(同数据集,GPT-4.1-mini Reader) | 总精度 | 构建 API token | 查询 token/题 |
|---|---:|---:|---:|
| Full Context(RecMem 复现) | 66.2 | 0 | 112.25K |
| Naive RAG | 67.0 | 0 | 11.93K |
| Mem0 | 71.2 | 1,626.5K | 2.0K |
| A-Mem | 71.6 | 1,264.3K | 15.46K |
| MemoryOS | 74.4 | 669.2K | 9.19K |
| **RUCmem v1(本项目)** | **75.8** | **0** | **6.0K** |
| RecMem(出题方,华为云/理论实验室) | 76.8 | 365.5K | 5.89K |
| MemOS-LedgerMem-PG main(本机 Codex 项目) | 78.6 | 0 | ~7.8K |

- RUCmem 超过题目表格全部基线,与 RecMem 差 1 个点(但构建成本为其 0%)。
- 与本机 Codex 项目(78.6%)的差距主要在 multi-session(60.9 vs ~64.7)与
  single-session-user(87.1 vs 95.7);RUCmem 在 preference 上明显更强
  (73.3 vs 50.0),验证了题型路由 prompt 的价值。
- 距 89.3%(74.4×1.2)门槛差 68 题。注意:LongMemEval 原论文 Oracle
  (检索完美)下 GPT-4o 仅 87.0%,89.3 大概率超出 GPT-4.1-mini 量级作答模型
  的天花板,建议与出题方澄清口径(详见设计方案 §7.3)。

## 4. 后续优化方向(按预期性价比)

1. **排序质量**(已确认的瓶颈):embedder 升级 bge-m3 / reranker 换
   Qwen3-Reranker-4B,保持 v1 结构。
2. **multi-session 结构化增强**(133 题、目前 60.9%,最大单块空间):
   跨会话枚举/计数辅助结构。
3. **temporal prompt 强化**(133 题、71.4%):证据内显式日期差计算提示,零成本。
4. **记忆抽取层**(memlayer,代码已就位):接本地小模型(Ollama/vLLM,如
   MemReader-4B)做话题级事实抽取作为第四召回路,构建仍为零 API token。

## 5. 产物清单

| 文件 | 内容 |
|---|---|
| `results/rucmem-v1.predictions.jsonl` | 500 条预测(含每题证据 session、token 数、耗时) |
| `results/rucmem-v1.judgments.jsonl` | 500 条官方 judge 判分 |
| `results/rucmem-v1.run.log` | 运行日志(含最终报告) |
| `results/rucmem-v1.report.txt` | report 命令输出存档 |
