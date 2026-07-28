# feat/entity-link 分支实验记录 + 检索侧瓶颈总诊断(2026-07-28)

## 实验:零 LLM 实体匹配召回路

参照 Mem0 token-efficient 算法的实体通道(其自报 multi-hop +25.2 / multi-session
+17.3 归因于构建侧实体链接层 + 检索侧实体匹配),在零 LLM 约束下实现查询侧版本:
问题实体启发式抽取(大写跨度+引用短语)→ 短语级 FTS 实体路 → 进 RRF。

**结果(60 题配对,基线 v1):+0 / −0,证据与 v1 在 58/60 题上完全一致。**

归因:实体路候选被 R3 BM25 完全覆盖——`websearch_to_tsquery(问题全文)` 本就
包含问题中的实体词,专门的实体路没有引入任何新信号。**Mem0 实体层的增益来自
构建侧**:对抽取后的记忆做实体分析并嵌入(变体模糊匹配、跨会话链接),这需要
记忆层基底;查询侧精确匹配版本是 BM25 的子集,已被证伪。

## 总诊断:检索侧还剩多少油水?

对 60 题 dev-gate 中 v1 答错的 14 题做证据审计:

| 类别 | 题数 | 含义 |
|---|---:|---|
| gold 证据**已全部**在 Reader 上下文 | **9** | 检索侧任何改进都无法修复,错在 Reader |
| gold 部分在 / 全缺 | 4 + 1 | 全部是 multi-session 计数/聚合题 |

结合连续三个分支实验(memlayer +1、UGR ±0、entity ±0),结论:

1. **本架构在该 dev set 上的检索侧微优化已饱和**(召回 87-88%,证据与 v1
   高度重合);
2. 剩余错误二分:
   - **Reader 侧(9 题)**:偏好推荐 3、时间天数计算 2、知识更新取值 2、其他 2
     ——需要作答侧手段(日期差计算提示、更新链呈现、偏好约束强化);
   - **枚举覆盖(5 题)**:全部是"多少件/几次/共花多少"类,计数要求实例
     100% 召回,fractional recall 90% 意味着平均漏 1-2 个实例即错。
     注:memlayer 实验唯一修复的 multi-session 题(3a704032 数植物)正是此类
     ——**记忆层的跨会话聚合是目前唯一验证有效的枚举手段**。

## 建议的后续优先级

1. **Reader 侧题型强化**(9 题空间,零构建/检索改动):temporal 显式日期差
   计算提示、knowledge-update 新旧值对呈现、preference 约束复述;
2. **枚举专用策略**(5 题空间):计数类问题路由到"穷举模式"——按题目名词的
   全会话扫描 + memlayer 记忆聚合(两者在 60 题上各自已有正向证据);
3. 实体层若要重做,必须建在 memlayer 记忆基底上(Mem0 原始形态),属于
   记忆层路线的延伸而非独立捷径。

## 复现

```bash
git checkout feat/entity-link
HF_HUB_OFFLINE=1 bash # 三路+实体路,60 题:
for t in <6 types>; do python -m rucmem.cli run --run-id ent60 --limit 10 --qtypes $t; done
python -m rucmem.cli judge --run-id ent60 && python -m rucmem.cli report --run-id ent60
```
