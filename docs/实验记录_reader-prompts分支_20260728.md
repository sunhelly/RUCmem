# feat/reader-prompts 分支实验记录 — Reader 侧题型强化(2026-07-28)

## 背景

entity-link 分支的总诊断显示:60 题 dev-gate 中 v1 答错的 14 题里,9 题的 gold
证据已全部在上下文中——错在 Reader 作答,不在检索。本分支用纯 prompt 工程攻这块
最大的错误池(零构建/检索/token 改动)。

## 消融链条(60 题配对,基线 v1 = 46/60)

| 版本 | 改动 | 结果 | 结论 |
|---|---|---|---|
| r1 | 四个题型 hint 全改 + 系统 prompt 放宽("允许先推演") | 46(+3/−3) | 目标处生效(preference +2、ku +1),但 temporal −2、multi-session −1 |
| r2 | 回退 temporal/multi-session hint,保留系统改动 | 46(+2/−2) | 丢分依旧 → 元凶是**系统级"先推演"改动**,不是题型 hint |
| **r3** | **只改 preference + knowledge-update 两个 hint,其余与 v1 逐字一致** | **48(+2/−0)** | 干净净收益,零回归 |

两个生效的 hint:
- **preference**:先用一句话复述用户的相关偏好/约束,再作答且必须显式引用;
  泛化回答视为错误(对应失误模式:给出与用户画像无关的通用推荐);
- **knowledge-update**:先列出事实的各版本及日期,再判断问题问的是"最新值"
  还是"某个时点的旧值"(对应失误模式:一律取最新,答错"当初批了多少"类问题)。

方法论教训:**系统级 prompt 改动是全题型耦合的,收益必须逐题型配对验证**;
"允许模型先推演"这类看似无害的放宽,在 temporal/multi-session 上稳定引起回归。

## 500 题全量验证(run-id rucmem-reader3-500)

| 指标 | v1 冻结 | r3 | Δ |
|---|---:|---:|---|
| **总精度** | 379/500 = 75.80% | **384/500 = 76.80%** | **+5(+11/−6)** |
| single-session-preference | 73.33% | **80.00%** | +2 题 |
| knowledge-update | 83.33% | **84.62%** | +1 题 |
| temporal-reasoning | 71.43% | 72.18% | +1 题 |
| multi-session | 60.90% | 61.65% | +1 题 |
| 查询 token/题 | 6,003 | 6,012 | 持平 |
| 构建 API token | 0 | 0 | — |
| strict / fractional recall | 88.09 / 90.67 | 88.09 / 90.67 | 完全一致(纯 Reader 侧改动) |

**76.80% 追平出题方 RecMem 论文方法(76.8,GPT-4.1-mini 同口径),
且构建 token 0 vs 365.5K、查询 6.01K vs 5.89K。**

60 题上的 +2/−0 在 500 题上放大为 +11/−6:目标题型(preference/ku)贡献 +5/−2,
非目标题型意外净 +3/−4≈0(prompt 变化引起的边际扰动)。60 题选型 → 500 题验证
的两段式流程有效控制了过拟合。

## 建议

r3 相对 v1 严格占优(同 token、+1.0pp、检索零改动),建议合并回 main 作为新冻结版
v1.1(384/500 = 76.80%)。合并影响:README/PPT/结果文档的引用数字需同步更新;
既有各分支实验记录中"基线 v1 = 379"的口径保持不变(历史对比仍有效)。

## 复现

```bash
git checkout feat/reader-prompts   # 仅 rucmem/prompts.py 与 main 有差异(两个题型 hint)
HF_HUB_OFFLINE=1 python -m rucmem.cli run --run-id r3-500
python -m rucmem.cli judge --run-id r3-500 && python -m rucmem.cli report --run-id r3-500
```
