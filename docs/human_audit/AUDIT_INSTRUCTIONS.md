# 双盲人工可读性与 SOC 实用性评审说明（Reviewer 4 #17）

本评审套件用于对网络入侵检测符号产物进行**严格双盲人工评估**（共 38 条：UNSW-NB15 19 条 + CICIDS2017 19 条）。所有方法名称均已剥离并随机打乱，答案映射仅保存在独立的 `human_audit_answer_key.json` 中（评审期间请勿查看）。

## 一、推荐评审流程（约 10–15 分钟 / 人）

邀请 **2 位独立评审员**（具备网络协议/网络安全或 SOC 背景），互不交流、各自独立完成以下任选一种方式：

### 方式 1（最省事，推荐）：使用离线网页打分表
1. 将 `docs/human_audit/blind_audit_form.html` 发给两位评审员（单文件，双击用 Chrome/Edge/Safari 即可离线打开，无需联网或安装环境）。
2. 评审员 1 在右上角选 **Rater 1**，评审员 2 选 **Rater 2**。
3. 逐条点击 1–5 分（每条 3 个维度，自动保存本地进度），全部 38 条完成后点击右上角 **「导出 CSV 文件」**（分别得到 `rater1_scores.csv` 和 `rater2_scores.csv`）或 **「复制 CSV 结果」**发回汇总。

### 方式 2：使用 Excel / WPS 表格
1. 将 `docs/human_audit/rater1_blind_sheet.csv` 发给评审员 1，将 `docs/human_audit/rater2_blind_sheet.csv` 发给评审员 2（已带 UTF-8 BOM，Excel/WPS 可直接打开无乱码）。
2. 在各自的三列打分列中填入整数 `1`–`5`，保存发回即可。

## 二、评分维度与 1–5 分锚点标准

| 维度 | 1 分（很差） | 3 分（一般） | 5 分（优秀） |
| :--- | :--- | :--- | :--- |
| **1. 可读性 (Readability)** | 冗长、多分支嵌套难追踪，或难以快速理解条件逻辑 | 结构尚清楚，但需要反复对照字段或理清多层分支 | 条件简洁明了、一眼看懂触发逻辑，无明显冗余 |
| **2. 协议合理性 (Protocol Plausibility)** | 条件违背网络协议常识，或仅是脆弱的数值巧合切分 | 大体合理但缺少方向对称性/时序解释，或逻辑较片面 | 清晰刻画真实网络行为机理（收发包/字节非对称、TTL 路径差、握手/包间隔抖动等） |
| **3. SOC 可操作性 (SOC Actionability)** | 无法直接转化为 SIEM/告警核验逻辑，误报风险不可控 | 可作辅助参考，但需安全分析师大幅改写后才能落地 | 可直接用于 Tier-1 SOC 告警核验、工单解释或规则调优 |

## 三、数据回填与自动统计

收集齐 `rater1_scores.csv` 与 `rater2_scores.csv` 后，运行：

```bash
python3 scripts/merge_and_score_human_audit.py \
  --rater1 path/to/rater1_scores.csv \
  --rater2 path/to/rater2_scores.csv \
  --write-back
```

脚本将自动：
1. 校验 38 条记录在两位评审员下均完整且位于 `[1, 5]` 区间；
2. 将真实评分写回 `results/vleg_cr_v2_a800/{unsw28,cicids2017}_binary_qwen2.5_32b-instruct/human_audit_blind.csv`；
3. 计算 **UNSW-NB15、CICIDS2017 及 38 条总计**的各方法均值 ± 标准差、Quadratic Weighted Cohen's $\kappa$、精确/±1 一致率及 Mann–Whitney U 检验结果，并输出可直接填入论文 `main.tex` 第 4.7 节的 LaTeX 表格。
