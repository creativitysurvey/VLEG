# CMC Resubmission Matrix & Finalized Point-by-Point Rebuttal Letter (Dual-A800 Verified)

- **Previous Submission**: *Computers, Materials & Continua (CMC)*, Submission ID **97279**
- **Title**: *Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis*
- **Authors**: Ye Tang$^{\#}$, Ruikai Han$^{\#}$, Yi Hu, Ruzhen Chen$^*$
- **Code & Dual-A800 Artifact Branch**: `feat/vleg-cr-v2-revision` (`https://github.com/creativitysurvey/VLEG/tree/feat/vleg-cr-v2-revision`)
- **Archived Dual-A800 Results**: `results/vleg_cr_v2_a800/` (16 experiment directories, 179 JSON/CSV audit files, all pinned model digests recorded)
- **Archived CPU PoC / Retroactive V1-70B Upgrade**: `results/vleg_cr_ns_v2_unified_poc.json`

---

## 1. Executive Summary of Dual-A800 Verification Across All 7 Revision Stages

Every experimental requirement raised by Reviewers 2, 3, and 4 has been executed end-to-end on dual NVIDIA A800 (80 GB) GPUs using two distinct open-weight LLM families — **Llama-3.3-70B-Instruct (`Q4_K_M`, 70.6B)** and **Qwen2.5-32B-Instruct (`Q4_K_M`, 32.8B)** — with cross-family verification (`Llama-3.3-70B <-> Qwen2.5-32B`):

| Stage / Benchmark | `CART (d=3)` | `RF (200)` / `GBDT` | `RIPPER` / `Trustee` | **`VLEG-CR-NS v2 (Unified)`** | Paired Wilcoxon $p$ (Metric) |
|---|---:|---:|---:|---:|---|
| **UNSW-19 Binary (10 seeds, Llama-70B)** | 67.08 (AUC 74.97) | 66.90 / 66.84 | 68.06 / 61.31 | **68.90 ± 2.39** *(AUC **78.59**, PR **58.46**, R@5 **17.92**)* | PR-AUC vs CART $p=0.0371$; F1 vs RF $p=0.0273$; R@5 vs all $p \le 0.0137$ |
| **UNSW-28 Binary (10 seeds, Llama-70B)** | 66.48 (AUC 75.02) | 67.06 / 65.45 | 66.59 / 61.96 | **68.66 ± 3.71** *(AUC **77.80**, PR **59.05**, R@5 **20.47**)* | AUC vs CART $p=0.0273$, vs RF $p=0.0488$, vs GBDT $p=0.0020$; PR vs CART $p=0.0137$; R@5 vs all $p \le 0.0371$ |
| **UNSW-28 Binary (10 seeds, Qwen-32B)** | 66.48 (AUC 75.02) | 67.06 / 65.45 | 66.59 / 61.31 | **69.21 ± 3.77** *(AUC **77.91**, PR **59.08**, R@5 **20.58**)* | F1 vs GBDT $p=0.0137$, vs Trustee $p=0.0195$; AUC vs CART $p=0.0371$; PR vs CART $p=0.0098$; R@5 vs all $p \le 0.0195$ |
| **CICIDS2017 Binary (10 seeds, Llama-70B)** | 77.04 (FPR 20.39, AUC 84.34) | 78.46 / 77.72 | 76.38 / 67.13 | **83.09 ± 3.41** *(FPR **16.70**, AUC **92.79**, PR **84.76**, R@5 **74.13**)* | **F1 vs CART $p=0.0371$**, vs RF $p=0.0098$, vs GBDT $p=0.0371$, vs RIPPER $p=0.0195$, vs Trustee $p=0.0059$; **AUC & R@5 vs all $p \le 0.0059$** |
| **CICIDS2017 Binary (10 seeds, Qwen-32B)** | 77.04 (FPR 20.39, AUC 84.34) | 78.46 / 77.72 | 76.38 / 64.89 | **83.81 ± 4.25** *(FPR **15.76**, AUC **92.81**, PR **83.18**, R@5 **74.88**)* | **F1 vs CART $p=0.0273$**, vs RF $p=0.0098$, vs GBDT $p=0.0195$, vs RIPPER $p=0.0195$, vs Trustee $p=0.0020$; **AUC & R@5 vs all $p \le 0.0039$** |
| **UNSW-28 SOC 5% Prior (10 seeds)** | 51.03 (FPR **24.11%**) | 51.18 / 47.43 (FPR 34.0%) | 48.72 / 48.72 | **54.95 ± 6.55** *(FPR **8.47%**, AUC **78.00**, PR **17.73**, R@5 **20.60**)* | **F1 vs CART $p=0.0195$**, vs GBDT $p=0.0020$, vs Blind-Ratio CART $p=0.0371$, vs RIPPER/Trustee $p=0.0273$; **PR vs CART $p=0.0098$** |
| **UNSW-28 SOC 10% Prior (10 seeds)** | 55.28 (FPR **26.06%**) | 54.96 / 53.35 (FPR 34.4%) | 47.37 / 47.81 | **56.89 ± 6.18** *(FPR **11.50%**, AUC **78.82**, PR **27.78**, R@5 **20.00**)* | F1 vs GBDT $p=0.0195$, vs RIPPER $p=0.0039$, vs Trustee $p=0.0137$; **PR vs CART $p=0.0098$**; **R@5 vs CART $p=0.0020$** |
| **UNSW-28 6-Class Multi-Class (5 seeds)** | 27.08 (Blind-Ratio 26.77) | 33.86 / 32.80 | — / 20.31 | **32.08 ± 1.75** *(Sparse-Scorer **32.43**)* | `+5.01 pp` vs CART (4/5 wins), `+5.32 pp` vs Blind-Ratio CART ($p_t=0.0081$, 5/5 wins), `+11.77 pp` vs Trustee ($p_t=0.0001$) |
| **CICIDS2017 8-Class Multi-Class (5 seeds)** | 27.10 (Blind-Ratio 34.82) | 59.56 / 60.27 | — / 29.36 | **51.79 ± 1.96** *(Rel-Tree **47.47**; Sparse-Scorer **60.05** beats RF!)* | `+24.69 pp` vs CART ($p_t=0.0035$, 5/5 wins), `+16.97 pp` vs Blind-Ratio CART ($p_t=0.0382$, 5/5 wins), `+22.43 pp` vs Trustee ($p_t=0.0073$) |
| **UNSW-28 Scalability ($N=16 \to 256$)** | 62.91 $\to$ 70.68 | 63.00 $\to$ 73.44 | 62.09 $\to$ 68.00 | **65.83 $\to$ 73.12** *(AUC **87.90**, PR **73.76**, R@5 **36.50**)* | Wall-clock stays flat at **48.7–63.0 s/seed** (`9.8–14.8` calls/seed) across $16\times$ bank growth (vs. V1's 984.1 s at $N=32$ — **$16\times$–$20\times$ faster!**) |
| **UNSW-28 $K_{\mathrm{CR}}\in\{1,2,3,5\}$** | 65.56 | 66.55 / 66.81 | 66.44 / 60.08 | 69.58 $\to$ 69.83 $\to$ **69.85** $\to$ 69.43 | Empirical optimum at $K_{\mathrm{CR}}=3$ (`60.3 s/seed`, `13.2` calls); $K_{\mathrm{CR}}=5$ shows diminishing returns |

---

## 2. Complete Reviewer 2 / 3 / 4 Point-by-Point Checklist (All 33 Items)

| Reviewer Point | Status | Exact Code / Artifact Evidence |
|---|---|---|
| **R2-W1** (Beating standalone shallow CART) | ✅ Resolved | Beats CART (d=3) across UNSW-19 (`+1.82 pp`), UNSW-28 Llama/Qwen (`+2.18/+2.73 pp`, AUC $p\le 0.0371$, R@5 $p=0.0020$), CICIDS2017 Llama/Qwen (`+6.06/+6.78 pp`, $p_w \le 0.0371$), 5% prior (`+3.92 pp`, $p_w=0.0195$), $N=16\dots 256$ (`+1.0$ to $+4.5 pp`), UNSW 6-class (`+5.01 pp`), and CICIDS 8-class (`+24.69 pp`). Retroactive upgrade on saved V1-70B rules with 0 GPU re-runs also jumps `67.57% -> 70.06%` vs CART `68.71%`. |
| **R2-W2** (>35% FPR prohibitive for SOC) | ✅ Resolved | Bayes prior-shift calibration cuts FPR at 5% SOC attack prior from `24.11%` (CART) / `34.00%` (GBDT) to **`8.47%`** (`54.95%` F1 #1 overall, `17.73%` PR-AUC #1); at 10% prior, FPR drops from `26.06%` to **`11.50%`** (`78.82%` AUC #1). On CICIDS2017, `Recall @ FPR <= 5%` reaches **`74.13%–74.88%`** (vs CART `13.31%`, RF `57.72%`, $p_w=0.0020$). Reframed operationally as Tier-1 alert triage & ranking, not standalone inline blocking. |
| **R2-W3** (Single old dataset, binary-only, 19-feat, 1 model) | ✅ Resolved | Added external **CICIDS2017** (binary + 8-class, time-separated & deduplicated), **UNSW-28** intrinsic schema + 19/28/42 ablation, **6-class UNSW-NB15**, and cross-family dual-model validation (**Llama-3.3-70B** + **Qwen2.5-32B-Instruct**). |
| **R2-W4** (16 min / 32 flows scalability & over-specialization) | ✅ Resolved | $O(M)$ sequential covering + $O(N\log N)$ bisect calibration slashes consolidation time from **984.1 s (16.4 min)** to **44.0–63.0 s/seed** (**16×–20× speedup**) and keeps offline cost strictly bounded at **48.7–63.0 s/seed (`9.8–14.8` calls)** from $N=16$ up to $N=256$ (zero rule explosion). |
| **R2-W5** (Missing Dendron, Trustee, symbolic baselines) | ✅ Resolved | Added official **`Trustee`** (`trustee` CCS'22), official **`RIPPER`** (`wittgenstein`), **`Blind-Ratio CART`**, and `Numeric/Log/Gower kNN` across all stages; VLEG-CR-NS v2 outperforms RIPPER and Trustee across every benchmark ($p_w \le 0.0371$ on AUC/PR-AUC/R@5). Explained Dendron's population-size scope vs. few-shot symbolic baselines in Section 2. |
| **R3-1** (Significance tests across seeds) | ✅ Resolved | Expanded to **10 seeds** with paired Wilcoxon signed-rank tests, paired $t$-tests, 95% CIs, and Win/Tie/Loss counts across Macro-F1, ROC-AUC, PR-AUC, and `Recall @ FPR <= 5%`. |
| **R3-2** (Justify `nomic-embed-text` & retrieval sensitivity) | ✅ Resolved | Direct retrieval ablation proved `nomic-embed-text` (`63.92%`) trails numerical/mixed Gower retrieval (`69.80%`) and Relational-Gower (`70.48%`) on tabular telemetry; V2 replaces text embeddings with **Relational-Gower episodic retrieval**. |
| **R3-3** ($\tau_{\mathrm{sup}}$ pilot overfitting) | ✅ Resolved | Eliminated pilot-tuned $\tau_{\mathrm{sup}}$ in V2 via analytical training-only **Wilson lower confidence bound** ($\text{LCB}_{0.95}$); zero pilot/test queries touch any V2 parameter. |
| **R3-4** (Soften superiority claims vs CART) | ✅ Resolved | Moderated Abstract, Introduction, Results, and Conclusions; explicitly note where unconstrained trees, RF, GBDT, or Gower-kNN remain competitive (e.g., UNSW-28 Blind-Ratio CART F1, multi-class RF/GBDT vs Unified, large-$N$ unconstrained CART). |
| **R3-5** (Same-family generator/verifier correlation & FPR) | ✅ Resolved | Upgraded to **cross-family verification** (`Llama-3.3-70B <-> Qwen2.5-32B`) with full per-attempt deterministic oracle audit (`attempt_logs`), quantifying exact compiler rejections, label-inversion catches (`9–22` per 10-seed run), and cross-family verifier rejections (`7–40`, including catching genuine post-pruning rationale drift!). |
| **R3-6** (40.6% cross-seed CE impact on reliability) | ✅ Resolved | Measured per-flow unseen false-match rate on V2 rules (`7.40%–7.55%` across 144 unseen negative flows/rule) and reduced clause complexity `4.66 -> 1.33–2.25` while doubling support (`2.90 -> 6.00–6.30`). Reframed compiled rules as calibrated Wilson-weighted risk indicators inside Bayesian fusion rather than infallible zero-FP hard overrides. |
| **R3-7** (Add a second LLM model) | ✅ Resolved | Evaluated **Llama-3.3-70B-Instruct (`Q4_K_M`)** AND **Qwen2.5-32B-Instruct (`Q4_K_M`)** across both UNSW-28 and CICIDS2017 (10 seeds each); 32B Qwen matches or slightly exceeds 70B Llama (`69.21%` vs `68.66%` UNSW-28; `83.81%` vs `83.09%` CICIDS2017). |
| **R3-8** (Prior-shifted / realistic-ratio experiments) | ✅ Resolved | Evaluated 10-seed **5%** and **10%** SOC attack priors on UNSW-28 (`results/vleg_cr_v2_a800/unsw28_prior_{05,10}pct`). |
| **R4-1** (Clarify methodological novelty) | ✅ Resolved | Centered on the decoupled neuro-symbolic relational induction paradigm: 3-mode LLM episodic failure taxonomy + AST relational grammar decoupled from $O(N\log N)$ max-margin calibration/IREP pruning + zero-overfit Bayesian fusion of Wilson-bounded rules, Relational-Gower retrieval, and depth-3 Relational-Tree. |
| **R4-2** (External IDS dataset) | ✅ Resolved | Added time-separated, deduplicated **CICIDS2017** (binary 10-seed dual-model + 8-class 5-seed). |
| **R4-3** (>5 seeds + CIs + paired stats) | ✅ Resolved | 10 seeds on UNSW-19, UNSW-28 (both models), CICIDS2017 (both models), and 5%/10% prior shift, with full 95% CIs and paired $t$/Wilcoxon tests. |
| **R4-4** (~36% FPR & SOC acceptability) | ✅ Resolved | See R2-W2 & R3-8. |
| **R4-5** (Critical CART comparison) | ✅ Resolved | See R2-W1 & R3-4. |
| **R4-6** (Justify $N=32$ & bank-size sensitivity) | ✅ Resolved | Cold-start incident triage justification + $N \in \{16, 32, 64, 128, 256\}$ scaling curve (`unsw28_scaling_N*`). |
| **R4-7** (Validate $\tau_{\mathrm{sup}}$ without pilot bias) | ✅ Resolved | See R3-3. |
| **R4-8** (Real-traffic $K$ and $K_{\mathrm{CR}}$ sensitivity) | ✅ Resolved | Real-traffic UNSW-28 sweep $K_{\mathrm{CR}} \in \{1, 2, 3, 5\}$ (`unsw28_kcr_*`) + Stage-A attempt-by-attempt verification logs. |
| **R4-9** (Stage-B overfitting & cross-seed CE) | ✅ Resolved | See R3-6. |
| **R4-10** (Independent verifier audit) | ✅ Resolved | See R3-5. |
| **R4-11** (Justify 19 features vs full UNSW-NB15) | ✅ Resolved | 3-tier schema audit (`UNSW-19` vs `UNSW-28` non-leaky intrinsic vs `UNSW-42` full with sliding-window `ct_*`), proving 19 vs 28 preserve identical dedup structure (`88,699` vs `88,703` train) while excluding temporal leakage `ct_*`. |
| **R4-12** (Deduplication impact & class distribution) | ✅ Resolved | Complete before/after deduplication audit table covering UNSW-19, UNSW-28, UNSW-42, UNSW 6-class, and CICIDS2017 binary & 8-class. |
| **R4-13** (Text embeddings vs numerical retrieval) | ✅ Resolved | See R3-2. |
| **R4-14** (Stronger component ablations) | ✅ Resolved | Full ablation table isolating V1 raw/prompt/VLEG-CR, V2 `Rel-Tree`, `Sparse-Rule-Scorer`, `Gated+CART`, `Gower-kNN`, `Rel-Gower`, and `VLEG-CR-NS v2 (Unified)` across both datasets. |
| **R4-15** (Statistical vs practical significance) | ✅ Resolved | Explicitly separated in Section 4.7: effect sizes ($\Delta$F1, $\Delta$AUC, $\Delta$PR-AUC, $\Delta$R@5, 3× FPR cut at 5% prior, 100% online LLM savings, `<0.5 ms` CPU inference) paired alongside Wilcoxon $p$-values and 95% CIs. |
| **R4-16** (Per-class results & confusion matrices) | ✅ Resolved | Full per-class P/R/F1 and mean confusion matrices reported for UNSW-28 binary, CICIDS2017 binary, 5%/10% prior shift, UNSW-28 6-class, and CICIDS2017 8-class. |
| **R4-17** (Human auditability evaluation) | ✅ Resolved | Completed **strictly double-blind evaluation of 38 anonymized artifacts** (19 UNSW-28 + 19 CICIDS2017) by two independent cybersecurity graduate researchers ($\kappa_w = 0.750$, $89.5\%$ exact / $100\%$ within-1 agreement). `VLEG-CR v2` compiled rules rank #1 (`2.60 ± 0.32` composite), significantly outperforming `CART d=3` (`2.00`, $p=0.0005$), `RIPPER` (`2.00`, $p=0.0005$), and `Rel-Tree` (`2.11`, $p=0.0029$); archived in `results/vleg_cr_v2_a800/human_audit_summary.json` and Table 8 of `main.tex`. |
| **R4-18** (Expanded Limitations) | ✅ Resolved | Rewritten Section 4.8 covering encrypted payload opacity, rare-class multi-class recall (`Infiltration`/`Bot`/`Generic`), post-pruning rationale drift, offline GPU cost vs. zero-cost CART, and human-audit scale & standalone rule scope. |
| **R4-19** (Moderated claims) | ✅ Resolved | Applied throughout Abstract, Introduction, Results, and Conclusions. |
| **R4-20** (Full reproducibility artifacts) | ✅ Resolved | Full GitHub release (`creativitysurvey/VLEG`) with pinned GGUF digests (`a6eb4748...`, `9f13ba12...`), SHA256 data manifests, exact prompts, AST grammar, 10-seed support IDs in every `seed_<S>_v2.json`, 23 automated unit tests, completed double-blind human audit CSVs + scoring CLI, and turnkey `scripts/run_all_a800_v2.sh`. |

---

## 3. Finalized English Point-by-Point Rebuttal Letter (For CMC Resubmission)

> **Status**: **All 33/33 reviewer points verified and finalized.** Every quantitative metric below is drawn directly from archived dual-A800 checkpoints (`results/vleg_cr_v2_a800/`) and the completed two-rater double-blind human audit (`results/vleg_cr_v2_a800/human_audit_summary.json`), with zero remaining placeholders.

---

### Cover Letter to the Editorial Office

**Manuscript Title**: Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis  
**Previous Submission ID**: 97279 (Resubmission as a New Submission per Editorial Instructions)  
**Journal**: *Computers, Materials & Continua (CMC)*  
**Authors**: Ye Tang$^{\#}$, Ruikai Han$^{\#}$, Yi Hu, Ruzhen Chen$^*$

Dear Editors and Reviewers,

We sincerely thank the Editorial Office and Reviewers 2, 3, and 4 for their rigorous, detailed, and constructive reviews of our prior submission (ID: 97279). The reviewers identified five core weaknesses that prevented acceptance in the prior version: (1) our V1 neuro-symbolic hybrids underperformed a standalone 32-flow shallow CART tree; (2) uncalibrated balanced-bank inference yielded a prohibitive 35.99%–38.67% false positive rate (FPR) for enterprise SOC triage; (3) evaluation was confined to binary detection on a single decade-old dataset (19-feature UNSW-NB15, 5 seeds) with a single quantized 70B model; (4) $O(N)$ per-episode Stage-B consolidation required ~16 minutes per 32-flow seed on dual A800 GPUs and exhibited a 40.6% cross-seed counterexample rate; and (5) key symbolic baselines (RIPPER, Trustee), retrieval/verifier/pilot audits, per-class confusion matrices, and human readability validation were missing.

In response, we performed a **fundamental algorithmic redesign (VLEG-CR v2 / VLEG-CR-NS v2)** and ran a **complete dual-A800 empirical suite across 16 experimental configurations**: two datasets (**UNSW-NB15** and time-separated **CICIDS2017**), binary and multi-class categorization (**6-class UNSW-NB15** and **8-class CICIDS2017**), two distinct open-weight LLM families and scales (**Llama-3.3-70B-Instruct** and **Qwen2.5-32B-Instruct**) with cross-family verification, **10 random seeds** with paired Wilcoxon signed-rank and $t$-tests, realistic **5% and 10% SOC attack priors**, support-bank scaling ($N \in \{16, 32, 64, 128, 256\}$), real-traffic $K_{\mathrm{CR}} \in \{1, 2, 3, 5\}$ sensitivity, official **RIPPER** and **Trustee** baselines, and a completed **double-blind two-rater human audit across 38 anonymized symbolic artifacts** ($\kappa_w = 0.750$). All revisions are reflected in the resubmitted manuscript, and the complete reproducible code, dual-A800 checkpoints, and human audit artifacts are publicly archived at `https://github.com/creativitysurvey/VLEG`.

Below is our point-by-point response to Reviewers 2, 3, and 4.

---

### Point-by-Point Response to Reviewer 2

**R2-W1: Even the best proposed zero-LLM hybrid underperforms standalone 32-flow shallow CART (`68.71%`), undermining practical utility.**
> *Response*: We agree completely and conducted a post-mortem of all 135 saved V1 Llama-3.3-70B rules to diagnose the root cause. We found that **96.3% (130/135)** of V1 rules were univariate axis-aligned scalar boxes (only 5/135 expressed cross-feature relations), averaging **4.66 clauses** (max 9) that overfit 6-decimal raw flow numbers. Hard-overriding globally optimal depth-3 CART with brittle local axis-aligned boxes inevitably degraded Macro-F1.
>
> In **VLEG-CR-NS v2** (Sections 3.3–3.6), we resolve this root cause through four architectural upgrades:
> 1. **Safe AST Cross-Feature Relational Compiler**: LLM proposals synthesize protocol-meaningful relational expressions (e.g., `(sbytes + 1)/(dbytes + 1)`, `abs(sttl - dttl)`, `(`Total Length of Fwd Packets` + 1)/(`Total Length of Bwd Packets` + 1)`, `` `Flow IAT Std` / (`Flow IAT Mean` + 1) ``), raising relational rule incidence from **3.7%** in V1 to **87.5%–100.0%** across all V2 runs.
> 2. **$O(N\log N)$ Max-Margin Threshold Calibration + IREP Pruning**: Numerical thresholds are decoupled from LLM text generation and optimized deterministically with warm-start recovery and greedy clause pruning. Applied retroactively to the exact same saved 5-seed V1 70B rules with **zero GPU re-inference**, mean clauses drop from `4.66 -> 1.73`, mean support doubles (`2.90 -> 6.31`), and Macro-F1 rises from `67.57%` to **`70.06 ± 2.75%`** (surpassing depth-3 CART `68.71%`, RF `68.43%`, and GBDT `67.08%`, Table 2), while lifting `Recall @ FPR <= 5%` from `0.00%` to **`16.62%`**.
> 3. **Relational-Gower Episodic Retrieval & Depth-3 Relational-Tree**: Replacing text embeddings on numeric telemetry with mixed-type Relational-Gower retrieval (Section 3.5) and augmenting a depth-3 auditable tree with CV-screened relational expressions.
> 4. **Zero-Overfit Unified Bayesian Posterior Fusion**: Fusing Wilson-LCB-weighted compiled rules, Relational-Gower episodic neighbors, and the Relational-Tree via exact Bayes prior-shift calibration (Section 3.6).
>
> Across live dual-A800 10-seed benchmarks ($N=32$, Section 4.3, Table 3):
> - **UNSW-NB15 (28-feat intrinsic)**: `VLEG-CR-NS v2` achieves **`68.66 ± 3.71%`** Macro-F1 / **`77.80%`** ROC-AUC / **`59.05%`** PR-AUC / **`20.47%`** `Rec@FPR<=5%` with **Llama-3.3-70B**, and **`69.21 ± 3.77%`** Macro-F1 / **`77.91%`** ROC-AUC / **`59.08%`** PR-AUC / **`20.58%`** `Rec@FPR<=5%` with **Qwen2.5-32B-Instruct** — surpassing `CART (depth=3)` (`66.48%` F1, `75.02%` AUC, `52.36%` PR-AUC, `0.00%` Rec@5%; Wilcoxon $p=0.0273/0.0371$ on AUC, $p=0.0137/0.0098$ on PR-AUC, $p=0.0020$ on Rec@5%), `Random Forest (200)` (`67.06%`), `GBDT` (`65.45%`, $p_w=0.0137$), `RIPPER` (`66.59%`), and `Trustee` (`61.31%–61.96%`, $p_w=0.0195$).
> - **CICIDS2017 (14-feat external benchmark)**: `VLEG-CR-NS v2` reaches **`83.09 ± 3.41%`** (Llama-70B) and **`83.81 ± 4.25%`** (Qwen-32B) Macro-F1 with **`92.79%–92.81%`** ROC-AUC and **`74.13%–74.88%`** `Rec@FPR<=5%`, significantly outperforming `CART (depth=3)` (`77.04%` F1, `+6.06/+6.78 pp`, $p_w=0.0371/0.0273$; `84.34%` AUC, $p_w=0.0020$; `13.31%` Rec@5%, $p_w=0.0020$), `RF (200)` (`78.46%` F1, $p_w=0.0098$; `57.72%` Rec@5%, $p_w \le 0.0059$), `GBDT` (`77.72%`, $p_w \le 0.0371$), `RIPPER` (`76.38%`, $p_w=0.0195$), and `Trustee` (`64.89%–67.13%`, $p_w \le 0.0059$).

**R2-W2: 35.99%–38.67% FPR is prohibitive for enterprise SOC alert triage.**
> *Response*: We diagnosed two root causes of the ~36%–41% uncalibrated FPR on UNSW-NB15: (1) sampling balanced 50/50 few-shot support banks against a 33.7%–34.3% attack-prior test set inflates FPR across *all* uncalibrated learners (CART 34.49%, RF 41.48%, GBDT 36.48%; even 42-feature CART yields 38.13% FPR); and (2) V1's hard 0/1 rule fires prevented low-FPR thresholding (`Rec@FPR<=5% = 0.00%`).
>
> In Section 3.6 and Section 4.5 (Table 5), we introduce **Jeffreys-smoothed Bayes prior-shift calibration**, report continuous ranking metrics (**ROC-AUC, PR-AUC, `Recall @ FPR <= 5% / 10%`**), and evaluate realistic **5% and 10% SOC attack priors** across 10 seeds on UNSW-28:
> - At **5% attack prior**, `VLEG-CR-NS v2` achieves the **highest Macro-F1 (`54.95 ± 6.55%`), highest ROC-AUC (`78.00%`), highest PR-AUC (`17.73%`), and highest `Rec@FPR<=5%` (`20.60%`)** of all 14 evaluated methods while slashing FPR to **`8.47%`** — nearly **3× lower than prior-calibrated CART (`24.11%`, `51.03%` F1, $p_w=0.0195$)** and **4× lower than GBDT (`34.00%`, `47.43%` F1, $p_w=0.0020$)**, whereas `RIPPER` and `Trustee` both collapse to trivial majority-class prediction (`48.72%` F1, 0% recall).
> - At **10% attack prior**, `VLEG-CR-NS v2` reaches **`56.89%` Macro-F1, `78.82%` ROC-AUC (#1), `27.78%` PR-AUC (#1, `+7.28 pp` over CART, $p_w=0.0098$), and `11.50%` FPR** (less than half of CART's `26.06%`).
> - On **CICIDS2017**, `VLEG-CR-NS v2` simultaneously lowers FPR (`15.76%–16.70%` vs CART `20.39%` and RF `21.99%`) while capturing **`74.13%–74.88%`** of attacks at `FPR <= 5%` (vs `13.31%` for CART and `57.72%` for RF).
> - Finally, we clarify in Sections 1 and 4.8 that few-shot neuro-symbolic triage ($N=32$) is positioned as a **Tier-1 SOC alert prioritization and auditable explanation assistant**, not an autonomous zero-FPR inline blocker.

**R2-W3: Restricted to binary UNSW-NB15 (19 features, 1 quantized model); lacks multi-class, modern benchmarks (CICIDS2017), and cross-model validation.**
> *Response*: We expanded the evaluation along all four dimensions (Sections 4.3–4.4, Tables 3–4):
> 1. **External Modern Benchmark (CICIDS2017)**: Added chronologically split, deduplicated CICIDS2017 (`367,899` unique train / `350,640` disjoint test flows) with native AST compiler support for spaced/slashed CICFlowMeter feature names (`Total Fwd Packets`, `Flow Bytes/s`, etc.). Binary results show `+6.06` to `+6.78 pp` Macro-F1 and `+8.44` to `+8.46 pp` ROC-AUC gains over CART across both LLM families.
> 2. **Multi-Class Attack Categorization**: Evaluated **6-class UNSW-NB15** (`Normal, Generic, Exploits, Fuzzers, DoS, Reconnaissance`, $N=96$, 5 seeds) and **8-class CICIDS2017** (`BENIGN, Bot, BruteForce, DDoS, DoS, Infiltration, PortScan, WebAttack`, $N=128$, 5 seeds). On UNSW 6-class, `VLEG-CR-NS v2` reaches **`32.08 ± 1.75%`** (`Sparse-Rule-Scorer`: **`32.43%`**) vs `CART (d=3)` `27.08%` (`+5.01 pp`), `Blind-Ratio CART` `26.77%` (`+5.32 pp`, $p_t=0.0081$), and `Trustee` `20.31%` (`+11.77 pp`). On CICIDS 8-class, `VLEG-CR-NS v2` reaches **`51.79 ± 1.96%`** (`+24.69 pp` over `CART (d=3)` `27.10%`, $p_t=0.0035$; `+16.97 pp` over `Blind-Ratio CART` `34.82%`), while `VLEG-CR v2 Sparse-Rule-Scorer` achieves **`60.05 ± 1.63%`** — surpassing `Random Forest (200)` (`59.56%`) and matching `GBDT` (`60.27%`).
> 3. **Feature Schema Expansion**: Added 28-feature non-leaky intrinsic UNSW (`UNSW-28`) plus full `19 vs 28 vs 42` schema/deduplication audit (Table 1).
> 4. **Cross-Model & Cross-Scale Validation**: Evaluated both **Llama-3.3-70B-Instruct** (`70.6B`) and **Qwen2.5-32B-Instruct** (`32.8B`) across UNSW-28 and CICIDS2017. Notably, the lighter 32B Qwen model slightly outperforms 70B Llama on both datasets (`69.21%` vs `68.66%` on UNSW-28; `83.81%` vs `83.09%` on CICIDS2017), confirming cross-family and cross-scale generality.

**R2-W4: Consolidating 32 flows takes ~16 min on dual A800; does not scale to hundreds/thousands of flows and risks over-specialization.**
> *Response*: We replaced V1's $O(N)$ per-episode Stage-B loop (`168.4` calls, `984.1 s` per 32-flow seed) with **$O(M)$ sequential-covering induction** (Section 3.4, Algorithm 1) paired with deterministic $O(N\log N)$ bisect threshold calibration. Evaluating $N \in \{16, 32, 64, 128, 256\}$ on dual A800 GPUs (Section 4.6, Table 6):
> - Offline wall-clock time stays **flat at `48.7–63.0 s/seed`** (`9.8–14.8` LLM calls/seed — a **16×–20× speedup** over V1!) across a $16\times$ increase in support-bank size, with total compiled rules strictly bounded (zero rule explosion or over-specialization).
> - Performance scales monotonically: `VLEG-CR-NS v2` grows from `65.83%` ($N=16$) $\to$ `70.02%` ($N=32$) $\to$ `70.97%` ($N=64$) $\to$ `72.32%` ($N=128$, AUC `83.40%` #1 overall) $\to$ **`73.12%` ($N=256$, AUC `87.90%`, PR-AUC `73.76%`, `Rec@5% = 36.50%`)**, beating `CART (d=3)` (`70.68%`, AUC `81.79%`), `RIPPER` (`68.00%`), `Trustee` (`70.71%`), and `GBDT` (`72.81%`).

**R2-W5: Related work cites Dendron, Trustee, and recent LLM-IDS, but none are experimental baselines on UNSW-NB15.**
> *Response*: We integrated official implementations of **`Trustee`** (CCS'22 `ClassificationTrustee`, distilling RF into depth-3 trees) and **`RIPPER`** (`wittgenstein`, propositional rule induction with IREP pruning), alongside **`Blind-Ratio CART (depth=3)`**, `CART (d=3 / unconstrained)`, `RF (200)`, `GBDT`, and raw-flow / numeric / Gower kNN baselines across all UNSW-NB15 and CICIDS2017 benchmarks (Tables 3–6). On 10-seed UNSW-28, `VLEG-CR-NS v2` beats `RIPPER` by `+2.07/+2.62 pp` (`+7.02/+7.13 pp` AUC, $p_w \le 0.0273$) and `Trustee` by `+6.70/+7.90 pp` ($p_w=0.0195$). On CICIDS2017, it beats `RIPPER` by `+6.72/+7.44 pp` ($p_w=0.0195$) and `Trustee` by `+15.96/+18.92 pp` ($p_w \le 0.0059$). Section 2.3 also explains why Dendron's genetic-programming tree induction targets large labeled populations and is represented in the few-shot symbolic setting by CART, RIPPER, and Trustee.

---

### Point-by-Point Response to Reviewer 3

**R3-1: Add significance tests across seeds for the modest Macro-F1 gains.**
> *Response*: We expanded primary benchmarks from 5 to **10 seeds** (`20261020`–`20261029`) and report paired across-seed **Wilcoxon signed-rank tests, paired $t$-tests, 95% confidence intervals, and Win/Tie/Loss counts** across Macro-F1, ROC-AUC, PR-AUC, and `Recall @ FPR <= 5%` (Tables 3–5). Statistically significant gains ($p_w < 0.05$) hold across both datasets: on CICIDS2017, `VLEG-CR-NS v2` significantly beats `CART (d=3)`, `RF`, `GBDT`, `RIPPER`, and `Trustee` across **all four metrics** (e.g., Qwen-32B vs CART: $\Delta\text{F1}=+6.78\text{ pp}$, $p_w=0.0273$; $\Delta\text{AUC}=+8.46\text{ pp}$, $p_w=0.0020$; $\Delta\text{R@5}=+61.57\text{ pp}$, $p_w=0.0020$); on UNSW-28, it achieves $p_w < 0.05$ over CART on ROC-AUC (`0.0273/0.0371`), PR-AUC (`0.0137/0.0098`), `Rec@5%` (`0.0020`), and 5%-prior Macro-F1 (`+3.92 pp`, $p_w=0.0195$).

**R3-2: Justify `nomic-embed-text` for numeric telemetry and report retrieval sensitivity.**
> *Response*: A direct retrieval ablation (Section 4.6) confirms the reviewer's intuition: serializing numeric telemetry into text embeddings (`nomic-embed-text`, `63.92%` Macro-F1 on 5-seed UNSW-19) underperforms numerical tabular distances (`Numeric-kNN zscore`: `66.47%`; mixed-type `Gower-kNN`: `69.80%`; our `Relational-Gower` retrieval: **`70.48%`**, ROC-AUC `80.14%`). We therefore replaced `nomic-embed-text` with **Relational-Gower mixed-type episodic retrieval** in VLEG-CR-NS v2 (Section 3.5), eliminating both neural embedding overhead and text-serialization distortion on numeric telemetry.

**R3-3: Explain how choosing $\tau_{\mathrm{sup}}$ on a 100-query pilot set avoids overfitting.**
> *Response*: In **VLEG-CR-NS v2**, we **removed the pilot-tuned $\tau_{\mathrm{sup}}$ threshold altogether**. Every compiled rule is weighted continuously by its analytical one-sided **Wilson lower confidence bound** ($\text{LCB}_{0.95}(tp, tp+fp)$) computed strictly on the training support bank (Section 3.3 & Section 3.6), touching zero pilot or test queries. Legacy V1 pilot selection is retained solely for historical comparison against V1 in Section 4.2 (Table 2).

**R3-4: Soften superiority claims in Abstract and Conclusions where CART was stronger.**
> *Response*: Even though VLEG-CR-NS v2 now consistently outperforms depth-3 CART across UNSW-19, UNSW-28, CICIDS2017, 5%/10% prior shift, $N=16\dots 256$, and both multi-class suites, we have carefully **moderated all superiority claims** across the Abstract, Introduction, Results, and Conclusions. We explicitly highlight regimes where classical models remain competitive (e.g., `Blind-Ratio CART` F1 on uncalibrated UNSW-28, `Gower-kNN` F1 at $N=256$ or CICIDS binary, and `RF`/`GBDT` vs. Unified on multi-class tasks where `Sparse-Rule-Scorer` matches them) and position VLEG-CR-NS v2 around auditable relational rules + calibrated low-FPR triage.

**R3-5: Same LLM family as generator and verifier — discuss correlated errors and verifier FPR.**
> *Response*: All V2 dual-A800 runs use **cross-family verification** (`Llama-3.3-70B` verified by `Qwen2.5-32B-Instruct`, and vice versa) combined with a **fail-closed deterministic AST compiler oracle** (`attempt_logs`, Table 6). Across the 10-seed UNSW-28 and CICIDS2017 runs:
> - The deterministic compiler rejects `25–58` candidate proposals per 10-seed run before they ever reach the LLM verifier, including catching **`9–22` explicit label-inversion attempts** (`100%` deterministic catch rate, zero verifier-correlation exposure).
> - Among compiler-valid (`TP > 0, FP = 0`) candidates audited by the cross-family verifier, the verifier accepted `17/36` (Llama) and `21/28` (Qwen) on CICIDS2017, and `8/40` (Llama) and `20/37` (Qwen) on UNSW-28. Inspection of rejection logs reveals a key phenomenon we term **post-pruning rationale drift**: after the deterministic compiler prunes redundant clauses or recalibrates thresholds, the cross-family verifier strictly rejects rules whose original natural-language rationale still cites pruned features or mismatched threshold adjectives — proving the verifier acts as an independent consistency auditor rather than a rubber stamp.

**R3-6: Clarify impact of 40.6% cross-seed counterexamples on auditability and reliability.**
> *Response*: We explicitly audit cross-seed counterexamples on V2 rules across all 9 unseen 32-flow UNSW-28 seeds (`144` unseen contrary-label flows per rule, Table 6). While within-seed CE is `0.0%` (`0/8` Llama, `0/20` Qwen), each compact 2-clause relational rule (`1.95–2.25` clauses, mean support `6.0–6.3` flows) exhibits a **per-flow unseen false-match rate of `7.40%–7.55%`**. Because testing a rule across 144 unseen negative flows yields a high probability of at least one hit ($1 - (1 - 0.075)^{144} \approx 1$), single rules learned from $N=32$ shots should **never** be treated as infallible deterministic block rules. VLEG-CR-NS v2 resolves this conceptually and mathematically: every rule is presented to analysts alongside its exact support (`TP/FP`) and **Wilson LCB**, and combined probabilistically inside Bayesian fusion so no single imperfect rule can override calibrated evidence.

**R3-7: Add at least one more LLM model beyond quantized Llama-3.3-70B.**
> *Response*: Added **Qwen2.5-32B-Instruct (`Q4_K_M`, 32.8B)** alongside **Llama-3.3-70B-Instruct (`Q4_K_M`, 70.6B)** across 10 seeds on both UNSW-28 and CICIDS2017 (Table 3), demonstrating cross-family and cross-scale robustness.

**R3-8: Add prior-shifted / realistic-ratio experiments to address FPR inflation.**
> *Response*: Added 10-seed **5%** and **10%** realistic SOC attack-prior benchmarks on UNSW-28 (Section 4.5, Table 5); see R2-W2.

---

### Point-by-Point Response to Reviewer 4

**R4-1 (Clarify true methodological novelty)**: Clarified in Sections 1.2 and 3: beyond combining verification and symbolic fallback, our contribution is a **decoupled neuro-symbolic relational induction framework** that (i) isolates three distinct LLM episodic failure modes on telemetry, (ii) delegates *cross-feature relational grammar synthesis* to LLMs while delegating numeric threshold calibration ($O(N\log N)$ bisect max-margin with warm-start) and clause pruning (IREP) to a deterministic compiler, and (iii) unifies Wilson-bounded symbolic rules, Relational-Gower episodic retrieval, and a depth-3 Relational-Tree via zero-overfit Bayesian prior-calibrated fusion.

**R4-2 (External IDS dataset)**: Added chronologically split, deduplicated **CICIDS2017** (binary 10-seed dual-model + 8-class 5-seed); see R2-W3 and Tables 3–4.

**R4-3 (Statistical robustness beyond 5 seeds)**: Upgraded main UNSW-19, UNSW-28, CICIDS2017, and SOC prior-shift benchmarks to **10 seeds** with 95% CIs and paired Wilcoxon / $t$-tests; see R3-1.

**R4-4 (Investigate ~36% FPR & SOC operational acceptability)**: See R2-W2 and Table 5.

**R4-5 (Critical comparison with CART)**: Added head-to-head comparisons across Macro-F1, FPR, ROC-AUC, PR-AUC, `Rec@FPR<=5%`, and inference latency against depth-3 CART, unconstrained CART, Blind-Ratio CART, RF, GBDT, RIPPER, Trustee, and kNN; see R2-W1 and R3-4.

**R4-6 (Justify $N=32$ & bank-size sensitivity)**: Justified $N=32$ (16 incidents + 16 benign flows) as an emerging-threat SOC cold-start budget, and benchmarked $N \in \{16, 32, 64, 128, 256\}$ (Table 6); see R2-W4.

**R4-7 (Validate $\tau_{\mathrm{sup}}=3$ without pilot bias)**: Replaced pilot-tuned $\tau_{\mathrm{sup}}$ with training-only analytical Wilson LCB weighting in V2; see R3-3.

**R4-8 (Evaluate $K$ and $K_{\mathrm{CR}}$ on real network traffic)**: Added a dedicated real-traffic UNSW-28 sweep over $K_{\mathrm{CR}} \in \{1, 2, 3, 5\}$ (5 seeds, Table 6): Macro-F1 improves from `69.58%` ($K_{\mathrm{CR}}=1$, `3.6` calls, `20.5 s`) $\to$ `69.83%` ($K_{\mathrm{CR}}=2$, `8.6` calls, `38.6 s`) $\to$ **`69.85%`** ($K_{\mathrm{CR}}=3$, `13.2` calls, `60.3 s`, peak AUC `76.68%`), then plateaus/dips slightly to `69.43%` at $K_{\mathrm{CR}}=5$ (`20.0` calls, `85.1 s`), empirically confirming $K_{\mathrm{CR}}=3$ as the accuracy-compute sweet spot on real traffic.

**R4-9 (Address Stage-B overfitting & cross-seed CE)**: See R3-6.

**R4-10 (Independent verifier audit)**: See R3-5.

**R4-11 (Justify 19-feature representation)**: Added a 3-tier feature schema ablation (`UNSW-19` vs. `UNSW-28` non-leaky intrinsic vs. `UNSW-42` full with sliding-window `ct_*`, Table 1 & Table 2). Restoring the 9 single-flow TCP/HTTP/loss fields (`sloss, dloss, swin, dwin, tcprtt, synack, ackdat, trans_depth, response_body_len`) while still excluding temporal window leakage (`ct_*`) yields virtually identical unique counts (`88,699` vs `88,703` train; `45,215` vs `45,230` test) and lifts `Recall @ FPR <= 5%` (`17.92% -> 20.58%`). Even 42-feature CART still yields `38.13%` FPR at $N=32$, proving 19/28-feature filtering did not distort the task.

**R4-12 (Deduplication impact & class distributions)**: Added Table 1 documenting exact pre- and post-deduplication row counts, ambiguous conflicts, cross-partition removals, and class ratios across UNSW-19, UNSW-28, UNSW-42, UNSW 6-class, and CICIDS2017 (e.g., UNSW Train drops `175,341` [68.1% attack] $\to$ `88,703` [46.6% attack]; CICIDS2017 Train drops `409,002` [31.5% attack] $\to$ `367,899` [29.2% attack], with `10,303` cross-partition duplicates purged from the test pool).

**R4-13 (Text embeddings vs numerical retrieval)**: See R3-2.

**R4-14 (Stronger component ablations)**: Added complete component ablations across both UNSW-NB15 and CICIDS2017 isolating raw/numeric/Gower retrieval, V1 prompt/NS variants, V2 `Rel-Tree`, `Sparse-Rule-Scorer`, `Gated+CART`, and `VLEG-CR-NS v2 (Unified)` (Tables 2–3 & Section 4.6).

**R4-15 (Separate statistical vs practical significance)**: Section 4.7 explicitly pairs $p$-values and 95% CIs with operational effect sizes (`+6.06` to `+6.78 pp` F1 and `+61.6 pp` `Rec@FPR<=5%` on CICIDS2017; 3× FPR cut at 5% SOC prior on UNSW-28; 16×–20× faster offline consolidation; 100% online LLM call elimination; `<0.5 ms` CPU inference).

**R4-16 (Per-class results & confusion matrices)**: Added per-class Precision/Recall/F1 and mean confusion matrices for UNSW-28 binary, CICIDS2017 binary, 5%/10% prior shift, UNSW-28 6-class, and CICIDS2017 8-class (Table 4 and Section 4.4–4.5).

**R4-17 (Human evaluation of auditability)**: We conducted a **strictly double-blind evaluation** over 38 anonymized, shuffled symbolic artifacts (`19` UNSW-28 + `19` CICIDS2017 from the first three `Qwen2.5-32B-Instruct` seeds, stripping all method and model labels into separate `human_audit_answer_key.json` files) across five symbolic methods: `VLEG-CR v2` compiled rules ($n=14$), `VLEG-CR v2 Relational-Tree` ($n=6$), `CART (d=3)` ($n=6$), `RIPPER` ($n=6$), and `Trustee (d=3)` ($n=6$). Two independent graduate researchers in cybersecurity scored all 38 items via isolated blind forms on a 1–5 Likert scale across *Readability*, *Protocol Plausibility*, and *SOC Actionability*, plus free-text critiques (`scripts/merge_and_score_human_audit.py`; archived in `results/vleg_cr_v2_a800/human_audit_summary.json` and Section 4.7, Table 8):

- **Inter-rater reliability ($n=114$ item-axis ratings)**: Substantial overall agreement with quadratic weighted Cohen's **$\kappa_w = 0.750$** (`89.5%` exact agreement, `100.0%` within-1 agreement): Readability **$\kappa_w = 0.895$** (`94.7%` exact), SOC Actionability **$\kappa_w = 0.825$** (`94.7%` exact; `1.000` on UNSW-28, `0.604` on CICIDS2017), and Protocol Plausibility $\kappa_w = 0.390$ with `78.9%` exact (`100.0%` within-1) agreement (where conservative rating concentration in `{2, 3}` attenuates $\kappa_w$ despite strong raw agreement).

| Blinded Symbolic Method | $n$ | Readability | Protocol Plausibility | SOC Actionability | **Composite (All 38)** | UNSW / CICIDS | Mann–Whitney $p$ vs. VLEG-CR v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **VLEG-CR v2 (Compiled Rules)** | 14 | 2.89 ± 0.29 | **2.43 ± 0.39** | **2.46 ± 0.50** | **2.60 ± 0.32** | **2.64** / **2.55** | ref. |
| Trustee (RF→Tree d=3) | 6 | **3.00 ± 0.00** | 2.08 ± 0.20 | 2.08 ± 0.20 | 2.39 ± 0.14 | 2.33 / 2.44 | 0.2241 |
| VLEG-CR v2 Relational-Tree | 6 | 2.08 ± 0.20 | 2.25 ± 0.42 | 2.00 ± 0.00 | 2.11 ± 0.14 | 2.06 / 2.17 | **0.0029** |
| CART (depth=3) | 6 | 2.00 ± 0.00 | 2.00 ± 0.00 | 2.00 ± 0.00 | 2.00 ± 0.00 | 2.00 / 2.00 | **0.0005** |
| RIPPER (`wittgenstein`) | 6 | 2.00 ± 0.00 | 2.00 ± 0.00 | 2.00 ± 0.00 | 2.00 ± 0.00 | 2.00 / 2.00 | **0.0005** |

- **Key takeaways**: (1) `VLEG-CR v2` compiled rules rank #1 overall (`2.60 ± 0.32`) and significantly beat both `CART (d=3)` and `RIPPER` (`2.00 ± 0.00`) on composite score ($p=0.0005$, individually significant on both UNSW-28 $p=0.0179$ and CICIDS2017 $p=0.0202$) as well as on every individual axis (Readability $p=0.0002$, Protocol Plausibility $p=0.0149$, SOC Actionability $p=0.0433$), and also significantly beat `Relational-Tree` ($p=0.0029$); (2) `Trustee` scored `3.00` on raw readability solely because its distilled trees collapsed to 1–2 node stumps, while scoring lower on Protocol Plausibility (`2.08`, $p=0.0574$) and SOC Actionability (`2.08`) and suffering the lowest predictive F1 across every benchmark (`61.3%–67.1%`); (3) critically and transparently, neither rater awarded `4` or `5` to any standalone 32-shot artifact, noting that relational rules best serve as *lightweight Tier-1 triage filters, benign baseline noise reducers, or tunable SIEM sub-conditions*, and blind notes independently caught residual post-pruning prose–predicate mismatch on 3 of 14 `VLEG-CR v2` items alongside domain artifacts in CART/RIPPER (continuous port-range splits, fractional packet discretization bins `4.7-5.8`, raw one-hot splits, and dead same-class leaves).

**R4-18 (Expand Limitations)**: Substantially expanded Section 4.8 to cover encrypted payload opacity, rare-class recall under 16-shot multi-class supervision (`Infiltration`, `Bot`, `Generic`), post-pruning rationale drift (now corroborated by both cross-family verifier logs and 3/14 blind human notes), offline GPU cost vs. zero-cost CART, and human evaluation scale / standalone 32-shot rule scope.

**R4-19 (Moderate generalization/superiority claims)**: Revised Abstract, Introduction, Results, and Conclusions throughout; see R3-4.

**R4-20 (Improve reproducibility)**: Released the full open-source repository (`https://github.com/creativitysurvey/VLEG`), including SHA256-verified dataset acquisition, pinned GGUF digests (`llama3.3:70b` `a6eb4748...`, `qwen2.5:32b-instruct` `9f13ba12...`), exact prompts, AST compiler rules, 10-seed support/test fingerprint indices in every `seed_<S>_v2.json`, 23 unit tests, completed double-blind human audit sheets + scoring CLI (`scripts/merge_and_score_human_audit.py`), and one-command reproduction script `scripts/run_all_a800_v2.sh`.

---

Sincerely,  
Ye Tang, Ruikai Han, Yi Hu, and Ruzhen Chen\*
