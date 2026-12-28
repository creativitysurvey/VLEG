# VLEG / VLEG-CR-NS v2: Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis

Official implementation, deterministic AST relational rule compiler, dual-A800 checkpoints, double-blind human audit materials, and 23 automated unit tests for **Verified Localized Episodic Grounding (VLEG)** and its decoupled neuro-symbolic relational framework (**VLEG-CR-NS v2**).

> **Version History**: The original V1 submission (CMC Submission ID `97279`) is permanently archived at git tag [`v1-cmc-97279`](https://github.com/creativitysurvey/VLEG/tree/v1-cmc-97279). The `main` branch now tracks **VLEG-CR-NS v2** (resubmission package under [`CMC_submission/`](CMC_submission/)).

## Architectural Highlights (VLEG-CR-NS v2)

- **Safe AST Cross-Feature Relational Compiler (`traffic/vleg_cr_v2/compiler.py`)**: Synthesizes concise cross-feature arithmetic/protocol predicates (raising relational rule share from `3.7%` in V1 to `87.5%–100.0%` in V2) and decouples numeric thresholds via warm-started $O(N\log N)$ bisect max-margin calibration and IREP clause pruning.
- **Scalable $O(M)$ Sequential Covering & Cross-Family Auditing (`traffic/vleg_cr_v2/induction.py`)**: Cuts offline dual-A800 consolidation time by **16×–20×** (`984.1 s` in V1 → `44.0–63.0 s/seed` in V2, constant from $N=16$ to $N=256$) with cross-family LLM verification (`Llama-3.3-70B-Instruct` ↔ `Qwen2.5-32B-Instruct`).
- **Zero-LLM Online Fusion & Bayes Prior-Shift Calibration (`traffic/vleg_cr_v2/models.py`)**: Eliminates 100% of online LLM and text-embedding calls (`< 0.5 ms` CPU inference) by fusing Wilson-LCB-weighted compiled rules, mixed-type **Relational-Gower** episodic retrieval, and a depth-3 **Relational-Tree** with analytical Jeffreys-smoothed Bayes prior-shift calibration.

## Summary of Verified Dual-A800 Benchmarks & Double-Blind Human Audit

All GPU checkpoints, per-seed support/test fingerprint indices, and paired Wilcoxon/$t$-test statistics are archived in [`results/vleg_cr_v2_a800/`](results/vleg_cr_v2_a800/).

| Benchmark / Stage | `CART (d=3)` | `RF (200)` / `GBDT` | `RIPPER` / `Trustee` | **`VLEG-CR-NS v2 (Unified)`** | Key Significance (Paired Wilcoxon / MWU) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **UNSW-19 Binary** (10 seeds, Llama-70B) | 67.08 (AUC 74.97) | 66.90 / 66.84 | 68.06 / 61.31 | **68.90** (AUC **78.59**, PR **58.46**, R@5 **17.92**) | PR $p=0.037$, R@5 $p=0.002$ vs. CART |
| **UNSW-28 Binary** (10 seeds, Llama-70B) | 66.48 (AUC 75.02) | 67.06 / 65.45 | 66.59 / 61.96 | **68.66** (AUC **77.80**, PR **59.05**, R@5 **20.47**) | AUC $p=0.027$, PR $p=0.014$, R@5 $p=0.002$ vs. CART |
| **UNSW-28 Binary** (10 seeds, Qwen-32B) | 66.48 (AUC 75.02) | 67.06 / 65.45 | 66.59 / 61.31 | **69.21** (AUC **77.91**, PR **59.08**, R@5 **20.58**) | AUC $p=0.037$, PR $p=0.010$, R@5 $p=0.002$ vs. CART |
| **CICIDS2017 Binary** (10 seeds, Llama-70B) | 77.04 (FPR 20.39) | 78.46 / 77.72 | 76.38 / 67.13 | **83.09** (FPR **16.70**, AUC **92.79**, R@5 **74.13**) | F1 $p=0.037$, AUC/PR/R@5 $p=0.002$ vs. CART; F1 $p=0.010$ vs. RF |
| **CICIDS2017 Binary** (10 seeds, Qwen-32B) | 77.04 (FPR 20.39) | 78.46 / 77.72 | 76.38 / 64.89 | **83.81** (FPR **15.76**, AUC **92.81**, R@5 **74.88**) | F1 $p=0.027$, AUC/PR/R@5 $p=0.002$ vs. CART; F1 $p=0.010$ vs. RF |
| **UNSW-28 5% SOC Prior** (10 seeds) | 51.03 (FPR 24.11) | 51.18 / 47.43 | 48.72 / 48.72 | **54.95** (FPR **8.47%**, AUC **78.00**, PR **17.73**) | F1 $p=0.020$, PR $p=0.010$, R@5 $p=0.004$ vs. CART |
| **UNSW-28 10% SOC Prior** (10 seeds) | 55.28 (FPR 26.06) | 54.96 / 53.35 | 47.37 / 47.81 | **56.89** (FPR **11.50%**, AUC **78.82**, PR **27.78**) | PR $p=0.010$, R@5 $p=0.002$ vs. CART |
| **UNSW-28 6-Class** ($N=96$, 5 seeds) | 27.08 | 33.86 / 32.80 | — / 20.31 | **32.08** (Sparse-Scorer **32.43**) | $+5.01$~pp vs. CART; $+5.32$~pp vs. Blind-Ratio ($p_t=0.008$) |
| **CICIDS2017 8-Class** ($N=128$, 5 seeds) | 27.10 | 59.56 / 60.27 | — / 29.36 | **51.79** (Sparse-Scorer **60.05** beats RF) | $+24.69$~pp vs. CART ($p_t=0.004$) |
| **Scalability** ($N=16 \to 256$, UNSW-28) | 62.91 → 70.68 | 63.00 → 73.44 | 62.09 → 68.00 | **65.83 → 73.12** (AUC **87.90**) | Flat **48.7–63.0 s/seed** (**16×–20× faster** than V1) |
| **Double-Blind Human Audit** (38 items, 2 raters) | 2.00 ± 0.00 | — | 2.00 / 2.39 | **2.60 ± 0.32** ($\kappa_w=0.750$, 89.5% exact) | Composite $p=0.0005$ vs. CART & RIPPER; $p=0.0029$ vs. Rel-Tree |

## Repository Structure

- `traffic/vleg_cr_v2/`: Core VLEG-CR-NS v2 implementation (AST relational compiler, $O(M)$ covering induction, Relational-Gower retrieval, unified Bayesian fusion, baselines, metrics).
- `results/vleg_cr_v2_a800/`: Complete archived dual-A800 10-seed & 5-seed experimental checkpoints (`aggregate_summary.json`, `seed_*_v2.json`), double-blind human audit tables, and `human_audit_summary.json`.
- `docs/human_audit/`: Strictly double-blind offline rating kit (`blind_audit_form.html`, isolated Rater 1/2 CSVs, rubric).
- `CMC_submission/`: Revised 19-page manuscript (`main.tex`, `main.pdf`), Point-by-Point Rebuttal Letter (`rebuttal_letter.tex`, `rebuttal_letter.pdf`, `rebuttal_letter.docx`), Cover Letter, and turnkey resubmission bundle.
- `tests/`: 23 automated unit tests covering dataset verification, AST compiler safety, warm-start max-margin calibration, IREP pruning, CICIDS2017 spaced/slashed columns, and Bayesian prior-shift calibration.

## Quick Start & Reproduction

```bash
# 1. Run all 23 automated unit tests (CPU, <20s)
python3 -m unittest discover -s tests -v

# 2. Reproduce full 7-stage dual-A800 benchmark suite (requires local Ollama models:
#    llama3.3:70b [digest a6eb4748...] and qwen2.5:32b-instruct [digest 9f13ba12...])
bash scripts/run_all_a800_v2.sh all

# 3. Reproduce double-blind two-rater human audit statistics from archived blind CSVs
python3 scripts/merge_and_score_human_audit.py \
  --rater1 results/vleg_cr_v2_a800/human_audit_raw/rater1_scores.csv \
  --rater2 results/vleg_cr_v2_a800/human_audit_raw/rater2_scores.csv

# 4. Rebuild manuscript PDF, rebuttal PDF/DOCX, and submission archives
bash scripts/build_cmc_resubmission_package.sh
```
