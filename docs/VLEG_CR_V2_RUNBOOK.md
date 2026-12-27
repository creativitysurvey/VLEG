# VLEG-CR v2 Prototype Architecture, Verified PoC Results & Dual-A800 Runbook

## 1. Key Algorithmic Upgrades (`traffic/vleg_cr_v2/`)

1. **Safe Relational Expression Compiler + $O(N\log N)$ Max-Margin Calibration + IREP Pruning** (`traffic/vleg_cr_v2/compiler.py`):
   - Extends conjunctive rule grammar from scalar thresholds to AST-verified cross-feature relational expressions (e.g., `(sbytes + 1) / (dbytes + 1) > 4.0`, `abs(sttl - dttl) > 19`, `(synack + 0.0001) / (ackdat + 0.0001) <= 0.97`, as well as spaced/slashed CICIDS2017 columns like ``(`Total Fwd Packets` + 1) / (`Total Backward Packets` + 1)``).
   - Decouples LLM symbolic structure search from deterministic numerical threshold optimization (coordinate max-margin midpoints via prefix-sum binary search) and IREP-style greedy clause pruning.
   - Scores every rule with one-sided Wilson lower confidence bounds (`wilson_lower_bound`) and Jeffreys-smoothed Bayes prior-adjusted posteriors (`prior_adjusted_posterior`).

2. **Scalable $O(M)$ Sequential-Covering Induction** (`traffic/vleg_cr_v2/induction.py`):
   - Replaces V1's $O(N)$ per-episode Stage-B loop with $O(M)$ sequential covering over uncovered prototypes ($M \le 6$ rules/class regardless of support bank size $N \in \{16, 32, 64, 128, 256\}$).
   - Supports both `--backend ollama` (multi-model + optional cross-family `--verifier-model` + per-attempt verifier audit logs) and `--backend relational_covering` (deterministic CPU ablation/PoC).

3. **Unified VLEG-CR-NS v2 & Relational-Augmented Shallow Tree** (`traffic/vleg_cr_v2/models.py`):
   - Replaces text embeddings (`nomic-embed-text`) on numeric telemetry with **Relational-Gower mixed-type episodic retrieval** (`RelationalGowerClassifier`), directly answering Reviewer 3 #2 and Reviewer 4 #13.
   - **VLEG-CR v2 Relational-Tree (`VLEGCRRelationalTree`)**: depth-3 auditable shallow tree augmented with inner-CV-screened relational expressions (0 online LLM calls, `<0.2 ms` CPU).
   - **Unified VLEG-CR-NS v2 (`VLEGCRNeuroSymbolicV2`)**: zero-overfit convex posterior fusion of compiled verified relational rules + Relational-Gower episodic neighbors + Relational-Tree, with exact Bayes prior-shift calibration for realistic low-FPR SOC operating points (`5%` / `10%` attack priors).

4. **Complete Reviewer Baselines & Statistical Tests** (`traffic/vleg_cr_v2/baselines.py`, `metrics.py`):
   - Includes `CART (depth=3, unconstrained)`, `Random Forest (200)`, `GBDT`, official `wittgenstein` `RIPPER`, official `trustee` CCS'22 (`RF -> Tree d=3`), `Blind O(d^2)-Ratio CART (d=3)`, and `Numeric/Log/Gower kNN`.
   - Reports binary & multi-class Macro-F1, per-class F1, confusion matrices, ROC-AUC, PR-AUC, `Recall @ FPR <= 5% / 10%`, and paired across-seed Wilcoxon signed-rank & $t$-tests.

---

## 2. Verified CPU PoC Results on Deduplicated UNSW-NB15

Archived JSON: `results/vleg_cr_ns_v2_unified_poc.json` (100% leak-free; exact SHA256-verified UNSW-NB15 CSVs).

### 2.1 Zero-Re-Inference Upgrade on Saved 5-Seed Llama-3.3-70B Rules (19-feat, $N=32$)
- Mean clauses/rule: `4.66 -> 1.73`; Mean positive support TP: `2.90 -> 6.31`
- Macro-F1: `CART (d=3)` `68.71 ± 2.02%` | `RF` `68.43%` | `GBDT` `67.08%` | V1 `VLEG-CR-NS+CART` `67.57%` → **`VLEG-CR-NS v2 (70B)` `70.06 ± 2.75%`** (4/5 seeds beat CART/RF/GBDT)
- `Recall @ FPR <= 5%`: `CART (d=3)` `0.00%` | `RF` `11.87%` | `GBDT` `9.32%` → **`VLEG-CR-NS v2 (70B)` `16.62 ± 7.10%`**

### 2.2 10-Seed Benchmark ($N=32$, 19-feat vs. 28-feat Non-Leaky Intrinsic)

| Method | 19-feat Macro-F1 | 19-feat AUC / Rec@5% | 28-feat Macro-F1 | 28-feat AUC / Rec@5% |
|---|---:|---:|---:|---:|
| `CART (depth=3)` | 67.08 ± 4.10 | 74.97 / 0.00 | 66.48 ± 5.66 | 75.02 / 0.00 |
| `CART (unconstrained)` | 67.95 ± 3.73 | 75.11 / 0.00 | 66.73 ± 5.52 | 75.07 / 0.00 |
| `Random Forest (200)` | 66.90 ± 2.92 | 75.86 / 9.61 | 67.06 ± 4.15 | 75.62 / 13.03 |
| `GBDT` | 66.84 ± 4.17 | 76.31 / 7.06 | 65.45 ± 6.79 | 73.68 / 3.38 |
| `RIPPER (wittgenstein)` | 68.06 ± 2.84 | 72.59 / 0.00 | 66.59 ± 1.27 | 70.78 / 1.95 |
| `Trustee (RF -> Tree d=3)` | 61.78 ± 5.44 | 65.10 / 0.00 | 61.85 ± 6.18 | 64.19 / 0.00 |
| `Numeric-kNN (zscore, k=3)` | 66.16 ± 1.54 | 75.02 / 0.00 | 66.63 ± 3.83 | 74.10 / 2.33 |
| `Gower-kNN (mixed, k=3)` | 69.77 ± 1.31 | 77.82 / 0.00 | 68.41 ± 3.12 | 76.71 / 0.00 |
| `VLEG-CR v2 Rel-Tree (d=3)` | 68.49 ± 2.66 | 76.89 / 0.00 | 69.56 ± 3.91 | 76.70 / 0.00 |
| **`VLEG-CR-NS v2 (Unified)`** | **69.47 ± 1.74** | **78.51 / 16.17** | **69.57 ± 3.94** | **78.25 / 21.34** |
| **`VLEG-CR-NS v2 (Prior-Cal 33.7%)`** | 68.02 ± 1.51 *(FPR 33.97)* | **78.51 / 16.17** | **68.92 ± 4.41** *(FPR **32.53**)* | **78.25 / 21.34** |

Paired across-seed Wilcoxon tests on 28-feat (10 seeds):
- vs. `CART (d=3)`: $\Delta\text{F1} = +3.09\text{ pp}$, $\Delta\text{AUC} = +3.23\text{ pp}$ ($p=0.0488$), $\Delta\text{Rec@5\%} = +21.34\text{ pp}$ ($p=0.0020$)
- vs. `RF (200)`: $\Delta\text{F1} = +2.50\text{ pp}$ (9/10 wins, $p=0.0273$), $\Delta\text{AUC} = +2.64\text{ pp}$ ($p=0.0488$), $\Delta\text{Rec@5\%} = +8.31\text{ pp}$ ($p=0.0273$)
- vs. `GBDT`: $\Delta\text{F1} = +4.11\text{ pp}$ (9/10 wins, $p=0.0195$), $\Delta\text{AUC} = +4.58\text{ pp}$ ($p=0.0020$), $\Delta\text{Rec@5\%} = +17.96\text{ pp}$ ($p=0.0039$)

### 2.3 Realistic SOC Prior Shift (28-feat, 10 seeds)
- **5% Attack Prior**: `CART (uncal)` `48.70%` (FPR `33.60%`) | `CART (cal)` `51.03%` (FPR `24.11%`) | `RF (cal)` `51.18%` (FPR `4.69%`, PR-AUC `14.15%`) → **`VLEG-CR-NS v2 (cal)` `55.33%` Macro-F1, PR-AUC `17.40%`, FPR `8.27%` (`7.68%` at $p\ge 0.65$)**
- **10% Attack Prior**: `CART (cal)` `55.28%` (FPR `26.06%`, PR-AUC `20.50%`) | `RF (cal)` `54.96%` (PR-AUC `23.62%`) → **`VLEG-CR-NS v2 (cal)` `57.07%` Macro-F1, PR-AUC `26.93%` (FPR `8.34%` at $p\ge 0.65$ with `55.51%` F1)**

### 2.4 Scalability ($N \in \{16, 32, 64, 128, 256\}$) & 6-Class Multi-Class (28-feat)
- Rule count stays bounded at $M \in [4.6, 8.6]$ across $16\times$ bank growth.
- At $N=256$ (only 0.29% of full training set), `VLEG-CR-NS v2 (Prior-Cal)` reaches **`76.11 ± 3.97%` Macro-F1 (FPR `29.44%`)**, surpassing `CART (d=3)` (`70.68%`, FPR `42.04%`) by **`+5.43 pp`** and `RF (200)` (`73.44%`) by **`+2.67 pp`**.
- On 6-class UNSW-NB15 (`Normal, Generic, Exploits, Fuzzers, DoS, Reconnaissance`, $N=96$): `VLEG-CR-NS v2` achieves **`32.85 ± 2.14%`** Macro-F1, beating `CART (d=3)` (`27.54%`) by **`+5.31 pp`** and `Blind-Ratio CART (d=3)` (`26.95%`) by **`+5.90 pp`**.

---

## 3. Running Full GPU Experiments on the Dual-A800 Server

Install dependencies once on the GPU server:
```bash
pip install numpy scipy scikit-learn pandas wittgenstein trustee
```

Pull both model families in Ollama (if not already present):
```bash
ollama pull llama3.3:70b
ollama pull qwen2.5:72b
```

Run all stages via the turnkey script (supports automatic checkpoint resume):
```bash
# Run individual stages or `all`
bash scripts/run_all_a800_v2.sh unsw_models
bash scripts/run_all_a800_v2.sh unsw_19
bash scripts/run_all_a800_v2.sh unsw_multiclass
bash scripts/run_all_a800_v2.sh unsw_prior
bash scripts/run_all_a800_v2.sh unsw_scaling
bash scripts/run_all_a800_v2.sh unsw_kcr

# Once time-separated CICIDS2017 CSVs are placed under data/private/:
bash scripts/run_all_a800_v2.sh cicids
```

### Double-Blind Human Audit (Reviewer 4 #17)
Each run automatically writes:
- `<output>/human_audit_blind.csv`: shuffled, anonymized rules/trees from `vleg_cr_v2`, `vleg_cr_v2_relational_tree`, `cart_depth3`, `ripper`, and `trustee_depth3` (method labels intentionally omitted).
- `<output>/human_audit_answer_key.json`: mapping `audit_id -> source_method`.

After two independent security raters fill in the 1–5 columns in `human_audit_blind.csv`, compute quadratic weighted Cohen's $\kappa$ and per-method scores:
```bash
python3 scripts/score_human_audit.py <output>/human_audit_blind.csv
```
