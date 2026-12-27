"""Comprehensive PoC benchmark for VLEG-CR v2 on real deduplicated UNSW-NB15.

Executes 5 rigorous experiments directly addressing Reviewer 2, 3, and 4 critiques:
  Exp A: Retroactive Compiler Calibration & IREP Pruning on the EXACT saved
         5-seed Llama-3.3-70B rules from `results/vleg_cr_20261112/`.
  Exp B: 10-seed head-to-head benchmark on 19-feature deduplicated UNSW-NB15
         (N=32) against CART (d=3, unconstrained), RF, GBDT, RIPPER, Trustee,
         Blind O(d^2)-Ratio CART, and Numeric/Log/Gower kNN with paired
         Wilcoxon & t-tests across seeds.
  Exp C: Feature representation & deduplication audit (19-feat vs 28-feat
         non-leaky intrinsic vs 42-feat all) + class distribution analysis.
  Exp D: Prior-shifted realistic SOC triage (5%, 10%, 33.7% attack priors)
         with Bayes prior calibration and low-FPR operating points.
  Exp E: Support-bank scalability (N in {16, 32, 64, 128, 256}) showing O(M)
         compactness + Multi-class UNSW-NB15 attack categorization.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from traffic.vleg_cr_v2.baselines import run_classical_baselines
from traffic.vleg_cr_v2.compiler import CompiledRule, eval_atom
from traffic.vleg_cr_v2.induction import induce_covering_rules, upgrade_v1_checkpoint_rules
from traffic.vleg_cr_v2.metrics import (
    classification_metrics,
    paired_seed_tests,
    subsample_by_prior,
    summarize_seed_runs,
)
from traffic.vleg_cr_v2.models import (
    FlowEncoder,
    VLEGCRNeuroSymbolicV2,
    VLEGCRPrecisionGatedHybrid,
    VLEGCRRelationalTree,
    VLEGCRSparseRuleScorer,
)
from traffic.vleg_cr_v2.relational_features import (
    CATEGORICAL_COLS,
    UNSW_FEATURES_19,
    UNSW_FEATURES_ALL_42,
    UNSW_FEATURES_INTRINSIC_28,
)

TRAIN_CSV = REPO_ROOT / "data" / "private" / "UNSW_NB15_training-set.csv"
TEST_CSV = REPO_ROOT / "data" / "private" / "UNSW_NB15_testing-set.csv"
V1_CKPT_DIR = REPO_ROOT / "results" / "vleg_cr_20261112"
OUT_JSON = REPO_ROOT / "results" / "vleg_cr_v2_poc_summary.json"

SEEDS_5 = [20261020, 20261021, 20261022, 20261023, 20261024]
SEEDS_10 = list(range(20261020, 20261030))


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_unsw_dedup(
    feature_list: Sequence[str],
    multiclass_labels: Sequence[str] | None = None,
    train_csv: Path = TRAIN_CSV,
    test_csv: Path = TEST_CSV,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fast, exact replication of traffic.data.load_csv + cross-partition dedup."""

    def _read_one(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: dict[str, str] = {}
        ambiguous: set[str] = set()
        occ: Counter[str] = Counter()
        raw_labels: Counter[str] = Counter()
        n_in = 0
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for src in reader:
                n_in += 1
                if multiclass_labels is not None:
                    lbl = src["attack_cat"].strip()
                    if lbl not in multiclass_labels:
                        continue
                else:
                    lbl = "MALICIOUS" if src["label"].strip() == "1" else "BENIGN"
                raw_labels[lbl] += 1
                feats: dict[str, Any] = {}
                ok = True
                for k in feature_list:
                    v = (src[k] or "").strip()
                    if k in CATEGORICAL_COLS:
                        if not v:
                            ok = False
                            break
                        feats[k] = v
                    else:
                        try:
                            fv = float(v)
                            if not math.isfinite(fv):
                                ok = False
                                break
                            feats[k] = fv
                        except ValueError:
                            ok = False
                            break
                if not ok:
                    continue
                key = _digest(feats)
                occ[key] += 1
                if key in seen:
                    if seen[key] != lbl:
                        ambiguous.add(key)
                    continue
                seen[key] = lbl
                rows.append({
                    "id": key,
                    "features": feats,
                    "label": lbl,
                    "attack_category": src["attack_cat"].strip(),
                })
        rows = [r for r in rows if r["id"] not in ambiguous]
        retained_labels = Counter(r["label"] for r in rows)
        stats = {
            "raw_rows": n_in,
            "raw_class_counts": dict(raw_labels),
            "ambiguous_groups": len(ambiguous),
            "ambiguous_rows_removed": sum(occ[k] for k in ambiguous),
            "duplicate_rows_removed": sum(n - 1 for k, n in occ.items() if k not in ambiguous),
            "retained_rows": len(rows),
            "retained_class_counts": dict(retained_labels),
        }
        return rows, stats

    mem_pool, mem_stats = _read_one(Path(train_csv))
    test_pool, test_stats = _read_one(Path(test_csv))
    mem_ids = {r["id"] for r in mem_pool}
    clean_test = [r for r in test_pool if r["id"] not in mem_ids]
    cross_removed = len(test_pool) - len(clean_test)

    # Exact frozen test shuffle matching traffic/data.py
    random.Random(0).shuffle(clean_test)
    audit = {
        "n_features": len(feature_list),
        "memory_cleaning": mem_stats,
        "test_cleaning": test_stats,
        "cross_partition_removed": cross_removed,
        "final_test_pool": len(clean_test),
        "final_test_pool_classes": dict(Counter(r["label"] for r in clean_test)),
    }
    return mem_pool, clean_test, audit


def sample_seed_memory(
    mem_pool: Sequence[dict[str, Any]],
    seed: int,
    per_class: int,
    classes: Sequence[str] = ("BENIGN", "MALICIOUS"),
) -> list[dict[str, Any]]:
    """Exact deterministic seed sampling matching traffic/data.py."""
    pool_copy = list(mem_pool)
    rng = random.Random(seed)
    rng.shuffle(pool_copy)
    selected: list[dict[str, Any]] = []
    for lbl in classes:
        cls_rows = [r for r in pool_copy if r["label"] == lbl]
        if len(cls_rows) < per_class:
            raise ValueError(f"Not enough rows for class {lbl}: {len(cls_rows)} < {per_class}")
        selected.extend(cls_rows[:per_class])
    rng.shuffle(selected)
    return selected


def run_exp_a_v1_upgrade(mem_pool_19: Sequence[dict[str, Any]], test_1000: Sequence[dict[str, Any]]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP A: Retroactive Compiler Calibration & IREP Pruning on Saved 70B V1 Rules")
    print("=" * 78)
    seed_mems = {s: sample_seed_memory(mem_pool_19, s, per_class=16) for s in SEEDS_5}
    all_hist = {r["id"]: r for s in SEEDS_5 for r in seed_mems[s]}

    v1_atoms, v2_atoms = [], []
    v1_cross_ce, v2_cross_ce = 0, 0
    v1_tot, v2_tot = 0, 0
    v1_sup, v2_sup = [], []

    cart3_f1s, gated_f1s, sparse_v1_f1s = [], [], []
    gated_fprs, cart3_fprs, sparse_v1_fprs = [], [], []
    y_true = [r["label"] for r in test_1000]

    for s in SEEDS_5:
        ckpt_path = V1_CKPT_DIR / f"formal_{s}" / "checkpoint_cr.json"
        ckpt = json.loads(ckpt_path.read_text())
        mem_rows = seed_mems[s]
        raw_rules, up_rules = upgrade_v1_checkpoint_rules(ckpt, mem_rows, max_ce=0, fp_penalty=2.0)

        for r in raw_rules:
            v1_tot += 1
            v1_atoms.append(len(r.atoms))
            v1_sup.append(r.metrics.tp if r.metrics else 0)
            c_ce = sum(1 for hid, row in all_hist.items() if hid not in r.source_ids and row["label"] != r.label and r.applies(row["features"]))
            if c_ce > 0:
                v1_cross_ce += 1

        for r in up_rules:
            v2_tot += 1
            v2_atoms.append(len(r.atoms))
            v2_sup.append(r.metrics.tp if r.metrics else 0)
            c_ce = sum(1 for hid, row in all_hist.items() if hid not in r.source_ids and row["label"] != r.label and r.applies(row["features"]))
            if c_ce > 0:
                v2_cross_ce += 1

        # Evaluate downstream: Standalone CART vs Precision-Gated Calibrated-70B + CART vs SparseScorer(Calibrated-70B)
        base = run_classical_baselines(mem_rows, test_1000, seed=s, include_ripper=False, include_trustee=False, include_blind_ratios=False)
        p_cart_lbl, p_cart_prob = base["CART (depth=3)"]
        m_cart = classification_metrics(y_true, p_cart_lbl, p_cart_prob[:, 1], classes=["BENIGN", "MALICIOUS"])
        cart3_f1s.append(m_cart["macro_f1"])
        cart3_fprs.append(m_cart["fpr"])

        hyb = VLEGCRPrecisionGatedHybrid(
            rules=up_rules,
            fallback_predict_proba=lambda rows, probs=p_cart_prob: probs,
            classes=["BENIGN", "MALICIOUS"],
            min_wilson_lcb=0.65,
            min_malicious_posterior=0.70,
            train_prior=0.5,
            target_prior=0.5,
        )
        h_lbl, h_prob, _ = hyb.predict_with_audit(test_1000)
        m_hyb = classification_metrics(y_true, h_lbl, h_prob[:, 1], classes=["BENIGN", "MALICIOUS"])
        gated_f1s.append(m_hyb["macro_f1"])
        gated_fprs.append(m_hyb["fpr"])

        sp = VLEGCRSparseRuleScorer(dataset="unsw", random_state=s).fit(mem_rows, compiled_rules=up_rules)
        sp_prob = sp.predict_proba(test_1000)
        sp_lbl = sp.predict(test_1000)
        m_sp = classification_metrics(y_true, sp_lbl, sp_prob[:, 1], classes=["BENIGN", "MALICIOUS"])
        sparse_v1_f1s.append(m_sp["macro_f1"])
        sparse_v1_fprs.append(m_sp["fpr"])

    res = {
        "v1_raw_rules": v1_tot,
        "v1_mean_clauses": round(statistics.mean(v1_atoms), 2),
        "v1_mean_tp_support": round(statistics.mean(v1_sup), 2),
        "v1_cross_seed_ce_pct": round(100.0 * v1_cross_ce / max(1, v1_tot), 2),
        "v2_calibrated_pruned_rules": v2_tot,
        "v2_mean_clauses": round(statistics.mean(v2_atoms), 2),
        "v2_mean_tp_support": round(statistics.mean(v2_sup), 2),
        "v2_cross_seed_ce_pct": round(100.0 * v2_cross_ce / max(1, v2_tot), 2),
        "cart3_5seed_macro_f1": f"{statistics.mean(cart3_f1s):.2f} +/- {statistics.stdev(cart3_f1s):.2f}",
        "cart3_5seed_fpr": f"{statistics.mean(cart3_fprs):.2f} +/- {statistics.stdev(cart3_fprs):.2f}",
        "calibrated_70b_gated_cart_macro_f1": f"{statistics.mean(gated_f1s):.2f} +/- {statistics.stdev(gated_f1s):.2f}",
        "calibrated_70b_gated_cart_fpr": f"{statistics.mean(gated_fprs):.2f} +/- {statistics.stdev(gated_fprs):.2f}",
        "calibrated_70b_sparse_scorer_macro_f1": f"{statistics.mean(sparse_v1_f1s):.2f} +/- {statistics.stdev(sparse_v1_f1s):.2f}",
        "calibrated_70b_sparse_scorer_fpr": f"{statistics.mean(sparse_v1_fprs):.2f} +/- {statistics.stdev(sparse_v1_fprs):.2f}",
        "paired_test_sparse70b_vs_cart3": paired_seed_tests(sparse_v1_f1s, cart3_f1s),
    }
    print(f"  Original 70B V1 rules ({v1_tot}): mean clauses={res['v1_mean_clauses']}, mean TP={res['v1_mean_tp_support']}, cross-seed CE={res['v1_cross_seed_ce_pct']}%")
    print(f"  Calibrated+Pruned 70B ({v2_tot} unique): mean clauses={res['v2_mean_clauses']}, mean TP={res['v2_mean_tp_support']}, cross-seed CE={res['v2_cross_seed_ce_pct']}%")
    print(f"  5-seed Macro-F1: CART(d=3)={res['cart3_5seed_macro_f1']} | Gated-70B+CART={res['calibrated_70b_gated_cart_macro_f1']} | Sparse-70B-V2={res['calibrated_70b_sparse_scorer_macro_f1']}")
    print(f"  5-seed FPR:      CART(d=3)={res['cart3_5seed_fpr']} | Gated-70B+CART={res['calibrated_70b_gated_cart_fpr']} | Sparse-70B-V2={res['calibrated_70b_sparse_scorer_fpr']}")
    return res


def run_benchmark_suite(
    title: str,
    mem_pool: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    per_class: int = 16,
    target_prior: float | None = None,
    include_ripper: bool = True,
    include_trustee: bool = True,
    include_blind_ratios: bool = True,
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    classes = ["BENIGN", "MALICIOUS"]
    y_true = [r["label"] for r in test_rows]
    per_method_metrics: dict[str, list[dict[str, Any]]] = {}
    rule_stats_list: list[dict[str, Any]] = []

    for s in seeds:
        mem_rows = sample_seed_memory(mem_pool, s, per_class=per_class, classes=classes)

        # 1. All classical + symbolic + retrieval baselines
        base = run_classical_baselines(
            mem_rows,
            test_rows,
            seed=s,
            target_prior=target_prior,
            include_ripper=include_ripper,
            include_trustee=include_trustee,
            include_blind_ratios=include_blind_ratios,
        )
        for name, (preds, probs) in base.items():
            m = classification_metrics(y_true, preds, probs[:, 1], classes=classes)
            per_method_metrics.setdefault(name, []).append(m)

        # 2. VLEG-CR v2 Sequential-Covering Relational Rule Induction
        rules, r_stats = induce_covering_rules(
            mem_rows,
            dataset="unsw",
            proposer="relational_covering",
            max_rules_per_class=6,
            max_clauses=3,
            max_ce=0,
            fp_penalty=2.0,
        )
        rule_stats_list.append(r_stats)

        # 2a. VLEG-CR v2 Precision-Gated Hybrid (+ CART d=3 fallback)
        _, cart_probs = base["CART (depth=3)"]
        hyb = VLEGCRPrecisionGatedHybrid(
            rules=rules,
            fallback_predict_proba=lambda rows, probs=cart_probs: probs,
            classes=classes,
            min_wilson_lcb=0.62,
            min_malicious_posterior=0.70,
            train_prior=0.5,
            target_prior=target_prior if target_prior is not None else 0.5,
        )
        h_preds, h_probs, h_meta = hyb.predict_with_audit(test_rows)
        m_h = classification_metrics(y_true, h_preds, h_probs[:, 1], classes=classes)
        m_h["rule_cov"] = h_meta["rule_coverage_pct"]
        per_method_metrics.setdefault("VLEG-CR v2 (Gated + CART)", []).append(m_h)

        # 2b. VLEG-CR v2 Relational-Augmented Shallow Tree (depth=3, 0 LLM)
        rtree = VLEGCRRelationalTree(dataset="unsw", max_depth=3, min_samples_leaf=2, random_state=s, cv_select=True)
        rtree.fit(mem_rows, compiled_rules=rules)
        rt_probs = rtree.predict_proba(test_rows, target_prior=target_prior)
        rt_preds = rtree.predict(test_rows, target_prior=target_prior)
        per_method_metrics.setdefault("VLEG-CR v2 Relational-Tree (d=3)", []).append(
            classification_metrics(y_true, rt_preds, rt_probs[:, 1], classes=classes)
        )

        # 2c. VLEG-CR v2 Sparse Rule Scorer (auditable RuleFit-style linear rule ensemble, 0 LLM)
        scorer = VLEGCRSparseRuleScorer(dataset="unsw", random_state=s).fit(mem_rows, compiled_rules=rules)
        sc_probs = scorer.predict_proba(test_rows, target_prior=target_prior)
        sc_preds = scorer.predict(test_rows, target_prior=target_prior)
        per_method_metrics.setdefault("VLEG-CR v2 Sparse-Rule-Scorer", []).append(
            classification_metrics(y_true, sc_preds, sc_probs[:, 1], classes=classes)
        )

        # 2d. Unified VLEG-CR-NS v2 (Compiled Relational Rules + Relational-Gower + Relational-Tree)
        ns_v2 = VLEGCRNeuroSymbolicV2(dataset="unsw", max_depth=3, k_neighbors=5, random_state=s).fit(
            mem_rows, compiled_rules=rules
        )
        ns_preds, ns_probs, _ = ns_v2.predict_with_audit(test_rows, target_prior=target_prior)
        per_method_metrics.setdefault("VLEG-CR-NS v2 (Unified)", []).append(
            classification_metrics(y_true, ns_preds, ns_probs[:, 1], classes=classes)
        )

    summary_table = {name: summarize_seed_runs(mlist) for name, mlist in per_method_metrics.items()}
    cart_f1s = [m["macro_f1"] for m in per_method_metrics["CART (depth=3)"]]
    cart_aucs = [m["roc_auc"] for m in per_method_metrics["CART (depth=3)"]]
    cart_r5 = [m["recall_at_fpr_5"] for m in per_method_metrics["CART (depth=3)"]]

    print(f"  {'Method':34s} | {'Macro-F1':15s} | {'Recall':15s} | {'FPR':15s} | {'ROC-AUC':15s} | {'Rec@FPR<=5%':15s}")
    print("  " + "-" * 120)
    for name, summ in summary_table.items():
        print(
            f"  {name:34s} | {summ.get('macro_f1','-'):15s} | {summ.get('attack_recall','-'):15s} | "
            f"{summ.get('fpr','-'):15s} | {summ.get('roc_auc','-'):15s} | {summ.get('recall_at_fpr_5','-'):15s}"
        )

    tests_vs_cart: dict[str, Any] = {}
    for target_name in (
        "VLEG-CR v2 (Gated + CART)",
        "VLEG-CR v2 Relational-Tree (d=3)",
        "VLEG-CR v2 Sparse-Rule-Scorer",
        "VLEG-CR-NS v2 (Unified)",
    ):
        f1s = [m["macro_f1"] for m in per_method_metrics[target_name]]
        aucs = [m["roc_auc"] for m in per_method_metrics[target_name]]
        r5s = [m["recall_at_fpr_5"] for m in per_method_metrics[target_name]]
        tests_vs_cart[target_name] = {
            "macro_f1_vs_cart3": paired_seed_tests(f1s, cart_f1s),
            "roc_auc_vs_cart3": paired_seed_tests(aucs, cart_aucs),
            "rec_at_fpr5_vs_cart3": paired_seed_tests(r5s, cart_r5),
        }
        tf1 = tests_vs_cart[target_name]["macro_f1_vs_cart3"]
        tauc = tests_vs_cart[target_name]["roc_auc_vs_cart3"]
        tr5 = tests_vs_cart[target_name]["rec_at_fpr5_vs_cart3"]
        print(
            f"  >> Paired vs CART(d=3) [{target_name}]: "
            f"dF1={tf1['mean_delta']:+.2f}pp (W/T/L={tf1['wins_ties_losses']}, wilcoxon p={tf1['wilcoxon_p']:.4f}) | "
            f"dAUC={tauc['mean_delta']:+.2f}pp (p={tauc['wilcoxon_p']:.4f}) | "
            f"dRec@5%={tr5['mean_delta']:+.2f}pp (p={tr5['wilcoxon_p']:.4f})"
        )

    mean_rules = statistics.mean(x["rules"] for x in rule_stats_list)
    mean_rel = statistics.mean(x["relational_rules"] for x in rule_stats_list)
    mean_cl = statistics.mean(x["mean_clauses"] for x in rule_stats_list)
    mean_sec = statistics.mean(x["seconds"] for x in rule_stats_list)
    print(f"  >> Covering Induction Stats: mean rules={mean_rules:.1f} (relational={mean_rel:.1f}), mean clauses={mean_cl:.2f}, CPU time={mean_sec:.2f}s/seed")

    return {
        "summary": summary_table,
        "paired_vs_cart3": tests_vs_cart,
        "induction_stats": {
            "mean_rules": round(mean_rules, 2),
            "mean_relational_rules": round(mean_rel, 2),
            "mean_clauses": round(mean_cl, 2),
            "mean_cpu_seconds": round(mean_sec, 3),
        },
    }


def run_exp_d_prior_shift(mem_pool: Sequence[dict[str, Any]], test_pool: Sequence[dict[str, Any]], label: str) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"EXP D: Realistic SOC Prior Shift & Low-FPR Triage ({label})")
    print("=" * 78)
    out: dict[str, Any] = {}
    for prior in (0.05, 0.10, 0.337):
        sub_test = subsample_by_prior(test_pool[100:], target_attack_prior=prior, n_total=1000, seed=20261101)
        y_true = [r["label"] for r in sub_test]
        stats_by_cfg: dict[str, list[dict[str, Any]]] = {}
        for s in SEEDS_10:
            mem_rows = sample_seed_memory(mem_pool, s, per_class=16)
            base = run_classical_baselines(mem_rows, sub_test, seed=s, target_prior=None, include_ripper=False, include_trustee=False, include_blind_ratios=False)
            base_cal = run_classical_baselines(mem_rows, sub_test, seed=s, target_prior=prior, include_ripper=False, include_trustee=False, include_blind_ratios=False)
            rules, _ = induce_covering_rules(mem_rows, dataset="unsw", proposer="relational_covering", max_rules_per_class=6, max_clauses=3)
            scorer = VLEGCRSparseRuleScorer(dataset="unsw", random_state=s).fit(mem_rows, compiled_rules=rules)
            rtree = VLEGCRRelationalTree(dataset="unsw", max_depth=3, random_state=s).fit(mem_rows, compiled_rules=rules)

            # Uncalibrated CART (50/50)
            p_c_lbl, p_c_prob = base["CART (depth=3)"]
            stats_by_cfg.setdefault("CART (uncalibrated 50/50)", []).append(classification_metrics(y_true, p_c_lbl, p_c_prob[:, 1], ["BENIGN", "MALICIOUS"]))
            # Prior-calibrated CART
            p_cc_lbl, p_cc_prob = base_cal["CART (depth=3)"]
            stats_by_cfg.setdefault("CART (prior-calibrated)", []).append(classification_metrics(y_true, p_cc_lbl, p_cc_prob[:, 1], ["BENIGN", "MALICIOUS"]))
            # Prior-calibrated RF
            p_rf_lbl, p_rf_prob = base_cal["Random Forest (200)"]
            stats_by_cfg.setdefault("RF (prior-calibrated)", []).append(classification_metrics(y_true, p_rf_lbl, p_rf_prob[:, 1], ["BENIGN", "MALICIOUS"]))
            # Prior-calibrated VLEG-CR v2 Relational-Tree
            rt_prob = rtree.predict_proba(sub_test, target_prior=prior)
            rt_lbl = rtree.predict(sub_test, target_prior=prior)
            stats_by_cfg.setdefault("VLEG-CR v2 Rel-Tree (prior-cal)", []).append(classification_metrics(y_true, rt_lbl, rt_prob[:, 1], ["BENIGN", "MALICIOUS"]))
            # Prior-calibrated VLEG-CR v2 Sparse-Rule-Scorer
            sc_prob = scorer.predict_proba(sub_test, target_prior=prior)
            sc_lbl = scorer.predict(sub_test, target_prior=prior)
            stats_by_cfg.setdefault("VLEG-CR v2 Sparse-Rule (prior-cal)", []).append(classification_metrics(y_true, sc_lbl, sc_prob[:, 1], ["BENIGN", "MALICIOUS"]))
            # Strict SOC low-FPR operating point (posterior >= 0.75)
            sc_strict = scorer.predict(sub_test, target_prior=prior, malicious_threshold=0.75)
            stats_by_cfg.setdefault("VLEG-CR v2 Sparse-Rule (SOC p>=0.75)", []).append(classification_metrics(y_true, sc_strict, sc_prob[:, 1], ["BENIGN", "MALICIOUS"]))

        out[f"prior_{int(round(prior*100))}pct"] = {k: summarize_seed_runs(v) for k, v in stats_by_cfg.items()}
        print(f"\n  --- Target Attack Prior = {prior*100:.1f}% (n={len(sub_test)}) ---")
        for k, summ in out[f"prior_{int(round(prior*100))}pct"].items():
            print(f"    {k:38s} | Macro-F1={summ['macro_f1']:15s} | Rec={summ['attack_recall']:15s} | FPR={summ['fpr']:15s} | PR-AUC={summ['pr_auc']:15s}")
    return out


def run_exp_e_scaling_and_multiclass(
    mem_pool_28: Sequence[dict[str, Any]],
    test_28: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP E1: Support-Bank Scalability N in {16, 32, 64, 128, 256} (28-feat intrinsic)")
    print("=" * 78)
    test_1000 = test_28[100:1100]
    y_true = [r["label"] for r in test_1000]
    scaling_out: dict[str, Any] = {}
    for N in (16, 32, 64, 128, 256):
        per_cls = N // 2
        cart_f1, rf_f1, rt_f1, sp_f1 = [], [], [], []
        cart_fpr, sp_fpr = [], []
        n_rules_list, sec_list = [], []
        for s in SEEDS_5:
            mem_rows = sample_seed_memory(mem_pool_28, s, per_class=per_cls)
            base = run_classical_baselines(mem_rows, test_1000, seed=s, include_ripper=False, include_trustee=False, include_blind_ratios=False)
            rules, r_stats = induce_covering_rules(mem_rows, dataset="unsw", proposer="relational_covering", max_rules_per_class=6, max_clauses=3)
            rtree = VLEGCRRelationalTree(dataset="unsw", max_depth=3, random_state=s).fit(mem_rows, compiled_rules=rules)
            scorer = VLEGCRSparseRuleScorer(dataset="unsw", random_state=s).fit(mem_rows, compiled_rules=rules)

            mc = classification_metrics(y_true, base["CART (depth=3)"][0], base["CART (depth=3)"][1][:, 1], ["BENIGN", "MALICIOUS"])
            mrf = classification_metrics(y_true, base["Random Forest (200)"][0], base["Random Forest (200)"][1][:, 1], ["BENIGN", "MALICIOUS"])
            mrt = classification_metrics(y_true, rtree.predict(test_1000), rtree.predict_proba(test_1000)[:, 1], ["BENIGN", "MALICIOUS"])
            msp = classification_metrics(y_true, scorer.predict(test_1000), scorer.predict_proba(test_1000)[:, 1], ["BENIGN", "MALICIOUS"])
            cart_f1.append(mc["macro_f1"]); cart_fpr.append(mc["fpr"])
            rf_f1.append(mrf["macro_f1"])
            rt_f1.append(mrt["macro_f1"])
            sp_f1.append(msp["macro_f1"]); sp_fpr.append(msp["fpr"])
            n_rules_list.append(r_stats["rules"])
            sec_list.append(r_stats["seconds"])

        scaling_out[f"N={N}"] = {
            "CART_d3_F1": f"{statistics.mean(cart_f1):.2f} +/- {statistics.stdev(cart_f1):.2f}",
            "RF_F1": f"{statistics.mean(rf_f1):.2f} +/- {statistics.stdev(rf_f1):.2f}",
            "VLEG_CR_v2_RelTree_F1": f"{statistics.mean(rt_f1):.2f} +/- {statistics.stdev(rt_f1):.2f}",
            "VLEG_CR_v2_SparseRule_F1": f"{statistics.mean(sp_f1):.2f} +/- {statistics.stdev(sp_f1):.2f}",
            "CART_d3_FPR": f"{statistics.mean(cart_fpr):.2f}%",
            "VLEG_CR_v2_SparseRule_FPR": f"{statistics.mean(sp_fpr):.2f}%",
            "mean_rules_M": round(statistics.mean(n_rules_list), 1),
            "mean_induction_s": round(statistics.mean(sec_list), 2),
        }
        r = scaling_out[f"N={N}"]
        print(
            f"  N={N:3d} | Rules M={r['mean_rules_M']:4.1f} ({r['mean_induction_s']:4.2f}s) | "
            f"CART(d=3)={r['CART_d3_F1']:14s} | RF={r['RF_F1']:14s} | "
            f"Rel-Tree={r['VLEG_CR_v2_RelTree_F1']:14s} | Sparse-Rule={r['VLEG_CR_v2_SparseRule_F1']:14s} (FPR {r['VLEG_CR_v2_SparseRule_FPR']})"
        )

    print("\n" + "=" * 78)
    print("EXP E2: Multi-Class Attack Categorization (6 classes, 28-feat intrinsic, N=96)")
    print("=" * 78)
    mc_classes = ("Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance")
    mc_mem_pool, mc_test_pool, mc_audit = load_unsw_dedup(UNSW_FEATURES_INTRINSIC_28, multiclass_labels=mc_classes)
    mc_test_1000 = mc_test_pool[:1000]
    y_mc = [r["label"] for r in mc_test_1000]

    mc_res: dict[str, list[dict[str, Any]]] = {}
    for s in SEEDS_5:
        mem_rows = sample_seed_memory(mc_mem_pool, s, per_class=16, classes=mc_classes)
        base = run_classical_baselines(mem_rows, mc_test_1000, seed=s, include_ripper=False, include_trustee=True, include_blind_ratios=True)
        for name, (preds, _) in base.items():
            mc_res.setdefault(name, []).append(classification_metrics(y_mc, preds, classes=sorted(mc_classes)))
        rules, _ = induce_covering_rules(mem_rows, dataset="unsw", proposer="relational_covering", max_rules_per_class=4, max_clauses=3)
        rtree = VLEGCRRelationalTree(dataset="unsw", max_depth=4, random_state=s).fit(mem_rows, compiled_rules=rules)
        scorer = VLEGCRSparseRuleScorer(dataset="unsw", random_state=s).fit(mem_rows, compiled_rules=rules)
        mc_res.setdefault("VLEG-CR v2 Rel-Tree (d=4)", []).append(classification_metrics(y_mc, rtree.predict(mc_test_1000), classes=sorted(mc_classes)))
        mc_res.setdefault("VLEG-CR v2 Sparse-Rule-Scorer", []).append(classification_metrics(y_mc, scorer.predict(mc_test_1000), classes=sorted(mc_classes)))

    mc_summary = {k: summarize_seed_runs(v) for k, v in mc_res.items()}
    for k, summ in mc_summary.items():
        print(f"  {k:34s} | Acc={summ['accuracy']:15s} | Macro-F1={summ['macro_f1']:15s}")

    return {"scaling": scaling_out, "multiclass_6cls": mc_summary, "multiclass_audit": mc_audit}


def main() -> None:
    t_all = time.perf_counter()
    print("Loading & deduplicating UNSW-NB15 across 3 feature schemas (19, 28-intrinsic, 42-all)...")
    mem_19, test_19, audit_19 = load_unsw_dedup(UNSW_FEATURES_19)
    mem_28, test_28, audit_28 = load_unsw_dedup(UNSW_FEATURES_INTRINSIC_28)
    mem_42, test_42, audit_42 = load_unsw_dedup(UNSW_FEATURES_ALL_42)

    print("\n--- Deduplication & Class Distribution Audit (R4 #11 & #12) ---")
    for tag, aud in [("19-feat (legacy)", audit_19), ("28-feat (non-leaky intrinsic)", audit_28), ("42-feat (full incl. ct_*)", audit_42)]:
        mc = aud["memory_cleaning"]
        tc = aud["test_cleaning"]
        print(
            f"  {tag:30s} | Train: {mc['raw_rows']} -> {mc['retained_rows']} ({mc['retained_class_counts']}) | "
            f"Test: {tc['raw_rows']} -> {aud['final_test_pool']} ({aud['final_test_pool_classes']})"
        )

    test_19_1000 = test_19[100:1100]
    test_28_1000 = test_28[100:1100]
    test_42_1000 = test_42[100:1100]

    summary: dict[str, Any] = {
        "feature_dedup_audit": {"19_feat": audit_19, "28_intrinsic": audit_28, "42_all": audit_42},
    }

    summary["exp_a_v1_70b_upgrade"] = run_exp_a_v1_upgrade(mem_19, test_19_1000)

    summary["exp_b_19feat_10seed"] = run_benchmark_suite(
        "EXP B: 10-Seed Benchmark on Legacy 19-Feature Deduplicated UNSW-NB15 (N=32)",
        mem_19, test_19_1000, seeds=SEEDS_10, per_class=16,
    )

    summary["exp_c_28feat_intrinsic_10seed"] = run_benchmark_suite(
        "EXP C1: 10-Seed Benchmark on 28-Feature Non-Leaky Intrinsic UNSW-NB15 (N=32)",
        mem_28, test_28_1000, seeds=SEEDS_10, per_class=16,
    )

    summary["exp_c_42feat_all_10seed"] = run_benchmark_suite(
        "EXP C2: 10-Seed Ablation on All 42 UNSW-NB15 Features (incl. ct_* windows, N=32)",
        mem_42, test_42_1000, seeds=SEEDS_10, per_class=16,
        include_ripper=False, include_trustee=False, include_blind_ratios=False,
    )

    summary["exp_d_prior_shift_19feat"] = run_exp_d_prior_shift(mem_19, test_19, "19-feature")
    summary["exp_d_prior_shift_28feat"] = run_exp_d_prior_shift(mem_28, test_28, "28-feature intrinsic")
    summary["exp_e_scaling_multiclass"] = run_exp_e_scaling_and_multiclass(mem_28, test_28)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nAll PoC experiments completed in {time.perf_counter() - t_all:.1f}s. Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
