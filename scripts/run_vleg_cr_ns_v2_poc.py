"""Fast end-to-end validation of unified VLEG-CR-NS v2 (Rules + Relational-Gower + Rel-Tree).

Tests VLEGCRNeuroSymbolicV2 against CART (d=3, unconstrained), RF, GBDT,
and Gower-kNN across:
  1. Saved 5-seed Llama-3.3-70B rules (exact CMC submission seeds)
  2. 10-seed 19-feature deduplicated UNSW-NB15 (N=32) with paired Wilcoxon & t-test
  3. 10-seed 28-feature non-leaky intrinsic UNSW-NB15 (N=32) with paired Wilcoxon & t-test
  4. Prior-shifted SOC triage (5%, 10%, 33.7% attack prior) with low-FPR calibration
  5. Support-bank scaling N in {16, 32, 64, 128, 256}
  6. 6-class UNSW-NB15 attack categorization
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_vleg_cr_v2_poc import (
    SEEDS_5,
    SEEDS_10,
    V1_CKPT_DIR,
    load_unsw_dedup,
    sample_seed_memory,
)
from traffic.vleg_cr_v2.baselines import run_classical_baselines
from traffic.vleg_cr_v2.induction import induce_covering_rules, upgrade_v1_checkpoint_rules
from traffic.vleg_cr_v2.metrics import (
    classification_metrics,
    paired_seed_tests,
    subsample_by_prior,
    summarize_seed_runs,
)
from traffic.vleg_cr_v2.models import (
    RelationalGowerClassifier,
    VLEGCRNeuroSymbolicV2,
    VLEGCRRelationalTree,
)
from traffic.vleg_cr_v2.relational_features import (
    UNSW_FEATURES_19,
    UNSW_FEATURES_INTRINSIC_28,
)

OUT_PATH = REPO_ROOT / "results" / "vleg_cr_ns_v2_unified_poc.json"


def eval_suite(title, mem_pool, test_rows, seeds, per_class=16, target_prior=None, v1_ckpt_mode=False):
    print(f"\n{'='*80}\n{title}\n{'='*80}", flush=True)
    classes = ["BENIGN", "MALICIOUS"]
    y_true = [r["label"] for r in test_rows]
    res = {}

    for s in seeds:
        mem_rows = sample_seed_memory(mem_pool, s, per_class=per_class, classes=classes)
        base = run_classical_baselines(
            mem_rows, test_rows, seed=s, target_prior=target_prior,
            include_ripper=False, include_trustee=False, include_blind_ratios=True,
        )
        for name, (preds, probs) in base.items():
            res.setdefault(name, []).append(classification_metrics(y_true, preds, probs[:, 1], classes=classes))

        if v1_ckpt_mode:
            ckpt = json.loads((V1_CKPT_DIR / f"formal_{s}" / "checkpoint_cr.json").read_text())
            _, rules = upgrade_v1_checkpoint_rules(ckpt, mem_rows, max_ce=0, fp_penalty=2.0)
        else:
            rules, _ = induce_covering_rules(
                mem_rows, dataset="unsw", proposer="relational_covering",
                max_rules_per_class=6, max_clauses=3, max_ce=0, fp_penalty=2.0,
            )

        # Pure Relational-Gower (k=5) ablation
        rg = RelationalGowerClassifier(dataset="unsw", k=5).fit(mem_rows)
        rg_p = rg.predict_proba(test_rows, target_prior=target_prior)
        rg_l = ["MALICIOUS" if p >= 0.5 else "BENIGN" for p in rg_p[:, 1]]
        res.setdefault("Rel-Gower Retrieval (k=5)", []).append(classification_metrics(y_true, rg_l, rg_p[:, 1], classes=classes))

        # Relational-Tree (d=3)
        rt = VLEGCRRelationalTree(dataset="unsw", max_depth=3, random_state=s).fit(mem_rows, compiled_rules=rules)
        rt_p = rt.predict_proba(test_rows, target_prior=target_prior)
        rt_l = rt.predict(test_rows, target_prior=target_prior)
        res.setdefault("VLEG-CR v2 Rel-Tree (d=3)", []).append(classification_metrics(y_true, rt_l, rt_p[:, 1], classes=classes))

        # Unified VLEG-CR-NS v2 (Rules + Rel-Gower + Rel-Tree)
        ns = VLEGCRNeuroSymbolicV2(dataset="unsw", max_depth=3, k_neighbors=5, random_state=s).fit(mem_rows, compiled_rules=rules)
        ns_l, ns_p, _ = ns.predict_with_audit(test_rows, target_prior=target_prior)
        res.setdefault("VLEG-CR-NS v2 (Unified)", []).append(classification_metrics(y_true, ns_l, ns_p[:, 1], classes=classes))

        # Prior-calibrated Unified VLEG-CR-NS v2 (if natural 33.7% test prior known/estimated)
        if target_prior is None:
            ns_l_cal, ns_p_cal, _ = ns.predict_with_audit(test_rows, target_prior=0.337)
            res.setdefault("VLEG-CR-NS v2 (Prior-Cal 33.7%)", []).append(
                classification_metrics(y_true, ns_l_cal, ns_p_cal[:, 1], classes=classes)
            )

    summ = {k: summarize_seed_runs(v) for k, v in res.items()}
    print(f"  {'Method':34s} | {'Macro-F1':15s} | {'Recall':15s} | {'FPR':15s} | {'ROC-AUC':15s} | {'Rec@FPR<=5%':15s}")
    print("  " + "-" * 120)
    for k, sdict in summ.items():
        print(
            f"  {k:34s} | {sdict.get('macro_f1','-'):15s} | {sdict.get('attack_recall','-'):15s} | "
            f"{sdict.get('fpr','-'):15s} | {sdict.get('roc_auc','-'):15s} | {sdict.get('recall_at_fpr_5','-'):15s}"
        )

    tests = {}
    for comp in ("CART (depth=3)", "Random Forest (200)", "GBDT"):
        for target in ("VLEG-CR-NS v2 (Unified)", "VLEG-CR-NS v2 (Prior-Cal 33.7%)"):
            if target not in res:
                continue
            tf1 = paired_seed_tests([m["macro_f1"] for m in res[target]], [m["macro_f1"] for m in res[comp]])
            tauc = paired_seed_tests([m["roc_auc"] for m in res[target]], [m["roc_auc"] for m in res[comp]])
            tr5 = paired_seed_tests([m["recall_at_fpr_5"] for m in res[target]], [m["recall_at_fpr_5"] for m in res[comp]])
            tests[f"{target} vs {comp}"] = {"f1": tf1, "auc": tauc, "rec_at_fpr5": tr5}
            print(
                f"  >> {target} vs {comp}: "
                f"dF1={tf1['mean_delta']:+.2f}pp (W/T/L={tf1['wins_ties_losses']}, wilcoxon p={tf1['wilcoxon_p']:.4f}, t p={tf1['ttest_p']:.4f}) | "
                f"dAUC={tauc['mean_delta']:+.2f}pp (p={tauc['wilcoxon_p']:.4f}) | "
                f"dRec@5%={tr5['mean_delta']:+.2f}pp (p={tr5['wilcoxon_p']:.4f})"
            )
    return {"summary": summ, "paired_tests": tests}


def main():
    t0 = time.perf_counter()
    mem_19, test_19, _ = load_unsw_dedup(UNSW_FEATURES_19)
    mem_28, test_28, _ = load_unsw_dedup(UNSW_FEATURES_INTRINSIC_28)

    out = {}
    # 1. Exact 5 formal seeds using the REAL saved Llama-3.3-70B rules!
    out["saved_70b_5seed_19feat"] = eval_suite(
        "1. REAL Saved Llama-3.3-70B Rules (Calibrated+Pruned) -> Unified VLEG-CR-NS v2 (5 Formal Seeds, 19-feat)",
        mem_19, test_19[100:1100], SEEDS_5, per_class=16, v1_ckpt_mode=True,
    )
    # 2. 10-seed legacy 19-feature
    out["covering_10seed_19feat"] = eval_suite(
        "2. 10-Seed Benchmark on Legacy 19-Feature UNSW-NB15 (N=32)",
        mem_19, test_19[100:1100], SEEDS_10, per_class=16,
    )
    # 3. 10-seed 28-feature non-leaky intrinsic
    out["covering_10seed_28feat"] = eval_suite(
        "3. 10-Seed Benchmark on 28-Feature Non-Leaky Intrinsic UNSW-NB15 (N=32)",
        mem_28, test_28[100:1100], SEEDS_10, per_class=16,
    )

    # 4. Prior-shifted realistic SOC triage (5% and 10% attack prior, 28-feat)
    print("\n" + "=" * 80 + "\n4. Realistic SOC Prior Shift (5% & 10% Attack Prior, 28-feat, 10 seeds)\n" + "=" * 80, flush=True)
    ps_out = {}
    for prior in (0.05, 0.10):
        sub = subsample_by_prior(test_28[100:], target_attack_prior=prior, n_total=1000, seed=20261101)
        y_t = [r["label"] for r in sub]
        acc_m = {}
        for s in SEEDS_10:
            mem = sample_seed_memory(mem_28, s, 16)
            base_u = run_classical_baselines(mem, sub, s, target_prior=None, include_ripper=False, include_trustee=False, include_blind_ratios=False)
            base_c = run_classical_baselines(mem, sub, s, target_prior=prior, include_ripper=False, include_trustee=False, include_blind_ratios=False)
            rules, _ = induce_covering_rules(mem, dataset="unsw", max_rules_per_class=6, max_clauses=3)
            ns = VLEGCRNeuroSymbolicV2(dataset="unsw", max_depth=3, k_neighbors=5, random_state=s).fit(mem, compiled_rules=rules)

            acc_m.setdefault("CART (uncalibrated 50/50)", []).append(classification_metrics(y_t, base_u["CART (depth=3)"][0], base_u["CART (depth=3)"][1][:, 1], ["BENIGN", "MALICIOUS"]))
            acc_m.setdefault("CART (prior-calibrated)", []).append(classification_metrics(y_t, base_c["CART (depth=3)"][0], base_c["CART (depth=3)"][1][:, 1], ["BENIGN", "MALICIOUS"]))
            acc_m.setdefault("RF (prior-calibrated)", []).append(classification_metrics(y_t, base_c["Random Forest (200)"][0], base_c["Random Forest (200)"][1][:, 1], ["BENIGN", "MALICIOUS"]))
            l_cal, p_cal, _ = ns.predict_with_audit(sub, target_prior=prior, malicious_threshold=0.5)
            acc_m.setdefault("VLEG-CR-NS v2 (prior-cal p>=0.5)", []).append(classification_metrics(y_t, l_cal, p_cal[:, 1], ["BENIGN", "MALICIOUS"]))
            l_soc, _, _ = ns.predict_with_audit(sub, target_prior=prior, malicious_threshold=0.65)
            acc_m.setdefault("VLEG-CR-NS v2 (SOC p>=0.65)", []).append(classification_metrics(y_t, l_soc, p_cal[:, 1], ["BENIGN", "MALICIOUS"]))

        ps_out[f"prior_{int(prior*100)}pct"] = {k: summarize_seed_runs(v) for k, v in acc_m.items()}
        print(f"  --- Target Prior = {prior*100:.0f}% ---")
        for k, sd in ps_out[f"prior_{int(prior*100)}pct"].items():
            print(f"    {k:34s} | Macro-F1={sd['macro_f1']:15s} | Rec={sd['attack_recall']:15s} | FPR={sd['fpr']:15s} | PR-AUC={sd['pr_auc']:15s}")
    out["prior_shift_28feat"] = ps_out

    # 5. Scaling N in {16, 32, 64, 128, 256} + Multi-class (6 classes)
    print("\n" + "=" * 80 + "\n5. Scalability N in {16, 32, 64, 128, 256} (28-feat, 5 seeds)\n" + "=" * 80, flush=True)
    sc_out = {}
    t_rows = test_28[100:1100]
    y_t = [r["label"] for r in t_rows]
    for N in (16, 32, 64, 128, 256):
        c_f1, rf_f1, ns_f1, nscal_f1 = [], [], [], []
        c_fpr, nscal_fpr, m_rules, m_sec = [], [], [], []
        for s in SEEDS_5:
            mem = sample_seed_memory(mem_28, s, N // 2)
            base = run_classical_baselines(mem, t_rows, s, include_ripper=False, include_trustee=False, include_blind_ratios=False)
            rules, r_st = induce_covering_rules(mem, dataset="unsw", max_rules_per_class=6, max_clauses=3)
            ns = VLEGCRNeuroSymbolicV2(dataset="unsw", max_depth=3, k_neighbors=5, random_state=s).fit(mem, compiled_rules=rules)
            l_u, p_u, _ = ns.predict_with_audit(t_rows, target_prior=None)
            l_c, p_c, _ = ns.predict_with_audit(t_rows, target_prior=0.337)

            mc = classification_metrics(y_t, base["CART (depth=3)"][0], base["CART (depth=3)"][1][:, 1], ["BENIGN", "MALICIOUS"])
            mrf = classification_metrics(y_t, base["Random Forest (200)"][0], base["Random Forest (200)"][1][:, 1], ["BENIGN", "MALICIOUS"])
            mns = classification_metrics(y_t, l_u, p_u[:, 1], ["BENIGN", "MALICIOUS"])
            mnsc = classification_metrics(y_t, l_c, p_c[:, 1], ["BENIGN", "MALICIOUS"])
            c_f1.append(mc["macro_f1"]); c_fpr.append(mc["fpr"])
            rf_f1.append(mrf["macro_f1"])
            ns_f1.append(mns["macro_f1"])
            nscal_f1.append(mnsc["macro_f1"]); nscal_fpr.append(mnsc["fpr"])
            m_rules.append(r_st["rules"]); m_sec.append(r_st["seconds"])
        sc_out[f"N={N}"] = {
            "rules_M": round(statistics.mean(m_rules), 1),
            "cpu_s": round(statistics.mean(m_sec), 2),
            "CART_d3_F1": f"{statistics.mean(c_f1):.2f} +/- {statistics.stdev(c_f1):.2f}",
            "RF_F1": f"{statistics.mean(rf_f1):.2f} +/- {statistics.stdev(rf_f1):.2f}",
            "NS_v2_F1": f"{statistics.mean(ns_f1):.2f} +/- {statistics.stdev(ns_f1):.2f}",
            "NS_v2_PriorCal_F1": f"{statistics.mean(nscal_f1):.2f} +/- {statistics.stdev(nscal_f1):.2f}",
            "CART_d3_FPR": f"{statistics.mean(c_fpr):.2f}%",
            "NS_v2_PriorCal_FPR": f"{statistics.mean(nscal_fpr):.2f}%",
        }
        r = sc_out[f"N={N}"]
        print(
            f"  N={N:3d} | M={r['rules_M']:4.1f} ({r['cpu_s']:4.2f}s) | CART(d=3)={r['CART_d3_F1']:14s} (FPR {r['CART_d3_FPR']}) | "
            f"RF={r['RF_F1']:14s} | NS-v2={r['NS_v2_F1']:14s} | NS-v2(Cal)={r['NS_v2_PriorCal_F1']:14s} (FPR {r['NS_v2_PriorCal_FPR']})"
        )
    out["scaling_28feat"] = sc_out

    # 6. Multi-class 6-category UNSW-NB15
    print("\n" + "=" * 80 + "\n6. Multi-Class Attack Categorization (6 classes, 28-feat, N=96, 5 seeds)\n" + "=" * 80, flush=True)
    mc_classes = ("Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance")
    mc_mem, mc_test, _ = load_unsw_dedup(UNSW_FEATURES_INTRINSIC_28, multiclass_labels=mc_classes)
    mc_t1000 = mc_test[:1000]
    y_mc = [r["label"] for r in mc_t1000]
    mc_res = {}
    for s in SEEDS_5:
        mem = sample_seed_memory(mc_mem, s, per_class=16, classes=mc_classes)
        base = run_classical_baselines(mem, mc_t1000, s, include_ripper=False, include_trustee=False, include_blind_ratios=True)
        for k, (preds, _) in base.items():
            mc_res.setdefault(k, []).append(classification_metrics(y_mc, preds, classes=sorted(mc_classes)))
        rules, _ = induce_covering_rules(mem, dataset="unsw", max_rules_per_class=4, max_clauses=3)
        ns = VLEGCRNeuroSymbolicV2(dataset="unsw", max_depth=4, k_neighbors=5, random_state=s).fit(mem, compiled_rules=rules)
        mc_res.setdefault("VLEG-CR-NS v2 (Unified)", []).append(classification_metrics(y_mc, ns.predict(mc_t1000), classes=sorted(mc_classes)))
    mc_summ = {k: summarize_seed_runs(v) for k, v in mc_res.items()}
    for k, sd in mc_summ.items():
        print(f"  {k:34s} | Acc={sd['accuracy']:15s} | Macro-F1={sd['macro_f1']:15s}")
    out["multiclass_6cls"] = mc_summ

    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nCompleted in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
