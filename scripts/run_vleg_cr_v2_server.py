"""Production dual-A800 server runner for VLEG-CR v2 (multi-model, multi-dataset).

Addresses all reviewer requirements for the full GPU resubmission experiments:
- Multi-model support (`--model llama3.3:70b`, `qwen2.5:72b`, `deepseek-r1:70b`, etc.)
- Optional cross-family verifier (`--verifier-model`, e.g., Llama generates, Qwen verifies)
- Multi-dataset support: `unsw_19`, `unsw_28` (non-leaky intrinsic), `unsw_42`, `cicids2017`
- Binary AND multi-class tasks (`--task binary | multiclass`)
- Scalable O(M) sequential-covering consolidation (`--per-class 8/16/32/64/128`)
- Real-traffic K_cr sensitivity (`--K-cr`)
- Resumable per-seed checkpoints (`seed_<S>_v2.json`; skips LLM calls on resume)
- True double-blind human-audit export (`human_audit_blind.csv` + separate
  `human_audit_answer_key.json`) comparing VLEG-CR v2 rules & relational tree
  against CART, RIPPER, and Trustee (addressing Reviewer 4 #17).

Example usage on the dual-A800 server:
  python3 -u scripts/run_vleg_cr_v2_server.py \
      --dataset unsw_28 --task binary --backend ollama \
      --train-csv data/private/UNSW_NB15_training-set.csv \
      --test-csv data/private/UNSW_NB15_testing-set.csv \
      --model llama3.3:70b --verifier-model qwen2.5:72b \
      --seeds 20261020,20261021,20261022,20261023,20261024,20261025,20261026,20261027,20261028,20261029 \
      --output results/vleg_cr_v2_unsw28_llama70b
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_vleg_cr_v2_poc import load_unsw_dedup, sample_seed_memory
from traffic.experiment import model_metadata, save_json, timed_call
from traffic.vleg_cr_v2.baselines import run_classical_baselines
from traffic.vleg_cr_v2.compiler import compile_rule
from traffic.vleg_cr_v2.induction import induce_covering_rules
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
    CICIDS2017_FEATURES_14,
    UNSW_FEATURES_19,
    UNSW_FEATURES_ALL_42,
    UNSW_FEATURES_INTRINSIC_28,
)


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_cicids_dedup(
    train_csv: Path,
    test_csv: Path,
    multiclass: bool = False,
    min_train_per_class: int = 16,
    allowed_classes: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deduplicated, conflict-free CICIDS2017 loader for binary & multi-class."""

    def _read_one(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: dict[str, str] = {}
        ambiguous: set[str] = set()
        occ: Counter[str] = Counter()
        raw_labels: Counter[str] = Counter()
        n_in = 0
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for src in reader:
                n_in += 1
                row = {str(k).strip(): (v or "").strip() for k, v in src.items() if k is not None}
                raw_lbl = row.get("Label", "")
                if not raw_lbl:
                    continue
                if multiclass:
                    lbl = raw_lbl
                    if allowed_classes is not None and lbl not in allowed_classes:
                        continue
                else:
                    lbl = "BENIGN" if raw_lbl.upper() == "BENIGN" else "MALICIOUS"
                raw_labels[lbl] += 1
                feats: dict[str, Any] = {}
                ok = True
                for k in CICIDS2017_FEATURES_14:
                    try:
                        fv = float(row[k])
                        if not math.isfinite(fv):
                            ok = False
                            break
                        feats[k] = fv
                    except (KeyError, ValueError):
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
                    "attack_category": raw_lbl,
                })
        rows = [r for r in rows if r["id"] not in ambiguous]
        stats = {
            "raw_rows": n_in,
            "raw_class_counts": dict(raw_labels),
            "ambiguous_groups": len(ambiguous),
            "ambiguous_rows_removed": sum(occ[k] for k in ambiguous),
            "duplicate_rows_removed": sum(n - 1 for k, n in occ.items() if k not in ambiguous),
            "retained_rows": len(rows),
            "retained_class_counts": dict(Counter(r["label"] for r in rows)),
        }
        return rows, stats

    mem_pool, mem_stats = _read_one(train_csv)
    test_pool, test_stats = _read_one(test_csv)
    mem_ids = {r["id"] for r in mem_pool}
    clean_test = [r for r in test_pool if r["id"] not in mem_ids]

    if multiclass:
        train_counts = Counter(r["label"] for r in mem_pool)
        test_counts = Counter(r["label"] for r in clean_test)
        viable = sorted(
            c for c, cnt in train_counts.items() if cnt >= min_train_per_class and test_counts.get(c, 0) >= 5
        )
        mem_pool = [r for r in mem_pool if r["label"] in viable]
        clean_test = [r for r in clean_test if r["label"] in viable]

    random.Random(0).shuffle(clean_test)
    audit = {
        "n_features": len(CICIDS2017_FEATURES_14),
        "memory_cleaning": mem_stats,
        "test_cleaning": test_stats,
        "cross_partition_removed": len(test_pool) - len(clean_test),
        "final_test_pool": len(clean_test),
        "final_test_pool_classes": dict(Counter(r["label"] for r in clean_test)),
    }
    return mem_pool, clean_test, audit


def collect_human_audit_items(
    seed: int,
    mem_rows: Sequence[dict[str, Any]],
    vleg_rules: Sequence[Any],
    rel_tree: VLEGCRRelationalTree,
) -> list[dict[str, Any]]:
    """Collect anonymized audit artifacts for one seed across VLEG-CR v2 and symbolic baselines."""
    enc = FlowEncoder().fit(mem_rows)
    classes = sorted({r["label"] for r in mem_rows})
    c2i = {c: i for i, c in enumerate(classes)}
    X_tr = enc.transform(mem_rows)
    y_tr = np.array([c2i[r["label"]] for r in mem_rows], dtype=np.int64)

    items: list[dict[str, Any]] = []
    for r in vleg_rules:
        items.append({
            "seed": seed,
            "source_method": "vleg_cr_v2",
            "predicted_class": r.label,
            "artifact_text": r.to_text(),
            "support_tp": r.metrics.tp if r.metrics else "",
            "support_fp": r.metrics.fp if r.metrics else "",
        })
    items.append({
        "seed": seed,
        "source_method": "vleg_cr_v2_relational_tree",
        "predicted_class": "ALL",
        "artifact_text": rel_tree.export_auditable_tree(),
        "support_tp": "",
        "support_fp": "",
    })

    cart3 = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X_tr, y_tr)
    items.append({
        "seed": seed,
        "source_method": "cart_depth3",
        "predicted_class": "ALL",
        "artifact_text": export_text(cart3, feature_names=enc.feature_names),
        "support_tp": "",
        "support_fp": "",
    })

    if set(classes) == {"BENIGN", "MALICIOUS"}:
        try:
            import wittgenstein as lw

            df_tr = pd.DataFrame(X_tr, columns=enc.feature_names)
            y_bin = (y_tr == classes.index("MALICIOUS")).astype(int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rip = lw.RIPPER(random_state=seed, verbosity=0)
                rip.fit(df_tr, y_bin)
            items.append({
                "seed": seed,
                "source_method": "ripper",
                "predicted_class": "MALICIOUS",
                "artifact_text": str(rip.ruleset_),
                "support_tp": "",
                "support_fp": "",
            })
        except Exception:
            pass

    try:
        from sklearn.ensemble import RandomForestClassifier
        from trustee import ClassificationTrustee

        rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(X_tr, y_tr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tr = ClassificationTrustee(expert=rf)
            tr.fit(X_tr, y_tr, num_iter=15, num_stability_iter=3, samples_size=0.7, max_depth=3, top_k=5, verbose=False)
            _, pruned_dt, _, _ = tr.explain(top_k=5)
        items.append({
            "seed": seed,
            "source_method": "trustee_depth3",
            "predicted_class": "ALL",
            "artifact_text": export_text(pruned_dt, feature_names=enc.feature_names),
            "support_tp": "",
            "support_fp": "",
        })
    except Exception:
        pass

    return items


def write_double_blind_human_audit(out_dir: Path, items: Sequence[dict[str, Any]], shuffle_seed: int = 20261020) -> None:
    """Write shuffled blind CSV (no method labels) + separate answer key JSON."""
    if not items:
        return
    shuffled = list(items)
    rng = random.Random(shuffle_seed + 999)
    rng.shuffle(shuffled)

    csv_rows = []
    answer_key: dict[str, str] = {}
    for idx, it in enumerate(shuffled, 1):
        aid = f"AUDIT_{it.get('seed', shuffle_seed)}_{idx:03d}"
        answer_key[aid] = it["source_method"]
        csv_rows.append({
            "audit_id": aid,
            "predicted_class": it["predicted_class"],
            "rule_text": it["artifact_text"],
            "support_tp": it["support_tp"],
            "support_fp": it["support_fp"],
            "rater1_readability_1to5": "",
            "rater1_protocol_plausibility_1to5": "",
            "rater1_soc_actionable_1to5": "",
            "rater2_readability_1to5": "",
            "rater2_protocol_plausibility_1to5": "",
            "rater2_soc_actionable_1to5": "",
            "notes": "",
        })

    out_csv = out_dir / "human_audit_blind.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    save_json(out_dir / "human_audit_answer_key.json", answer_key)


def export_double_blind_human_audit(
    out_dir: Path,
    seed: int,
    mem_rows: Sequence[dict[str, Any]],
    vleg_rules: Sequence[Any],
    rel_tree: VLEGCRRelationalTree,
) -> None:
    """Export true double-blind human audit CSV + separate answer key (Reviewer 4 #17)."""
    items = collect_human_audit_items(seed, mem_rows, vleg_rules, rel_tree)
    write_double_blind_human_audit(out_dir, items, shuffle_seed=seed)


def _restore_rules_from_ckpt(ckpt_data: dict[str, Any], mem_rows: Sequence[dict[str, Any]], classes: Sequence[str]):
    """Recompile rules from a saved seed checkpoint without re-calling Ollama."""
    restored = []
    sample_feats = mem_rows[0]["features"]
    for r_entry in ckpt_data.get("rules", []):
        rule, err = compile_rule(
            r_entry["text"],
            sample_feats,
            rows=mem_rows,
            valid_labels=classes,
            expected_label=r_entry["label"],
            calibrate=False,
            prune=False,
        )
        if rule is not None:
            restored.append(rule)
    return restored


def run_server_experiment(args: argparse.Namespace) -> dict[str, Any]:
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    ds_key = "cicids2017" if args.dataset == "cicids2017" else "unsw"
    mc_classes = ("Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance")

    if args.dataset == "cicids2017":
        mem_pool, test_pool, audit = load_cicids_dedup(
            args.train_csv,
            args.test_csv,
            multiclass=(args.task == "multiclass"),
            min_train_per_class=args.per_class,
        )
        classes = sorted({r["label"] for r in mem_pool}) if args.task == "multiclass" else ["BENIGN", "MALICIOUS"]
    else:
        feat_map = {
            "unsw_19": UNSW_FEATURES_19,
            "unsw_28": UNSW_FEATURES_INTRINSIC_28,
            "unsw_42": UNSW_FEATURES_ALL_42,
        }
        mem_pool, test_pool, audit = load_unsw_dedup(
            feat_map[args.dataset],
            multiclass_labels=mc_classes if args.task == "multiclass" else None,
            train_csv=args.train_csv,
            test_csv=args.test_csv,
        )
        classes = list(mc_classes) if args.task == "multiclass" else ["BENIGN", "MALICIOUS"]

    test_rows = test_pool[args.test_offset: args.test_offset + args.test_limit]
    if args.target_prior is not None and set(classes) == {"BENIGN", "MALICIOUS"} and args.subsample_prior:
        test_rows = subsample_by_prior(test_pool[args.test_offset:], args.target_prior, n_total=args.test_limit, seed=20261101)
    y_true = [r["label"] for r in test_rows]

    llm_fn = None
    ver_fn = None
    meta: dict[str, Any] = {
        "backend": args.backend,
        "dataset": args.dataset,
        "task": args.task,
        "model": args.model if args.backend == "ollama" else None,
        "verifier_model": (args.verifier_model or args.model) if args.backend == "ollama" else None,
        "per_class": args.per_class,
        "K_cr": args.K_cr,
        "target_prior": args.target_prior,
    }
    if args.backend == "ollama":
        meta["model_metadata"] = model_metadata(args.model, "nomic-embed-text")
        if args.verifier_model:
            meta["verifier_metadata"] = model_metadata(args.verifier_model, "nomic-embed-text")
        llm_fn = lambda sys_p, usr_p: timed_call(sys_p, usr_p, args.model, args.num_ctx)
        ver_model = args.verifier_model or args.model
        ver_fn = lambda sys_p, usr_p: timed_call(sys_p, usr_p, ver_model, args.num_ctx)

    per_method: dict[str, list[dict[str, Any]]] = {}
    sorted_classes = sorted(classes)
    is_binary_bm = set(classes) == {"BENIGN", "MALICIOUS"}
    human_audit_items: list[dict[str, Any]] = []
    audit_seeds = set(seeds[:3])

    for s in seeds:
        ckpt_path = args.output / f"seed_{s}_v2.json"
        mem_rows = sample_seed_memory(mem_pool, s, per_class=args.per_class, classes=classes)

        if ckpt_path.exists() and not args.no_resume:
            print(f"\n=== Seed {s} [RESUMED from {ckpt_path.name}] ===", flush=True)
            saved = json.loads(ckpt_path.read_text())
            rules = _restore_rules_from_ckpt(saved, mem_rows, sorted_classes)
            ind_stats = saved["induction_stats"]
        else:
            print(f"\n=== Seed {s} ({args.dataset}, {args.task}, N={len(mem_rows)}, backend={args.backend}) ===", flush=True)
            rules, ind_stats = induce_covering_rules(
                mem_rows,
                dataset=ds_key,
                proposer=args.backend,
                max_rules_per_class=args.max_rules_per_class,
                max_clauses=3,
                max_ce=0,
                fp_penalty=2.0,
                K_cr=args.K_cr,
                llm_call=llm_fn,
                verifier_call=ver_fn,
            )

        base = run_classical_baselines(
            mem_rows,
            test_rows,
            seed=s,
            target_prior=args.target_prior,
            include_ripper=is_binary_bm,
            include_trustee=True,
            include_blind_ratios=True,
        )
        seed_metrics: dict[str, Any] = {}
        for name, (preds, probs) in base.items():
            score_mal = probs[:, sorted_classes.index("MALICIOUS")] if is_binary_bm else None
            m = classification_metrics(y_true, preds, score_mal, classes=sorted_classes)
            per_method.setdefault(name, []).append(m)
            seed_metrics[name] = m

        tree_depth = 3 if args.task == "binary" else 4
        rtree = VLEGCRRelationalTree(dataset=ds_key, max_depth=tree_depth, random_state=s).fit(mem_rows, compiled_rules=rules)
        rt_probs = rtree.predict_proba(test_rows, target_prior=args.target_prior)
        rt_preds = rtree.predict(test_rows, target_prior=args.target_prior)
        score_rt = rt_probs[:, rtree.classes_.index("MALICIOUS")] if is_binary_bm else None
        m_rt = classification_metrics(y_true, rt_preds, score_rt, classes=sorted_classes)
        per_method.setdefault("VLEG-CR v2 Relational-Tree", []).append(m_rt)
        seed_metrics["VLEG-CR v2 Relational-Tree"] = m_rt

        scorer = VLEGCRSparseRuleScorer(dataset=ds_key, random_state=s).fit(mem_rows, compiled_rules=rules)
        sc_probs = scorer.predict_proba(test_rows, target_prior=args.target_prior)
        sc_preds = scorer.predict(test_rows, target_prior=args.target_prior)
        score_sc = sc_probs[:, scorer.classes_.index("MALICIOUS")] if is_binary_bm else None
        m_sc = classification_metrics(y_true, sc_preds, score_sc, classes=sorted_classes)
        per_method.setdefault("VLEG-CR v2 Sparse-Rule-Scorer", []).append(m_sc)
        seed_metrics["VLEG-CR v2 Sparse-Rule-Scorer"] = m_sc

        _, cart_probs = base["CART (depth=3)"]
        hyb = VLEGCRPrecisionGatedHybrid(
            rules=rules,
            fallback_predict_proba=lambda rs, p=cart_probs: p,
            classes=sorted_classes,
            min_wilson_lcb=0.62,
            min_malicious_posterior=0.70,
            train_prior=0.5,
            target_prior=args.target_prior if args.target_prior is not None else 0.5,
        )
        h_preds, h_probs, _ = hyb.predict_with_audit(test_rows)
        score_h = h_probs[:, sorted_classes.index("MALICIOUS")] if is_binary_bm else None
        m_h = classification_metrics(y_true, h_preds, score_h, classes=sorted_classes)
        per_method.setdefault("VLEG-CR v2 Gated+CART", []).append(m_h)
        seed_metrics["VLEG-CR v2 Gated+CART"] = m_h

        ns_v2 = VLEGCRNeuroSymbolicV2(dataset=ds_key, max_depth=tree_depth, k_neighbors=5, random_state=s).fit(
            mem_rows, compiled_rules=rules
        )
        ns_preds, ns_probs, ns_meta = ns_v2.predict_with_audit(test_rows, target_prior=args.target_prior)
        score_ns = ns_probs[:, ns_v2.classes_.index("MALICIOUS")] if is_binary_bm else None
        m_ns = classification_metrics(y_true, ns_preds, score_ns, classes=sorted_classes)
        per_method.setdefault("VLEG-CR-NS v2 (Unified)", []).append(m_ns)
        seed_metrics["VLEG-CR-NS v2 (Unified)"] = m_ns

        seed_rec = {
            "seed": s,
            "memory_ids": [r["id"] for r in mem_rows],
            "induction_stats": ind_stats,
            "rules": [
                {
                    "text": r.to_text(),
                    "label": r.label,
                    "relational": r.is_relational(),
                    "n_clauses": len(r.atoms),
                    "metrics": r.metrics.__dict__ if r.metrics else None,
                }
                for r in rules
            ],
            "auditable_tree": rtree.export_auditable_tree(),
            "metrics": seed_metrics,
            "ns_v2_rule_coverage_pct": ns_meta["rule_coverage_pct"],
        }
        save_json(ckpt_path, seed_rec)

        if s in audit_seeds:
            human_audit_items.extend(collect_human_audit_items(s, mem_rows, rules, rtree))

        print(
            f"  CART(d=3) F1={seed_metrics['CART (depth=3)']['macro_f1']:.2f}% | "
            f"Rel-Tree F1={m_rt['macro_f1']:.2f}% | NS-v2 Unified F1={m_ns['macro_f1']:.2f}% | "
            f"Rules={ind_stats['rules']} (rel={ind_stats['relational_rules']}, calls={ind_stats['llm_calls']})",
            flush=True,
        )

    if human_audit_items:
        write_double_blind_human_audit(args.output, human_audit_items, shuffle_seed=seeds[0])

    summary = {
        "meta": meta,
        "audit": audit,
        "seeds": seeds,
        "test_ids_sha256": _digest([r["id"] for r in test_rows]),
        "summary_table": {k: summarize_seed_runs(v) for k, v in per_method.items()},
        "paired_vs_cart3": {
            target: paired_seed_tests(
                [m["macro_f1"] for m in per_method[target]],
                [m["macro_f1"] for m in per_method["CART (depth=3)"]],
            )
            for target in (
                "VLEG-CR v2 Gated+CART",
                "VLEG-CR v2 Relational-Tree",
                "VLEG-CR v2 Sparse-Rule-Scorer",
                "VLEG-CR-NS v2 (Unified)",
            )
            if len(seeds) >= 2
        },
        "paired_vs_rf": {
            target: paired_seed_tests(
                [m["macro_f1"] for m in per_method[target]],
                [m["macro_f1"] for m in per_method["Random Forest (200)"]],
            )
            for target in ("VLEG-CR v2 Relational-Tree", "VLEG-CR-NS v2 (Unified)")
            if len(seeds) >= 2
        },
    }
    save_json(args.output / "aggregate_summary.json", summary)
    print("\n=== AGGREGATE SUMMARY ===")
    for k, v in summary["summary_table"].items():
        print(f"  {k:34s} | Macro-F1={v.get('macro_f1','-'):15s} | FPR={v.get('fpr','-'):15s} | AUC={v.get('roc_auc','-'):15s}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("unsw_19", "unsw_28", "unsw_42", "cicids2017"), default="unsw_28")
    ap.add_argument("--task", choices=("binary", "multiclass"), default="binary")
    ap.add_argument("--train-csv", type=Path, default=REPO_ROOT / "data/private/UNSW_NB15_training-set.csv")
    ap.add_argument("--test-csv", type=Path, default=REPO_ROOT / "data/private/UNSW_NB15_testing-set.csv")
    ap.add_argument("--backend", choices=("ollama", "relational_covering"), default="ollama")
    ap.add_argument("--model", default="llama3.3:70b")
    ap.add_argument("--verifier-model", default=None, help="Optional cross-family verifier model (e.g. qwen2.5:72b)")
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--seeds", default="20261020,20261021,20261022,20261023,20261024,20261025,20261026,20261027,20261028,20261029")
    ap.add_argument("--per-class", type=int, default=16)
    ap.add_argument("--test-limit", type=int, default=1000)
    ap.add_argument("--test-offset", type=int, default=100)
    ap.add_argument("--max-rules-per-class", type=int, default=6)
    ap.add_argument("--K-cr", type=int, default=3)
    ap.add_argument("--target-prior", type=float, default=None, help="Optional SOC target attack prior (e.g. 0.05 or 0.10)")
    ap.add_argument("--subsample-prior", action="store_true", help="Subsample test set to match --target-prior")
    ap.add_argument("--no-resume", action="store_true", help="Re-run induction even if seed checkpoint exists")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    run_server_experiment(args)


if __name__ == "__main__":
    main()
