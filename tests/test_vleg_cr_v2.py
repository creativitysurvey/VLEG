"""Unit tests for VLEG-CR v2 compiler, calibration, pruning, induction, and models."""

import unittest

from traffic.vleg_cr_v2.compiler import (
    Atom,
    calibrate_and_prune_rule,
    compile_rule,
    eval_expr,
    parse_relational_rule,
    score_rule,
    wilson_lower_bound,
)
from traffic.vleg_cr_v2.induction import induce_covering_rules
from traffic.vleg_cr_v2.metrics import classification_metrics, paired_seed_tests, subsample_by_prior
from traffic.vleg_cr_v2.models import (
    FlowEncoder,
    NumericKNNClassifier,
    VLEGCRNeuroSymbolicV2,
    VLEGCRPrecisionGatedHybrid,
    VLEGCRRelationalTree,
    VLEGCRSparseRuleScorer,
)


def _make_synthetic_relational_rows():
    """Dataset where true boundary is purely relational: sbytes / (dbytes + 1) > 4.0."""
    rows = []
    idx = 0
    for dbytes in (50.0, 100.0, 200.0, 400.0, 800.0, 1200.0):
        # BENIGN: balanced ratio (~1.0 to 2.0)
        for mult in (0.5, 1.5):
            idx += 1
            sbytes = dbytes * mult
            rows.append({
                "id": f"b{idx}",
                "label": "BENIGN",
                "features": {
                    "proto": "tcp", "service": "http", "state": "FIN",
                    "dur": 0.5, "spkts": 10.0, "dpkts": 10.0,
                    "sbytes": sbytes, "dbytes": dbytes, "rate": 40.0,
                    "sttl": 31.0, "dttl": 29.0, "sload": sbytes * 8.0, "dload": dbytes * 8.0,
                    "sinpkt": 50.0, "dinpkt": 50.0, "sjit": 10.0, "djit": 10.0,
                    "smean": sbytes / 10.0, "dmean": dbytes / 10.0,
                },
            })
        # MALICIOUS: high byte asymmetry (ratio >= 6.0) with same dbytes/timing scale
        for mult in (6.5, 10.0):
            idx += 1
            sbytes = dbytes * mult
            rows.append({
                "id": f"m{idx}",
                "label": "MALICIOUS",
                "features": {
                    "proto": "tcp", "service": "http", "state": "FIN",
                    "dur": 0.5, "spkts": 10.0, "dpkts": 10.0,
                    "sbytes": sbytes, "dbytes": dbytes, "rate": 40.0,
                    "sttl": 31.0, "dttl": 29.0, "sload": sbytes * 8.0, "dload": dbytes * 8.0,
                    "sinpkt": 50.0, "dinpkt": 50.0, "sjit": 10.0, "djit": 10.0,
                    "smean": sbytes / 10.0, "dmean": dbytes / 10.0,
                },
            })
    return rows


class VLEGCRv2Tests(unittest.TestCase):
    def setUp(self):
        self.rows = _make_synthetic_relational_rows()

    def test_relational_ast_parsing_and_safety(self):
        feats = self.rows[0]["features"]
        txt = 'if proto == "tcp" and (sbytes + 1) / (dbytes + 1) > 4.0 and abs(sttl - dttl) > 50 then label = MALICIOUS'
        atoms, lbl, err = parse_relational_rule(txt, feats)
        self.assertEqual(err, "")
        self.assertEqual(lbl, "MALICIOUS")
        self.assertEqual(len(atoms), 3)
        self.assertTrue(atoms[1].is_relational())
        self.assertTrue(atoms[2].is_relational())

        # Reject unsafe code injection or unknown attributes
        self.assertIsNone(eval_expr("__import__('os').system('echo x')", feats))
        bad_atoms, _, bad_err = parse_relational_rule('if secret_field > 1 then label = MALICIOUS', feats)
        self.assertIsNone(bad_atoms)
        self.assertIn("Unknown feature", bad_err)

        # Reject exact float equality on continuous field (anti-memorization)
        rule, err_mem = compile_rule('if sbytes == 1234.5 then label = MALICIOUS', feats)
        self.assertIsNone(rule)
        self.assertIn("exact equality", err_mem)

    def test_max_margin_calibration_and_irep_pruning(self):
        # Overfitted 4-clause rule with sample-hugging threshold and redundant clauses
        noisy_atoms = [
            Atom("(sbytes + 1) / (dbytes + 1)", ">", "literal", 9.99, True),
            Atom("proto", "==", "literal", "tcp", False),
            Atom("dur", "<=", "literal", 0.500001, True),
            Atom("rate", ">", "literal", 1.0, True),
        ]
        pruned, metrics = calibrate_and_prune_rule(noisy_atoms, "MALICIOUS", self.rows, max_ce=0)
        # Should prune redundant clauses and shift threshold from 9.99 down into the max-margin gap (1.5..6.5)
        self.assertLess(len(pruned), len(noisy_atoms))
        self.assertEqual(metrics.fp, 0)
        self.assertEqual(metrics.tp, 12)  # Covers ALL 12 malicious rows after calibration!

    def test_wilson_and_prior_adjusted_posterior(self):
        self.assertGreater(wilson_lower_bound(10, 10), wilson_lower_bound(2, 2))
        rule, err = compile_rule(
            'if (sbytes + 1) / (dbytes + 1) > 4.0 then label = MALICIOUS',
            self.rows[0]["features"],
            rows=self.rows,
        )
        self.assertEqual(err, "")
        self.assertIsNotNone(rule)
        assert rule is not None and rule.metrics is not None
        p_50 = rule.metrics.prior_adjusted_posterior(0.50)
        p_05 = rule.metrics.prior_adjusted_posterior(0.05)
        self.assertGreater(p_50, p_05)
        self.assertGreater(p_05, 0.4)

    def test_covering_induction_and_models_end_to_end(self):
        rules, stats = induce_covering_rules(self.rows, dataset="unsw", max_rules_per_class=4, max_clauses=2)
        self.assertGreaterEqual(len(rules), 2)
        self.assertGreaterEqual(stats["relational_rules"], 1)

        # Leak-free FlowEncoder ignores unseen categorical values cleanly
        enc = FlowEncoder().fit(self.rows)
        unseen = dict(self.rows[0])
        unseen["features"] = dict(self.rows[0]["features"], proto="sctp_unseen")
        vec = enc.transform([unseen])
        self.assertEqual(vec.shape[1], len(enc.feature_names))

        # Numeric & Gower kNN
        for mode in ("standardized_l2", "robust_log_l2", "gower"):
            knn = NumericKNNClassifier(k=3, mode=mode).fit(self.rows)
            preds = knn.predict(self.rows)
            self.assertEqual(len(preds), len(self.rows))

        # Relational Tree & Sparse Rule Scorer achieve perfect separation on relational task
        rtree = VLEGCRRelationalTree(dataset="unsw", max_depth=3, random_state=7).fit(self.rows, compiled_rules=rules)
        self.assertEqual(rtree.predict(self.rows), [r["label"] for r in self.rows])
        self.assertIn("Decision Tree:", rtree.export_auditable_tree())

        scorer = VLEGCRSparseRuleScorer(dataset="unsw", random_state=7).fit(self.rows, compiled_rules=rules)
        self.assertEqual(scorer.predict(self.rows), [r["label"] for r in self.rows])

        # Precision-Gated Hybrid
        hyb = VLEGCRPrecisionGatedHybrid(
            rules=rules,
            fallback_predict_proba=lambda rs: rtree.predict_proba(rs),
            classes=["BENIGN", "MALICIOUS"],
            min_wilson_lcb=0.5,
            min_malicious_posterior=0.6,
        )
        h_preds, h_probs, h_meta = hyb.predict_with_audit(self.rows)
        self.assertEqual(h_preds, [r["label"] for r in self.rows])
        self.assertGreater(h_meta["rule_coverage_pct"], 50.0)
        self.assertEqual(h_probs.shape, (len(self.rows), 2))

        # Unified VLEG-CR-NS v2 (Relational Rules + Relational-Gower + Relational-Tree)
        ns_v2 = VLEGCRNeuroSymbolicV2(dataset="unsw", max_depth=3, k_neighbors=5, random_state=7).fit(
            self.rows, compiled_rules=rules
        )
        ns_preds, ns_probs, ns_meta = ns_v2.predict_with_audit(self.rows)
        self.assertEqual(ns_preds, [r["label"] for r in self.rows])
        self.assertEqual(ns_probs.shape, (len(self.rows), 2))
        self.assertGreater(ns_meta["rule_coverage_pct"], 50.0)
        self.assertEqual(len(ns_meta["top_neighbors"]), len(self.rows))

    def test_metrics_and_paired_tests(self):
        y_true = [r["label"] for r in self.rows]
        m = classification_metrics(y_true, y_true, [1.0 if y == "MALICIOUS" else 0.0 for y in y_true])
        self.assertEqual(m["macro_f1"], 100.0)
        self.assertEqual(m["roc_auc"], 100.0)
        self.assertEqual(m["recall_at_fpr_5"], 100.0)

        pt = paired_seed_tests([70.0, 72.0, 71.0, 73.0, 74.0], [68.0, 69.0, 68.5, 70.0, 71.0])
        self.assertGreater(pt["mean_delta"], 2.0)
        self.assertEqual(pt["wins_ties_losses"], "5/0/0")
        self.assertLess(pt["ttest_p"], 0.01)

        sub = subsample_by_prior(self.rows, target_attack_prior=0.2, n_total=10, seed=1)
        self.assertEqual(len(sub), 10)
        self.assertEqual(sum(1 for r in sub if r["label"] == "MALICIOUS"), 2)

    def test_cicids2017_spaced_slashed_features_and_ollama_verifier_loop(self):
        """Verify CICIDS2017 feature names with spaces/slashes work end-to-end + mock Ollama."""
        import csv
        import json
        import tempfile
        from argparse import Namespace
        from pathlib import Path
        from scripts.run_vleg_cr_v2_server import load_cicids_dedup, run_server_experiment
        from traffic.vleg_cr_v2.relational_features import CICIDS2017_FEATURES_14

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_csv = root / "cicids_train.csv"
            te_csv = root / "cicids_test.csv"

            def write_cicids(path: Path, offset: int):
                with path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=CICIDS2017_FEATURES_14 + ["Label"])
                    w.writeheader()
                    for i in range(1, 21):
                        base = float(i + offset)
                        # Benign: balanced fwd/bwd packets
                        w.writerow({
                            "Destination Port": 443, "Flow Duration": 1000.0 * base,
                            "Total Fwd Packets": 10.0 * base, "Total Backward Packets": 10.0 * base,
                            "Total Length of Fwd Packets": 500.0 * base, "Total Length of Bwd Packets": 600.0 * base,
                            "Flow Bytes/s": 1100.0, "Flow Packets/s": 20.0,
                            "Flow IAT Mean": 50.0, "Flow IAT Std": 25.0,
                            "Fwd Packet Length Mean": 50.0, "Bwd Packet Length Mean": 60.0,
                            "SYN Flag Count": 1.0, "ACK Flag Count": 1.0,
                            "Label": "BENIGN",
                        })
                        # Malicious DDoS: extreme fwd/bwd asymmetry + SYN flood
                        w.writerow({
                            "Destination Port": 80, "Flow Duration": 1000.0 * base,
                            "Total Fwd Packets": 80.0 * base, "Total Backward Packets": 1.0 * base,
                            "Total Length of Fwd Packets": 4000.0 * base, "Total Length of Bwd Packets": 40.0 * base,
                            "Flow Bytes/s": 4040.0, "Flow Packets/s": 81.0,
                            "Flow IAT Mean": 12.0, "Flow IAT Std": 1.0,
                            "Fwd Packet Length Mean": 50.0, "Bwd Packet Length Mean": 40.0,
                            "SYN Flag Count": 10.0, "ACK Flag Count": 0.0,
                            "Label": "DDoS",
                        })

            write_cicids(tr_csv, offset=0)
            write_cicids(te_csv, offset=100)

            mem_pool, test_pool, _ = load_cicids_dedup(tr_csv, te_csv, multiclass=False)
            self.assertEqual(len(mem_pool), 40)
            self.assertEqual(len(test_pool), 40)

            # Parse & compile a CICIDS2017 relational rule with spaces and slashes
            txt = 'if (`Total Fwd Packets` + 1) / (`Total Backward Packets` + 1) > 10 and `Flow Bytes/s` > 2000 then label = MALICIOUS'
            rule, err = compile_rule(txt, mem_pool[0]["features"], rows=mem_pool, calibrate=True, prune=True)
            self.assertEqual(err, "")
            self.assertIsNotNone(rule)
            assert rule is not None and rule.metrics is not None
            self.assertEqual(rule.metrics.tp, 20)
            self.assertEqual(rule.metrics.fp, 0)
            self.assertNotIn("__f_", rule.to_text())

            # Test mock Ollama proposer + verifier rejection/retry + attempt_logs
            call_state = {"gen": 0, "ver": 0}

            def fake_llm(sys_p: str, usr_p: str):
                call_state["gen"] += 1
                if "Target class to cover: MALICIOUS" in usr_p:
                    # First attempt fails syntax; second succeeds
                    if call_state["gen"] == 1:
                        return "unparseable draft without if-then", {"calls": 1, "prompt_tokens": 50, "completion_tokens": 10}
                    return (
                        'if (`Total Fwd Packets` + 1) / (`Total Backward Packets` + 1) > 5 then label = MALICIOUS. '
                        'Rationale: Forward packet flood asymmetry.',
                        {"calls": 1, "prompt_tokens": 80, "completion_tokens": 20},
                    )
                return (
                    'if (`Total Fwd Packets` + 1) / (`Total Backward Packets` + 1) <= 5 then label = BENIGN. '
                    'Rationale: Balanced bidirectional flow.',
                    {"calls": 1, "prompt_tokens": 80, "completion_tokens": 20},
                )

            def fake_verifier(sys_p: str, usr_p: str):
                call_state["ver"] += 1
                self.assertIn("Original LLM proposal:", usr_p)
                # Reject once to verify retry loop, then accept
                if call_state["ver"] == 1:
                    return '{"valid": false, "critique": "State flow asymmetry clearly."}', {"calls": 1, "prompt_tokens": 40, "completion_tokens": 12}
                return '{"valid": true, "critique": "ok"}', {"calls": 1, "prompt_tokens": 40, "completion_tokens": 8}

            rules, ind_stats = induce_covering_rules(
                mem_pool[:20],
                dataset="cicids2017",
                proposer="ollama",
                max_rules_per_class=2,
                K_cr=3,
                llm_call=fake_llm,
                verifier_call=fake_verifier,
            )
            self.assertEqual(len(rules), 2)
            self.assertEqual(ind_stats["verifier_rejected"], 1)
            self.assertEqual(ind_stats["verifier_accepted"], 2)
            self.assertGreaterEqual(len(ind_stats["attempt_logs"]), 3)

            # End-to-end server runner + resume + double-blind human audit CSV check
            out_dir = root / "out_cicids"
            args = Namespace(
                dataset="cicids2017", task="binary", train_csv=tr_csv, test_csv=te_csv,
                backend="relational_covering", model="mock", verifier_model=None, num_ctx=4096,
                seeds="101,102", per_class=8, test_limit=20, test_offset=0,
                max_rules_per_class=3, K_cr=2, target_prior=None, subsample_prior=False,
                no_resume=False, output=out_dir,
            )
            summary = run_server_experiment(args)
            self.assertEqual(summary["summary_table"]["VLEG-CR-NS v2 (Unified)"]["macro_f1"], "100.00 +/- 0.00")
            self.assertTrue((out_dir / "human_audit_blind.csv").exists())
            self.assertTrue((out_dir / "human_audit_answer_key.json").exists())
            csv_txt = (out_dir / "human_audit_blind.csv").read_text(encoding="utf-8")
            # Confirm true double-blind: CSV header must NOT contain source_method / blind_source_key
            self.assertNotIn("source_method", csv_txt.splitlines()[0])
            self.assertNotIn("blind_source_key", csv_txt.splitlines()[0])
            answer_key = json.loads((out_dir / "human_audit_answer_key.json").read_text(encoding="utf-8"))
            self.assertIn("vleg_cr_v2", set(answer_key.values()))
            self.assertIn("cart_depth3", set(answer_key.values()))
            # Multi-seed audit pool includes artifacts from both seeds 101 and 102
            self.assertTrue(any(k.startswith("AUDIT_101_") for k in answer_key))
            self.assertTrue(any(k.startswith("AUDIT_102_") for k in answer_key))

            # Resume run reuses saved checkpoints cleanly
            summary2 = run_server_experiment(args)
            self.assertEqual(summary2["summary_table"]["VLEG-CR-NS v2 (Unified)"]["macro_f1"], "100.00 +/- 0.00")

    def test_warm_start_recovers_overly_strict_conjunction(self) -> None:
        """Two numeric clauses that are jointly too strict (raw TP=0) recover via warm-start."""
        rows = []
        # Neither clause alone separates cleanly with FP=0, only their conjunction does!
        for i in range(6):
            rows.append({"id": f"m{i}", "label": "MALICIOUS", "features": {"sbytes": 500 + i * 10, "dbytes": 50, "sttl": 250, "dttl": 50}})
        for i in range(6):
            # Negatives either have high sbytes OR high sttl, never both
            if i < 3:
                rows.append({"id": f"b{i}", "label": "BENIGN", "features": {"sbytes": 600 + i * 10, "dbytes": 50, "sttl": 31, "dttl": 29}})
            else:
                rows.append({"id": f"b{i}", "label": "BENIGN", "features": {"sbytes": 50, "dbytes": 500, "sttl": 250, "dttl": 50}})
        # Raw thresholds 99999 and 999 match 0 rows initially, yet conjunction is cleanly separable
        rule, err = compile_rule(
            "if sbytes > 99999 and abs(sttl - dttl) > 999 then label = MALICIOUS.",
            rows[0]["features"],
            rows=rows,
            expected_label="MALICIOUS",
            calibrate=True,
            prune=True,
            max_ce=0,
        )
        self.assertEqual(err, "")
        self.assertIsNotNone(rule)
        self.assertEqual(rule.metrics.tp, 6)
        self.assertEqual(rule.metrics.fp, 0)


if __name__ == "__main__":
    unittest.main()
