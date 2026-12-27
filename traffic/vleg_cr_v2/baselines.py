"""Classical tabular, symbolic rule-induction, and retrieval baselines.

Includes every baseline requested by Reviewers 2, 3, and 4:
- CART (depth=3, unconstrained)
- Random Forest (200 trees) and GBDT
- RIPPER / IREP (`wittgenstein.RIPPER`) — classic counterexample-pruned rule learner
- Trustee (`trustee.ClassificationTrustee`) — symbolic tree distilled from RF (CCS 2022)
- Blind O(d^2) pairwise-ratio CART (depth=3) — ablation against domain-guided relational specs
- Numeric / Robust-Log / Gower kNN retrieval baselines
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from traffic.vleg_cr_v2.models import FlowEncoder, NumericKNNClassifier, _adjust_binary_proba_for_prior
from traffic.vleg_cr_v2.relational_features import build_brute_force_ratio_features


def _laplace_tree_proba(
    clf: DecisionTreeClassifier, X: np.ndarray, n_classes: int, alpha: float = 0.5
) -> np.ndarray:
    leaf_ids = clf.apply(X)
    raw_vals = clf.tree_.value
    probs = np.zeros((X.shape[0], n_classes), dtype=np.float64)
    for i, lid in enumerate(leaf_ids):
        n_samp = float(clf.tree_.n_node_samples[lid])
        v = raw_vals[lid, 0]
        counts = v * n_samp if abs(v.sum() - 1.0) < 1e-5 else v
        probs[i] = (counts + alpha) / (counts.sum() + alpha * n_classes)
    return probs


def _apply_prior_if_binary(
    probs: np.ndarray, classes: Sequence[str], train_prior: float, target_prior: float | None
) -> np.ndarray:
    if target_prior is None or set(classes) != {"BENIGN", "MALICIOUS"}:
        return probs
    out = np.array(probs, dtype=np.float64)
    mal_i = list(classes).index("MALICIOUS")
    ben_i = list(classes).index("BENIGN")
    adj = _adjust_binary_proba_for_prior(out[:, mal_i], train_prior, target_prior)
    out[:, mal_i] = adj
    out[:, ben_i] = 1.0 - adj
    return out


def _preds_from_probs(probs: np.ndarray, classes: Sequence[str], threshold: float = 0.5) -> list[str]:
    if set(classes) == {"BENIGN", "MALICIOUS"}:
        mal_i = list(classes).index("MALICIOUS")
        return ["MALICIOUS" if probs[i, mal_i] >= threshold else "BENIGN" for i in range(probs.shape[0])]
    return [classes[int(np.argmax(probs[i]))] for i in range(probs.shape[0])]


def run_classical_baselines(
    mem_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
    seed: int,
    target_prior: float | None = None,
    include_ripper: bool = True,
    include_trustee: bool = True,
    include_blind_ratios: bool = True,
) -> dict[str, tuple[list[str], np.ndarray]]:
    """Train all leak-free baselines strictly on `mem_rows` and predict on `test_rows`.

    Returns `{baseline_name: (predictions, probabilities)}` with consistent class order.
    """
    enc = FlowEncoder().fit(mem_rows)
    classes = sorted({r["label"] for r in mem_rows})
    c2i = {c: i for i, c in enumerate(classes)}
    n_cls = len(classes)

    X_tr = enc.transform(mem_rows)
    y_tr = np.array([c2i[r["label"]] for r in mem_rows], dtype=np.int64)
    X_te = enc.transform(test_rows)
    is_binary_bm = set(classes) == {"BENIGN", "MALICIOUS"}
    train_prior = float(np.mean(y_tr == c2i["MALICIOUS"])) if is_binary_bm else 0.5

    results: dict[str, tuple[list[str], np.ndarray]] = {}

    # 1. Shallow CART (depth=3) — exact match to paper's primary competitor
    cart3 = DecisionTreeClassifier(max_depth=3, random_state=seed)
    cart3.fit(X_tr, y_tr)
    p_cart3 = _apply_prior_if_binary(_laplace_tree_proba(cart3, X_te, n_cls), classes, train_prior, target_prior)
    if target_prior is None:
        pred_cart3 = [classes[int(c)] for c in cart3.predict(X_te)]
    else:
        pred_cart3 = _preds_from_probs(p_cart3, classes)
    results["CART (depth=3)"] = (pred_cart3, p_cart3)

    # 2. Unconstrained CART
    cart_u = DecisionTreeClassifier(random_state=seed)
    cart_u.fit(X_tr, y_tr)
    p_cart_u = _apply_prior_if_binary(_laplace_tree_proba(cart_u, X_te, n_cls), classes, train_prior, target_prior)
    pred_cart_u = [classes[int(c)] for c in cart_u.predict(X_te)] if target_prior is None else _preds_from_probs(p_cart_u, classes)
    results["CART (unconstrained)"] = (pred_cart_u, p_cart_u)

    # 3. Random Forest (200 trees)
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    rf.fit(X_tr, y_tr)
    p_rf = _apply_prior_if_binary(rf.predict_proba(X_te), classes, train_prior, target_prior)
    results["Random Forest (200)"] = (_preds_from_probs(p_rf, classes), p_rf)

    # 4. GBDT
    gbdt = GradientBoostingClassifier(random_state=seed)
    gbdt.fit(X_tr, y_tr)
    p_gbdt = _apply_prior_if_binary(gbdt.predict_proba(X_te), classes, train_prior, target_prior)
    results["GBDT"] = (_preds_from_probs(p_gbdt, classes), p_gbdt)

    # 5. Numeric & Gower Retrieval kNN (k=3) — R3 #2 & R4 #13
    for mode, label_name in (
        ("standardized_l2", "Numeric-kNN (zscore, k=3)"),
        ("robust_log_l2", "Numeric-kNN (log-zscore, k=3)"),
        ("gower", "Gower-kNN (mixed, k=3)"),
    ):
        knn = NumericKNNClassifier(k=3, mode=mode).fit(mem_rows)
        p_knn = _apply_prior_if_binary(knn.predict_proba(test_rows), classes, train_prior, target_prior)
        results[label_name] = (_preds_from_probs(p_knn, classes), p_knn)

    # 6. Blind O(d^2) pairwise-ratio CART (depth=3) ablation
    if include_blind_ratios and len(enc.num_cols) >= 2:
        B_tr, B_te, _ = build_brute_force_ratio_features(mem_rows, test_rows, enc.num_cols)
        X_bf_tr = np.hstack([X_tr, B_tr])
        X_bf_te = np.hstack([X_te, B_te])
        bf_cart = DecisionTreeClassifier(max_depth=3, random_state=seed)
        bf_cart.fit(X_bf_tr, y_tr)
        p_bf = _apply_prior_if_binary(_laplace_tree_proba(bf_cart, X_bf_te, n_cls), classes, train_prior, target_prior)
        pred_bf = [classes[int(c)] for c in bf_cart.predict(X_bf_te)] if target_prior is None else _preds_from_probs(p_bf, classes)
        results["Blind-Ratio CART (depth=3)"] = (pred_bf, p_bf)

    # 7. RIPPER (wittgenstein) — classic symbolic counterexample/pruning rule learner (binary)
    if include_ripper and is_binary_bm:
        try:
            import wittgenstein as lw

            df_tr = pd.DataFrame(X_tr, columns=enc.feature_names)
            df_te = pd.DataFrame(X_te, columns=enc.feature_names)
            mal_i = classes.index("MALICIOUS")
            y_bin = (y_tr == mal_i).astype(int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rip = lw.RIPPER(random_state=seed, verbosity=0)
                rip.fit(df_tr, y_bin)
                p_raw = rip.predict_proba(df_te)
            # wittgenstein returns [P(0), P(1)]
            p_rip = np.zeros((len(test_rows), 2), dtype=np.float64)
            p_rip[:, 1 - mal_i] = p_raw[:, 0]
            p_rip[:, mal_i] = p_raw[:, 1]
            p_rip = _apply_prior_if_binary(p_rip, classes, train_prior, target_prior)
            results["RIPPER (wittgenstein)"] = (_preds_from_probs(p_rip, classes), p_rip)
        except Exception:
            pass

    # 8. Trustee (CCS 2022) — symbolic depth-3 tree distilled from black-box RF (R2 #5)
    if include_trustee and len(mem_rows) >= 16:
        try:
            from trustee import ClassificationTrustee

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tr = ClassificationTrustee(expert=rf)
                tr.fit(
                    X_tr,
                    y_tr,
                    num_iter=15,
                    num_stability_iter=3,
                    samples_size=0.7,
                    max_depth=3,
                    top_k=5,
                    verbose=False,
                )
                _, pruned_dt, _, _ = tr.explain(top_k=5)
            p_tr = _apply_prior_if_binary(
                _laplace_tree_proba(pruned_dt, X_te, n_cls), classes, train_prior, target_prior
            )
            pred_tr = (
                [classes[int(c)] for c in pruned_dt.predict(X_te)]
                if target_prior is None
                else _preds_from_probs(p_tr, classes)
            )
            results["Trustee (RF->Tree d=3)"] = (pred_tr, p_tr)
        except Exception:
            pass

    return results
