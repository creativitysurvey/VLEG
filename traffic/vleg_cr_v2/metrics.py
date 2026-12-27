"""Evaluation metrics, low-FPR SOC operating curves, and across-seed statistical tests.

Addresses Reviewer 3 (#1, #8) and Reviewer 4 (#3, #4, #15, #16):
- Binary and multi-class Macro-F1, accuracy, per-class F1, confusion matrices
- ROC-AUC, PR-AUC, Recall @ FPR <= 5%, Recall @ FPR <= 10%
- Paired across-seed Wilcoxon signed-rank test and paired t-test
- Prior-shift evaluation at realistic SOC attack rates (5%, 10%, 33.7%)
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from typing import Any, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_score_mal: Sequence[float] | np.ndarray | None = None,
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute aggregate + per-class metrics, confusion matrix, and low-FPR recall."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")

    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))
    else:
        classes = list(classes)

    confusion: dict[str, dict[str, int]] = {
        t: {p: 0 for p in classes} for t in classes
    }
    for t, p in zip(y_true, y_pred):
        if p not in confusion[t]:
            confusion[t][p] = 0
        confusion[t][p] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1s = []
    for c in classes:
        tp = confusion.get(c, {}).get(c, 0)
        fn = sum(confusion.get(c, {}).values()) - tp
        fp = sum(confusion.get(o, {}).get(c, 0) for o in classes if o != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_class[c] = {
            "precision": prec * 100.0,
            "recall": rec * 100.0,
            "f1": f1 * 100.0,
            "support": tp + fn,
        }
        if tp + fn > 0:
            f1s.append(f1)

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) * 100.0
    macro_f1 = (sum(f1s) / len(f1s) * 100.0) if f1s else 0.0

    out: dict[str, Any] = {
        "n": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion": confusion,
    }

    if set(classes) >= {"BENIGN", "MALICIOUS"}:
        n_ben = sum(confusion["BENIGN"].values())
        n_mal = sum(confusion["MALICIOUS"].values())
        tp_m = confusion["MALICIOUS"]["MALICIOUS"]
        fp_m = confusion["BENIGN"]["MALICIOUS"]
        out["attack_recall"] = (tp_m / n_mal * 100.0) if n_mal > 0 else 0.0
        out["benign_recall"] = (confusion["BENIGN"]["BENIGN"] / n_ben * 100.0) if n_ben > 0 else 0.0
        out["fpr"] = (fp_m / n_ben * 100.0) if n_ben > 0 else 0.0
        out["attack_precision"] = (tp_m / (tp_m + fp_m) * 100.0) if (tp_m + fp_m) > 0 else 0.0

        if y_score_mal is not None and n_ben > 0 and n_mal > 0:
            yb = np.array([1 if t == "MALICIOUS" else 0 for t in y_true], dtype=np.int64)
            ys = np.asarray(y_score_mal, dtype=np.float64)
            out["roc_auc"] = float(roc_auc_score(yb, ys)) * 100.0
            out["pr_auc"] = float(average_precision_score(yb, ys)) * 100.0
            out["recall_at_fpr_5"] = recall_at_max_fpr(yb, ys, max_fpr=0.05) * 100.0
            out["recall_at_fpr_10"] = recall_at_max_fpr(yb, ys, max_fpr=0.10) * 100.0

    return out


def recall_at_max_fpr(y_bin: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.05) -> float:
    """Maximum true-positive rate achievable at FPR <= max_fpr on ROC curve."""
    fpr, tpr, _ = roc_curve(y_bin, y_score)
    valid = tpr[fpr <= max_fpr + 1e-12]
    return float(np.max(valid)) if len(valid) > 0 else 0.0


def paired_seed_tests(
    method_scores: Sequence[float], baseline_scores: Sequence[float]
) -> dict[str, Any]:
    """Paired across-seed statistical tests (Wilcoxon signed-rank + paired t-test)."""
    a = np.asarray(method_scores, dtype=np.float64)
    b = np.asarray(baseline_scores, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Need >= 2 paired seed observations")
    diffs = a - b
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(len(diffs))
    t_crit = float(stats.t.ppf(0.975, df=len(diffs) - 1))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d

    if sd_d < 1e-12:
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        nonzero = diffs[np.abs(diffs) > 1e-12]
        if len(nonzero) >= 1:
            w_res = stats.wilcoxon(nonzero, zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        else:
            w_stat, w_p = 0.0, 1.0

    wins = int(np.sum(diffs > 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    ties = int(len(diffs) - wins - losses)
    return {
        "n_seeds": len(diffs),
        "mean_delta": mean_d,
        "sd_delta": sd_d,
        "ci95": [ci_lo, ci_hi],
        "ttest_t": t_stat,
        "ttest_p": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "wins_ties_losses": f"{wins}/{ties}/{losses}",
        "per_seed_deltas": [round(float(x), 3) for x in diffs],
    }


def summarize_seed_runs(seed_metrics_list: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Format mean +/- sample SD across seeds for key metrics."""
    keys = [
        "accuracy", "macro_f1", "attack_recall", "fpr",
        "roc_auc", "pr_auc", "recall_at_fpr_5", "recall_at_fpr_10",
    ]
    out: dict[str, str] = {}
    for k in keys:
        vals = [m[k] for m in seed_metrics_list if k in m]
        if not vals:
            continue
        mu = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out[k] = f"{mu:.2f} +/- {sd:.2f}"
    return out


def subsample_by_prior(
    test_rows: Sequence[dict[str, Any]],
    target_attack_prior: float,
    n_total: int = 1000,
    seed: int = 20261101,
) -> list[dict[str, Any]]:
    """Construct a prior-shifted evaluation subset (e.g., 5% or 10% attack prior)."""
    rng = random.Random(seed)
    ben = [r for r in test_rows if r["label"] == "BENIGN"]
    mal = [r for r in test_rows if r["label"] == "MALICIOUS"]
    rng.shuffle(ben)
    rng.shuffle(mal)
    n_mal = max(1, int(round(n_total * target_attack_prior)))
    n_ben = max(1, n_total - n_mal)
    if n_mal > len(mal) or n_ben > len(ben):
        # Scale down proportionally while maintaining exact target prior
        scale = min(len(mal) / n_mal, len(ben) / n_ben)
        n_mal = max(1, int(math.floor(n_mal * scale)))
        n_ben = max(1, int(math.floor(n_ben * scale)))
    out = ben[:n_ben] + mal[:n_mal]
    rng.shuffle(out)
    return out
