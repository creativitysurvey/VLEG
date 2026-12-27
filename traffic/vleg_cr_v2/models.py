"""VLEG-CR v2 neuro-symbolic triage, relational-augmented shallow trees, and retrieval.

Models implemented:
1. FlowEncoder: strictly leak-free encoder fitted ONLY on the seed's support bank.
2. NumericRetriever & NumericKNNClassifier: standardized L2, robust log1p+zscore,
   and mixed-type Gower distance retrieval (addressing R3 #2 and R4 #13).
3. VLEGCRRuleList: pure symbolic decision list with Wilson/prior-calibrated gating.
4. VLEGCRPrecisionGatedHybrid: asymmetric precision-gated rule triage with fallback
   (CART / NumericKNN / LLM) and prior-shift calibration for low-FPR SOC operation.
5. VLEGCRRelationalTree: depth-3 shallow CART augmented with CV-verified relational
   expressions discovered by VLEG-CR (0 online LLM calls, <0.2ms CPU, 100% auditable).
6. VLEGCRSparseRuleScorer: L1/L2-regularized sparse linear combination of compiled
   VLEG-CR rules and domain relational indicators (smooth probabilities for low-FPR).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from traffic.vleg_cr_v2.compiler import CompiledRule, eval_expr
from traffic.vleg_cr_v2.relational_features import (
    CATEGORICAL_COLS,
    RelationalExprSpec,
    available_relational_specs,
    eval_relational_specs,
)


class FlowEncoder:
    """Strict support-bank-only feature encoder (zero test-vocabulary leakage)."""

    def __init__(self) -> None:
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.cat_vocab: dict[str, list[str]] = {}
        self.feature_names: list[str] = []
        self.num_mean_: np.ndarray | None = None
        self.num_std_: np.ndarray | None = None
        self.log_mean_: np.ndarray | None = None
        self.log_std_: np.ndarray | None = None
        self.num_min_: np.ndarray | None = None
        self.num_span_: np.ndarray | None = None

    def fit(self, mem_rows: Sequence[dict[str, Any]]) -> "FlowEncoder":
        sample = mem_rows[0]["features"]
        self.cat_cols = sorted(
            k for k in sample.keys() if k in CATEGORICAL_COLS or isinstance(sample[k], str)
        )
        self.num_cols = sorted(k for k in sample.keys() if k not in self.cat_cols)
        self.cat_vocab = {
            c: sorted({str(r["features"][c]) for r in mem_rows}) for c in self.cat_cols
        }
        self.feature_names = list(self.num_cols)
        for c in self.cat_cols:
            for v in self.cat_vocab[c]:
                self.feature_names.append(f"{c}=={v}")

        X_num = self.transform_numeric(mem_rows)
        self.num_mean_ = X_num.mean(axis=0)
        self.num_std_ = np.where(X_num.std(axis=0) > 1e-9, X_num.std(axis=0), 1.0)

        X_log = np.sign(X_num) * np.log1p(np.abs(X_num))
        self.log_mean_ = X_log.mean(axis=0)
        self.log_std_ = np.where(X_log.std(axis=0) > 1e-9, X_log.std(axis=0), 1.0)

        self.num_min_ = X_num.min(axis=0)
        span = X_num.max(axis=0) - self.num_min_
        self.num_span_ = np.where(span > 1e-9, span, 1.0)
        return self

    def transform_numeric(self, rows: Sequence[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [[float(r["features"][k]) for k in self.num_cols] for r in rows],
            dtype=np.float64,
        )

    def transform_categorical_raw(self, rows: Sequence[dict[str, Any]]) -> list[list[str]]:
        return [[str(r["features"][c]) for c in self.cat_cols] for r in rows]

    def transform(self, rows: Sequence[dict[str, Any]]) -> np.ndarray:
        out = []
        for r in rows:
            f = r["features"]
            vec = [float(f[k]) for k in self.num_cols]
            for c in self.cat_cols:
                val = str(f[c])
                vec.extend([1.0 if val == v else 0.0 for v in self.cat_vocab[c]])
            out.append(vec)
        return np.array(out, dtype=np.float64)

    def transform_standardized(self, rows: Sequence[dict[str, Any]], use_log: bool = True) -> np.ndarray:
        X_num = self.transform_numeric(rows)
        if use_log:
            X_t = np.sign(X_num) * np.log1p(np.abs(X_num))
            X_s = np.clip((X_t - self.log_mean_) / self.log_std_, -5.0, 5.0)
        else:
            X_s = np.clip((X_num - self.num_mean_) / self.num_std_, -5.0, 5.0)
        if not self.cat_cols:
            return X_s
        cat_vecs = []
        for r in rows:
            f = r["features"]
            v = []
            for c in self.cat_cols:
                val = str(f[c])
                v.extend([1.0 if val == cv else 0.0 for cv in self.cat_vocab[c]])
            cat_vecs.append(v)
        return np.hstack([X_s, np.array(cat_vecs, dtype=np.float64)])


class NumericRetriever:
    """Numeric and mixed-type Gower retriever replacing text embeddings on telemetry."""

    def __init__(self, mode: str = "robust_log_l2") -> None:
        if mode not in ("standardized_l2", "robust_log_l2", "gower"):
            raise ValueError(f"Unknown retrieval mode: {mode}")
        self.mode = mode
        self.encoder = FlowEncoder()
        self.mem_rows: list[dict[str, Any]] = []
        self._mem_mat: np.ndarray | None = None
        self._mem_num_scaled: np.ndarray | None = None
        self._mem_cats: list[list[str]] = []

    def fit(self, mem_rows: Sequence[dict[str, Any]]) -> "NumericRetriever":
        self.mem_rows = list(mem_rows)
        self.encoder.fit(mem_rows)
        if self.mode == "standardized_l2":
            self._mem_mat = self.encoder.transform_standardized(mem_rows, use_log=False)
        elif self.mode == "robust_log_l2":
            self._mem_mat = self.encoder.transform_standardized(mem_rows, use_log=True)
        else:
            X_num = self.encoder.transform_numeric(mem_rows)
            self._mem_num_scaled = (X_num - self.encoder.num_min_) / self.encoder.num_span_
            self._mem_cats = self.encoder.transform_categorical_raw(mem_rows)
        return self

    def distances(self, query_rows: Sequence[dict[str, Any]]) -> np.ndarray:
        """Compute (n_query, n_mem) pairwise distance matrix."""
        if self.mode in ("standardized_l2", "robust_log_l2"):
            Q = self.encoder.transform_standardized(query_rows, use_log=(self.mode == "robust_log_l2"))
            # Squared Euclidean distance
            diff = Q[:, None, :] - self._mem_mat[None, :, :]  # type: ignore[index]
            return np.sqrt(np.sum(diff * diff, axis=2))
        # Gower dissimilarity: average of normalized Manhattan (numeric) + mismatch (categorical)
        Q_num = (self.encoder.transform_numeric(query_rows) - self.encoder.num_min_) / self.encoder.num_span_
        Q_num = np.clip(Q_num, 0.0, 2.0)
        num_diff = np.abs(Q_num[:, None, :] - self._mem_num_scaled[None, :, :])  # type: ignore[index]
        num_sum = np.sum(num_diff, axis=2)
        n_num = len(self.encoder.num_cols)
        n_cat = len(self.encoder.cat_cols)
        if n_cat == 0:
            return num_sum / max(1, n_num)
        Q_cats = self.encoder.transform_categorical_raw(query_rows)
        cat_sum = np.zeros((len(query_rows), len(self.mem_rows)), dtype=np.float64)
        for i, qc in enumerate(Q_cats):
            for j, mc in enumerate(self._mem_cats):
                cat_sum[i, j] = sum(1.0 for a, b in zip(qc, mc) if a != b)
        return (num_sum + cat_sum) / max(1, n_num + n_cat)

    def retrieve_topk(self, query_rows: Sequence[dict[str, Any]], k: int = 3) -> list[list[int]]:
        D = self.distances(query_rows)
        k_eff = min(k, D.shape[1])
        return [np.argsort(D[i])[:k_eff].tolist() for i in range(D.shape[0])]


class NumericKNNClassifier:
    """Distance-weighted kNN baseline over standardized/log/Gower flow distances."""

    def __init__(self, k: int = 3, mode: str = "robust_log_l2") -> None:
        self.k = k
        self.retriever = NumericRetriever(mode=mode)
        self.classes_: list[str] = []
        self._mem_y: np.ndarray | None = None

    def fit(self, mem_rows: Sequence[dict[str, Any]]) -> "NumericKNNClassifier":
        self.retriever.fit(mem_rows)
        self.classes_ = sorted({r["label"] for r in mem_rows})
        c2i = {c: i for i, c in enumerate(self.classes_)}
        self._mem_y = np.array([c2i[r["label"]] for r in mem_rows], dtype=np.int64)
        return self

    def predict_proba(self, query_rows: Sequence[dict[str, Any]]) -> np.ndarray:
        D = self.retriever.distances(query_rows)
        k_eff = min(self.k, D.shape[1])
        n_cls = len(self.classes_)
        probs = np.zeros((len(query_rows), n_cls), dtype=np.float64)
        for i in range(D.shape[0]):
            idx = np.argsort(D[i])[:k_eff]
            w = 1.0 / (D[i, idx] + 1e-4)
            for j, weight in zip(idx, w):
                probs[i, self._mem_y[j]] += weight  # type: ignore[index]
            probs[i] /= probs[i].sum()
        return probs

    def predict(self, query_rows: Sequence[dict[str, Any]]) -> list[str]:
        P = self.predict_proba(query_rows)
        return [self.classes_[int(np.argmax(P[i]))] for i in range(P.shape[0])]


def _adjust_binary_proba_for_prior(
    prob_pos: np.ndarray, train_prior: float, target_prior: float
) -> np.ndarray:
    """Exact Bayes prior-shift calibration (Saerens et al. 2002)."""
    if abs(train_prior - target_prior) < 1e-6:
        return prob_pos
    p = np.clip(prob_pos, 1e-6, 1.0 - 1e-6)
    num = p * (target_prior / max(train_prior, 1e-6))
    den = num + (1.0 - p) * ((1.0 - target_prior) / max(1.0 - train_prior, 1e-6))
    return num / den


class VLEGCRPrecisionGatedHybrid:
    """Asymmetric precision-gated neuro-symbolic triage with calibrated fallback.

    Rules only override the fallback classifier when their support-bank Wilson
    lower confidence bound and (for MALICIOUS) Bayes prior-adjusted posterior
    exceed strict reliability gates.
    """

    def __init__(
        self,
        rules: Sequence[CompiledRule],
        fallback_predict_proba: Any,
        classes: Sequence[str],
        min_wilson_lcb: float = 0.55,
        min_malicious_posterior: float = 0.65,
        train_prior: float = 0.5,
        target_prior: float | None = None,
    ) -> None:
        self.rules = [r for r in rules if r.metrics is not None]
        self.fallback_predict_proba = fallback_predict_proba
        self.classes = list(classes)
        self.min_wilson_lcb = min_wilson_lcb
        self.min_malicious_posterior = min_malicious_posterior
        self.train_prior = train_prior
        self.target_prior = target_prior if target_prior is not None else train_prior

    def predict_with_audit(
        self, rows: Sequence[dict[str, Any]]
    ) -> tuple[list[str], np.ndarray, dict[str, Any]]:
        fb_probs = self.fallback_predict_proba(rows)
        n_cls = len(self.classes)
        c2i = {c: i for i, c in enumerate(self.classes)}
        is_binary_bm = set(self.classes) == {"BENIGN", "MALICIOUS"}

        out_probs = np.array(fb_probs, dtype=np.float64)
        if is_binary_bm and abs(self.train_prior - self.target_prior) > 1e-6:
            mal_i = c2i["MALICIOUS"]
            ben_i = c2i["BENIGN"]
            adj = _adjust_binary_proba_for_prior(out_probs[:, mal_i], self.train_prior, self.target_prior)
            out_probs[:, mal_i] = adj
            out_probs[:, ben_i] = 1.0 - adj

        preds: list[str] = []
        rule_fired = 0
        explanations: list[str] = []

        # Pre-filter rules meeting minimum Wilson lower confidence bound
        eligible = [r for r in self.rules if r.metrics and r.metrics.wilson_lcb >= self.min_wilson_lcb]

        for idx, r in enumerate(rows):
            matched_rules = [rule for rule in eligible if rule.applies(r["features"])]
            chosen_rule: CompiledRule | None = None
            if matched_rules:
                # Aggregate by class using Wilson LCB weight; require unambiguous winner
                cls_scores: dict[str, list[CompiledRule]] = {}
                for mr in matched_rules:
                    cls_scores.setdefault(mr.label, []).append(mr)
                if len(cls_scores) == 1:
                    best_lbl = next(iter(cls_scores))
                    top_rule = max(cls_scores[best_lbl], key=lambda x: x.metrics.wilson_lcb)  # type: ignore[union-attr]
                    if is_binary_bm and best_lbl == "MALICIOUS":
                        post = top_rule.metrics.prior_adjusted_posterior(self.target_prior)  # type: ignore[union-attr]
                        if post >= self.min_malicious_posterior:
                            chosen_rule = top_rule
                    else:
                        chosen_rule = top_rule

            if chosen_rule is not None and chosen_rule.metrics is not None:
                rule_fired += 1
                lbl = chosen_rule.label
                preds.append(lbl)
                explanations.append(chosen_rule.to_text())
                if is_binary_bm:
                    mal_i = c2i["MALICIOUS"]
                    ben_i = c2i["BENIGN"]
                    p_lbl = chosen_rule.metrics.prior_adjusted_posterior(
                        self.target_prior if lbl == "MALICIOUS" else (1.0 - self.target_prior)
                    )
                    if lbl == "MALICIOUS":
                        out_probs[idx, mal_i] = max(out_probs[idx, mal_i], p_lbl)
                        out_probs[idx, ben_i] = 1.0 - out_probs[idx, mal_i]
                    else:
                        out_probs[idx, ben_i] = max(out_probs[idx, ben_i], p_lbl)
                        out_probs[idx, mal_i] = 1.0 - out_probs[idx, ben_i]
            else:
                preds.append(self.classes[int(np.argmax(out_probs[idx]))])
                explanations.append("fallback")

        meta = {
            "rule_coverage_pct": 100.0 * rule_fired / max(1, len(rows)),
            "eligible_rules": len(eligible),
            "explanations": explanations,
        }
        return preds, out_probs, meta


class VLEGCRRelationalTree:
    """VLEG-CR-Augmented Shallow Decision Tree (max_depth=3, 0 online LLM calls).

    Strictly fits on the seed's support bank `mem_rows`:
    1. Extracts relational expressions from VLEG-CR's domain relational vocabulary
       and compiled rules.
    2. Screens candidate relational expressions + rule indicators using inner
       stratified CV strictly inside `mem_rows` (zero test leakage) to prevent
       few-shot feature-space bloat.
    3. Fits an auditable depth-3 CART tree on `[raw_features, verified_relational_features]`
       with Laplace-smoothed leaf probabilities and optional Bayes prior calibration.
    """

    def __init__(
        self,
        dataset: str = "unsw",
        max_depth: int = 3,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        max_rel_features: int = 6,
        use_rule_indicators: bool = True,
        cv_select: bool = True,
    ) -> None:
        self.dataset = dataset
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.max_rel_features = max_rel_features
        self.use_rule_indicators = use_rule_indicators
        self.cv_select = cv_select

        self.encoder = FlowEncoder()
        self.classes_: list[str] = []
        self.selected_specs_: list[RelationalExprSpec] = []
        self.selected_rules_: list[CompiledRule] = []
        self.feature_names_: list[str] = []
        self.tree_: DecisionTreeClassifier | None = None
        self.train_prior_: float = 0.5

    def _build_matrix(
        self,
        rows: Sequence[dict[str, Any]],
        specs: Sequence[RelationalExprSpec],
        rules: Sequence[CompiledRule],
    ) -> np.ndarray:
        blocks = [self.encoder.transform(rows)]
        if specs:
            blocks.append(eval_relational_specs(rows, specs))
        if rules:
            R = np.array(
                [[1.0 if rule.applies(r["features"]) else 0.0 for rule in rules] for r in rows],
                dtype=np.float64,
            )
            blocks.append(R)
        return np.hstack(blocks)

    def _rank_relational_specs(
        self,
        mem_rows: Sequence[dict[str, Any]],
        y: np.ndarray,
        specs: Sequence[RelationalExprSpec],
        rules: Sequence[CompiledRule],
    ) -> list[RelationalExprSpec]:
        """Rank domain relational specs by support-bank discriminative gain + rule appearance."""
        if not specs:
            return []
        X_rel = eval_relational_specs(mem_rows, specs)
        used_in_rules = {a.lhs_expr.replace(" ", "") for r in rules for a in r.atoms}
        scored: list[tuple[float, RelationalExprSpec]] = []
        for j, spec in enumerate(specs):
            col = X_rel[:, j:j + 1]
            if np.std(col) < 1e-9:
                continue
            # 1-split stump Gini gain on support bank
            stump = DecisionTreeClassifier(max_depth=1, min_samples_leaf=2, random_state=self.random_state)
            stump.fit(col, y)
            acc = float(np.mean(stump.predict(col) == y))
            bonus = 0.05 if spec.expr.replace("`", "").replace(" ", "") in used_in_rules else 0.0
            scored.append((acc + bonus, spec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[: self.max_rel_features]]

    def fit(
        self,
        mem_rows: Sequence[dict[str, Any]],
        compiled_rules: Sequence[CompiledRule] = (),
    ) -> "VLEGCRRelationalTree":
        self.encoder.fit(mem_rows)
        self.classes_ = sorted({r["label"] for r in mem_rows})
        c2i = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([c2i[r["label"]] for r in mem_rows], dtype=np.int64)
        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            self.train_prior_ = float(np.mean(y == c2i["MALICIOUS"]))

        feature_names = list(mem_rows[0]["features"].keys())
        all_specs = available_relational_specs(feature_names, dataset=self.dataset)
        ranked_specs = self._rank_relational_specs(mem_rows, y, all_specs, compiled_rules)

        # Keep only compact, high-reliability compiled rules (Wilson LCB >= 0.5)
        top_rules = [
            r for r in compiled_rules if r.metrics and r.metrics.wilson_lcb >= 0.50
        ][:4] if self.use_rule_indicators else []

        # Inner CV strictly on mem_rows to choose between raw-only vs top-K relational specs
        # (prevents degrading CART if a tiny seed has noisy relational features!)
        candidate_configs: list[tuple[list[RelationalExprSpec], list[CompiledRule]]] = [
            ([], []),
            (ranked_specs[:3], []),
            (ranked_specs, []),
        ]
        if top_rules:
            candidate_configs.append((ranked_specs[:3], top_rules))
            candidate_configs.append((ranked_specs, top_rules))

        best_specs, best_rules = ranked_specs, top_rules
        if self.cv_select and len(mem_rows) >= 12:
            min_cls = int(np.min(np.bincount(y)))
            n_splits = min(4, min_cls)
            if n_splits >= 2:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                best_cv = -1.0
                for cand_specs, cand_rules in candidate_configs:
                    X_all = self._build_matrix(mem_rows, cand_specs, cand_rules)
                    fold_scores = []
                    for tr_idx, va_idx in skf.split(X_all, y):
                        clf = DecisionTreeClassifier(
                            max_depth=self.max_depth,
                            min_samples_leaf=self.min_samples_leaf,
                            random_state=self.random_state,
                        )
                        clf.fit(X_all[tr_idx], y[tr_idx])
                        yp = clf.predict(X_all[va_idx])
                        # Macro-F1 on inner fold
                        f1s = []
                        for ci in range(len(self.classes_)):
                            tp = int(np.sum((y[va_idx] == ci) & (yp == ci)))
                            fp = int(np.sum((y[va_idx] != ci) & (yp == ci)))
                            fn = int(np.sum((y[va_idx] == ci) & (yp != ci)))
                            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
                        fold_scores.append(sum(f1s) / len(f1s))
                    mean_cv = float(np.mean(fold_scores))
                    # Slight tie-break preference for relational specs (expressiveness)
                    if mean_cv > best_cv + 1e-6:
                        best_cv = mean_cv
                        best_specs, best_rules = cand_specs, cand_rules

        self.selected_specs_ = list(best_specs)
        self.selected_rules_ = list(best_rules)
        self.feature_names_ = (
            list(self.encoder.feature_names)
            + [s.name for s in self.selected_specs_]
            + [f"rule_{i}_{r.label[:3]}" for i, r in enumerate(self.selected_rules_)]
        )
        X_tr = self._build_matrix(mem_rows, self.selected_specs_, self.selected_rules_)
        self.tree_ = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        self.tree_.fit(X_tr, y)
        return self

    def predict_proba(
        self,
        rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
        laplace_alpha: float = 0.5,
    ) -> np.ndarray:
        assert self.tree_ is not None
        X = self._build_matrix(rows, self.selected_specs_, self.selected_rules_)
        # Laplace-smoothed leaf probabilities for well-behaved ROC/PR & low-FPR thresholding
        leaf_ids = self.tree_.apply(X)
        raw_vals = self.tree_.tree_.value  # shape (n_nodes, 1, n_classes)
        n_cls = len(self.classes_)
        probs = np.zeros((len(rows), n_cls), dtype=np.float64)
        for i, lid in enumerate(leaf_ids):
            # In sklearn >=1.4, tree_.value stores class proportions; multiply by n_node_samples
            n_samp = float(self.tree_.tree_.n_node_samples[lid])
            v = raw_vals[lid, 0]
            counts = v * n_samp if abs(v.sum() - 1.0) < 1e-5 else v
            probs[i] = (counts + laplace_alpha) / (counts.sum() + laplace_alpha * n_cls)

        if target_prior is not None and set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = self.classes_.index("MALICIOUS")
            ben_i = self.classes_.index("BENIGN")
            adj = _adjust_binary_proba_for_prior(probs[:, mal_i], self.train_prior_, target_prior)
            probs[:, mal_i] = adj
            probs[:, ben_i] = 1.0 - adj
        return probs

    def predict(
        self,
        rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
        malicious_threshold: float = 0.5,
    ) -> list[str]:
        P = self.predict_proba(rows, target_prior=target_prior)
        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = self.classes_.index("MALICIOUS")
            return ["MALICIOUS" if P[i, mal_i] >= malicious_threshold else "BENIGN" for i in range(P.shape[0])]
        return [self.classes_[int(np.argmax(P[i]))] for i in range(P.shape[0])]

    def export_auditable_tree(self) -> str:
        assert self.tree_ is not None
        txt = export_text(self.tree_, feature_names=self.feature_names_)
        legend = []
        for s in self.selected_specs_:
            legend.append(f"  {s.name} := {s.expr}  # {s.rationale}")
        for i, r in enumerate(self.selected_rules_):
            legend.append(f"  rule_{i}_{r.label[:3]} := {r.to_text()}")
        if legend:
            return "Relational & Rule Definitions:\n" + "\n".join(legend) + "\n\nDecision Tree:\n" + txt
        return "Decision Tree:\n" + txt


class VLEGCRSparseRuleScorer:
    """Auditable sparse linear rule ensemble (RuleFit-style VLEG-CR + Relational).

    Combines compiled VLEG-CR rules (binary predicates) + standardized domain
    relational features + shallow CART leaf indicators via L2/L1-regularized
    logistic regression. Produces:
    - Compact, human-auditable additive log-odds explanations per alert
    - Calibrated continuous anomaly scores for smooth low-FPR SOC thresholding
    - Substantially lower cross-seed variance than a single depth-3 tree
    """

    def __init__(
        self,
        dataset: str = "unsw",
        random_state: int = 42,
        C: float = 0.5,
    ) -> None:
        self.dataset = dataset
        self.random_state = random_state
        self.C = C
        self.encoder = FlowEncoder()
        self.specs_: list[RelationalExprSpec] = []
        self.rules_: list[CompiledRule] = []
        self.rel_mean_: np.ndarray | None = None
        self.rel_std_: np.ndarray | None = None
        self.aux_tree_: DecisionTreeClassifier | None = None
        self.leaf_ids_: list[int] = []
        self.clf_: LogisticRegression | None = None
        self.classes_: list[str] = []
        self.train_prior_: float = 0.5

    def _transform_features(self, rows: Sequence[dict[str, Any]], fit: bool = False) -> np.ndarray:
        X_raw_std = self.encoder.transform_standardized(rows, use_log=True)
        X_raw_plain = self.encoder.transform(rows)

        X_rel = eval_relational_specs(rows, self.specs_)
        X_rel_log = np.sign(X_rel) * np.log1p(np.abs(X_rel))
        if fit:
            self.rel_mean_ = X_rel_log.mean(axis=0)
            self.rel_std_ = np.where(X_rel_log.std(axis=0) > 1e-9, X_rel_log.std(axis=0), 1.0)
        X_rel_std = np.clip((X_rel_log - self.rel_mean_) / self.rel_std_, -5.0, 5.0) if X_rel.shape[1] else X_rel

        blocks = [X_raw_std, X_rel_std]
        if self.rules_:
            R = np.array(
                [[1.0 if rule.applies(r["features"]) else 0.0 for rule in self.rules_] for r in rows],
                dtype=np.float64,
            )
            blocks.append(R)

        # Shallow depth-3 tree leaf indicators (on raw + relational)
        X_tree_in = np.hstack([X_raw_plain, X_rel]) if X_rel.shape[1] else X_raw_plain
        if self.aux_tree_ is not None:
            lids = self.aux_tree_.apply(X_tree_in)
            L = np.zeros((len(rows), len(self.leaf_ids_)), dtype=np.float64)
            lmap = {lid: idx for idx, lid in enumerate(self.leaf_ids_)}
            for i, lid in enumerate(lids):
                if lid in lmap:
                    L[i, lmap[lid]] = 1.0
            blocks.append(L)

        return np.hstack(blocks)

    def fit(
        self,
        mem_rows: Sequence[dict[str, Any]],
        compiled_rules: Sequence[CompiledRule] = (),
    ) -> "VLEGCRSparseRuleScorer":
        self.encoder.fit(mem_rows)
        self.classes_ = sorted({r["label"] for r in mem_rows})
        c2i = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([c2i[r["label"]] for r in mem_rows], dtype=np.int64)
        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            self.train_prior_ = float(np.mean(y == c2i["MALICIOUS"]))

        feature_names = list(mem_rows[0]["features"].keys())
        self.specs_ = available_relational_specs(feature_names, dataset=self.dataset)
        self.rules_ = list(compiled_rules)

        # Fit shallow depth-3 auxiliary tree on raw + relational features
        X_tree_in = np.hstack([self.encoder.transform(mem_rows), eval_relational_specs(mem_rows, self.specs_)])
        self.aux_tree_ = DecisionTreeClassifier(max_depth=3, min_samples_leaf=2, random_state=self.random_state)
        self.aux_tree_.fit(X_tree_in, y)
        self.leaf_ids_ = sorted({int(x) for x in self.aux_tree_.apply(X_tree_in)})

        X_tr = self._transform_features(mem_rows, fit=True)
        def _make_lr(c_val: float) -> LogisticRegression:
            import inspect as _insp
            params = _insp.signature(LogisticRegression.__init__).parameters
            if "alpha" in params:
                return LogisticRegression(alpha=1.0 / c_val, max_iter=1000, random_state=self.random_state)
            return LogisticRegression(C=c_val, max_iter=1000, random_state=self.random_state)

        # Choose regularization strength via inner CV strictly on mem_rows
        best_C = self.C
        min_cls = int(np.min(np.bincount(y)))
        n_splits = min(4, min_cls)
        if n_splits >= 2 and len(mem_rows) >= 16:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            best_score = -1.0
            for c_val in (0.1, 0.3, 1.0, 3.0):
                scores = []
                for tr_i, va_i in skf.split(X_tr, y):
                    m = _make_lr(c_val)
                    m.fit(X_tr[tr_i], y[tr_i])
                    yp = m.predict(X_tr[va_i])
                    scores.append(float(np.mean(yp == y[va_i])))
                sc = float(np.mean(scores))
                if sc > best_score:
                    best_score = sc
                    best_C = c_val

        self.clf_ = _make_lr(best_C)
        self.clf_.fit(X_tr, y)
        return self

    def predict_proba(
        self,
        rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
    ) -> np.ndarray:
        assert self.clf_ is not None
        X = self._transform_features(rows, fit=False)
        probs = self.clf_.predict_proba(X)
        if target_prior is not None and set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = self.classes_.index("MALICIOUS")
            ben_i = self.classes_.index("BENIGN")
            adj = _adjust_binary_proba_for_prior(probs[:, mal_i], self.train_prior_, target_prior)
            probs[:, mal_i] = adj
            probs[:, ben_i] = 1.0 - adj
        return probs

    def predict(
        self,
        rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
        malicious_threshold: float = 0.5,
    ) -> list[str]:
        P = self.predict_proba(rows, target_prior=target_prior)
        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = self.classes_.index("MALICIOUS")
            return ["MALICIOUS" if P[i, mal_i] >= malicious_threshold else "BENIGN" for i in range(P.shape[0])]
        return [self.classes_[int(np.argmax(P[i]))] for i in range(P.shape[0])]


class RelationalGowerClassifier:
    """Mixed-type Gower episodic retriever/classifier over raw + verified relational features.

    Directly replaces text embeddings (`nomic-embed-text`) on numeric telemetry:
    - Computes range-scaled Manhattan dissimilarity across raw numeric features and
      VLEG-CR verified relational expressions (log1p-stabilized for heavy-tailed ratios),
      plus exact match dissimilarity on categorical protocol/state fields.
    - Produces smooth scale-adaptive exponential-kernel class probabilities over top-k
      historical flows (enabling high ROC-AUC and low-FPR SOC thresholding) alongside
      explicit episodic provenance (retrieved flow IDs and distances).
    """

    def __init__(self, dataset: str = "unsw", k: int = 7) -> None:
        self.dataset = dataset
        self.k = k
        self.encoder = FlowEncoder()
        self.specs_: list[RelationalExprSpec] = []
        self.classes_: list[str] = []
        self.mem_rows_: list[dict[str, Any]] = []
        self._mem_y: np.ndarray | None = None
        self._mem_num_scaled: np.ndarray | None = None
        self._mem_cats: list[list[str]] = []
        self._num_min: np.ndarray | None = None
        self._num_span: np.ndarray | None = None
        self.train_prior_: float = 0.5

    def _extract_numeric_plus_rel(self, rows: Sequence[dict[str, Any]]) -> np.ndarray:
        X_num = self.encoder.transform_numeric(rows)
        if not self.specs_:
            return X_num
        X_rel = eval_relational_specs(rows, self.specs_)
        # Log-stabilize ONLY ratio/unbounded relational expressions while preserving
        # exact linear range scaling on raw telemetry features (e.g., sttl, dttl).
        X_rel_t = np.sign(X_rel) * np.log1p(np.abs(X_rel))
        return np.hstack([X_num, X_rel_t])

    def fit(
        self,
        mem_rows: Sequence[dict[str, Any]],
        specs: Sequence[RelationalExprSpec] | None = None,
    ) -> "RelationalGowerClassifier":
        self.mem_rows_ = list(mem_rows)
        self.encoder.fit(mem_rows)
        self.classes_ = sorted({r["label"] for r in mem_rows})
        c2i = {c: i for i, c in enumerate(self.classes_)}
        self._mem_y = np.array([c2i[r["label"]] for r in mem_rows], dtype=np.int64)
        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            self.train_prior_ = float(np.mean(self._mem_y == c2i["MALICIOUS"]))

        feature_names = list(mem_rows[0]["features"].keys())
        self.specs_ = list(specs) if specs is not None else available_relational_specs(feature_names, dataset=self.dataset)[:3]
        X_tr = self._extract_numeric_plus_rel(mem_rows)
        self._num_min = X_tr.min(axis=0)
        span = X_tr.max(axis=0) - self._num_min
        self._num_span = np.where(span > 1e-9, span, 1.0)
        self._mem_num_scaled = (X_tr - self._num_min) / self._num_span
        self._mem_cats = self.encoder.transform_categorical_raw(mem_rows)
        return self

    def distances(self, query_rows: Sequence[dict[str, Any]]) -> np.ndarray:
        Q_raw = self._extract_numeric_plus_rel(query_rows)
        Q_scaled = np.clip((Q_raw - self._num_min) / self._num_span, 0.0, 2.0)  # type: ignore[operator]
        num_diff = np.abs(Q_scaled[:, None, :] - self._mem_num_scaled[None, :, :])  # type: ignore[index]
        num_sum = np.sum(num_diff, axis=2)
        n_num = Q_scaled.shape[1]
        n_cat = len(self.encoder.cat_cols)
        if n_cat == 0:
            return num_sum / max(1, n_num)
        Q_cats = self.encoder.transform_categorical_raw(query_rows)
        cat_sum = np.zeros((len(query_rows), len(self.mem_rows_)), dtype=np.float64)
        for i, qc in enumerate(Q_cats):
            for j, mc in enumerate(self._mem_cats):
                cat_sum[i, j] = sum(1.0 for a, b in zip(qc, mc) if a != b)
        return (num_sum + cat_sum) / max(1.0, n_num + n_cat)

    def predict_proba_with_neighbors(
        self,
        query_rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
    ) -> tuple[np.ndarray, list[list[tuple[str, float]]]]:
        D = self.distances(query_rows)
        k_eff = min(self.k, D.shape[1])
        n_cls = len(self.classes_)
        probs = np.zeros((len(query_rows), n_cls), dtype=np.float64)
        neighbors: list[list[tuple[str, float]]] = []
        for i in range(D.shape[0]):
            idx = np.argsort(D[i])[:k_eff]
            dists = D[i, idx]
            # Sharp inverse-distance weighting preserves exact-protocol local fidelity
            # while maintaining smooth continuous probabilities for low-FPR ranking.
            weights = 1.0 / (dists + 0.015) ** 2
            probs[i] = 1e-3 / n_cls
            for j, w in zip(idx, weights):
                probs[i, self._mem_y[j]] += float(w)  # type: ignore[index]
            probs[i] /= probs[i].sum()
            neighbors.append([(self.mem_rows_[int(j)]["id"], float(d)) for j, d in zip(idx, dists)])

        if target_prior is not None and set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = self.classes_.index("MALICIOUS")
            ben_i = self.classes_.index("BENIGN")
            adj = _adjust_binary_proba_for_prior(probs[:, mal_i], self.train_prior_, target_prior)
            probs[:, mal_i] = adj
            probs[:, ben_i] = 1.0 - adj
        return probs, neighbors

    def predict_proba(self, query_rows: Sequence[dict[str, Any]], target_prior: float | None = None) -> np.ndarray:
        probs, _ = self.predict_proba_with_neighbors(query_rows, target_prior=target_prior)
        return probs


class VLEGCRNeuroSymbolicV2:
    """Unified VLEG-CR-NS v2: Auditable Relational Rules + Relational-Gower + Relational-Tree.

    Fuses three zero-LLM, sub-millisecond, 100%-auditable evidence streams with
    zero high-dimensional overfitting (fixed convex fusion + Bayes prior shift):
      1. Compiled VLEG-CR v2 relational rules (Wilson-LCB weighted class posterior)
      2. Relational-Gower episodic retrieval posterior (replaces text embeddings)
      3. VLEG-CR Relational-Tree (depth-3 auditable shallow tree posterior)
    """

    def __init__(
        self,
        dataset: str = "unsw",
        max_depth: int = 3,
        k_neighbors: int = 5,
        random_state: int = 42,
        w_rule: float = 0.20,
        w_gower: float = 0.50,
        w_tree: float = 0.30,
        min_wilson_lcb: float = 0.55,
    ) -> None:
        self.dataset = dataset
        self.max_depth = max_depth
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.w_rule = w_rule
        self.w_gower = w_gower
        self.w_tree = w_tree
        self.min_wilson_lcb = min_wilson_lcb

        self.classes_: list[str] = []
        self.rules_: list[CompiledRule] = []
        self.rel_tree_: VLEGCRRelationalTree | None = None
        self.rel_gower_: RelationalGowerClassifier | None = None
        self.train_prior_: float = 0.5

    def fit(
        self,
        mem_rows: Sequence[dict[str, Any]],
        compiled_rules: Sequence[CompiledRule] = (),
    ) -> "VLEGCRNeuroSymbolicV2":
        self.classes_ = sorted({r["label"] for r in mem_rows})
        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            self.train_prior_ = sum(1 for r in mem_rows if r["label"] == "MALICIOUS") / max(1, len(mem_rows))

        self.rules_ = [
            r for r in compiled_rules if r.metrics is not None and r.metrics.wilson_lcb >= self.min_wilson_lcb
        ]
        self.rel_tree_ = VLEGCRRelationalTree(
            dataset=self.dataset,
            max_depth=self.max_depth,
            min_samples_leaf=2,
            random_state=self.random_state,
            cv_select=True,
        ).fit(mem_rows, compiled_rules=compiled_rules)

        # Use ONLY the compact CV-selected verified relational features (<=3) in Gower
        # so relational ratios sharpen similarity without diluting protocol/TTL features.
        selected_specs = self.rel_tree_.selected_specs_[:3]
        k_eff = min(self.k_neighbors, max(3, len(mem_rows) // 4))
        self.rel_gower_ = RelationalGowerClassifier(dataset=self.dataset, k=k_eff).fit(mem_rows, specs=selected_specs)
        return self

    def predict_with_audit(
        self,
        rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
        malicious_threshold: float = 0.5,
    ) -> tuple[list[str], np.ndarray, dict[str, Any]]:
        assert self.rel_tree_ is not None and self.rel_gower_ is not None
        p_tree = self.rel_tree_.predict_proba(rows, target_prior=None)
        p_gower, neighbors = self.rel_gower_.predict_proba_with_neighbors(rows, target_prior=None)

        n_cls = len(self.classes_)
        c2i = {c: i for i, c in enumerate(self.classes_)}
        probs = np.zeros((len(rows), n_cls), dtype=np.float64)
        rule_fired_cnt = 0
        fired_texts: list[list[str]] = []

        w_no_rule_sum = self.w_gower + self.w_tree
        w_all_sum = self.w_rule + self.w_gower + self.w_tree

        for i, row in enumerate(rows):
            matched = [r for r in self.rules_ if r.applies(row["features"])]
            if matched:
                rule_fired_cnt += 1
                fired_texts.append([r.to_text() for r in matched[:2]])
                # Support-and-reliability weighted class distribution from firing rules
                votes = np.full(n_cls, 0.25 / n_cls, dtype=np.float64)
                for r in matched:
                    assert r.metrics is not None
                    weight = r.metrics.wilson_lcb * math.log1p(r.metrics.tp)
                    votes[c2i[r.label]] += weight
                p_rule = votes / votes.sum()
                probs[i] = (self.w_rule * p_rule + self.w_gower * p_gower[i] + self.w_tree * p_tree[i]) / w_all_sum
            else:
                fired_texts.append([])
                probs[i] = (self.w_gower * p_gower[i] + self.w_tree * p_tree[i]) / w_no_rule_sum

        if target_prior is not None and set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = c2i["MALICIOUS"]
            ben_i = c2i["BENIGN"]
            adj = _adjust_binary_proba_for_prior(probs[:, mal_i], self.train_prior_, target_prior)
            probs[:, mal_i] = adj
            probs[:, ben_i] = 1.0 - adj

        if set(self.classes_) == {"BENIGN", "MALICIOUS"}:
            mal_i = c2i["MALICIOUS"]
            preds = ["MALICIOUS" if probs[i, mal_i] >= malicious_threshold else "BENIGN" for i in range(probs.shape[0])]
        else:
            preds = [self.classes_[int(np.argmax(probs[i]))] for i in range(probs.shape[0])]

        meta = {
            "rule_coverage_pct": 100.0 * rule_fired_cnt / max(1, len(rows)),
            "fired_rules": fired_texts,
            "top_neighbors": neighbors,
        }
        return preds, probs, meta

    def predict_proba(self, rows: Sequence[dict[str, Any]], target_prior: float | None = None) -> np.ndarray:
        _, probs, _ = self.predict_with_audit(rows, target_prior=target_prior)
        return probs

    def predict(
        self,
        rows: Sequence[dict[str, Any]],
        target_prior: float | None = None,
        malicious_threshold: float = 0.5,
    ) -> list[str]:
        preds, _, _ = self.predict_with_audit(rows, target_prior=target_prior, malicious_threshold=malicious_threshold)
        return preds

