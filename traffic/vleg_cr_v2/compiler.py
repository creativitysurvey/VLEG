"""Safe relational rule compiler, max-margin threshold calibration, and IREP pruning.

Decouples LLM symbolic structure search from deterministic numerical calibration:
- Parses conjunctive IF ... THEN label = <CLASS> rules containing either raw
  features or safe cross-feature arithmetic expressions (e.g.,
  `(sbytes + 1) / (dbytes + 1) > 4.0`, `abs(sttl - dttl) > 50`, `sbytes > dbytes`).
- Rejects exact-equality memorization on continuous fields.
- Performs max-margin midpoint threshold calibration on the support bank.
- Performs IREP-style greedy clause pruning to eliminate single-sample overfitting.
- Computes Laplace, Wilson LCB, and Bayes prior-calibrated precision metrics.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}

BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "min": min,
    "max": max,
}

CONTINUOUS_NO_NONZERO_EQ = {
    "dur",
    "rate",
    "sload",
    "dload",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "sbytes",
    "dbytes",
    "tcprtt",
    "synack",
    "ackdat",
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
}

COMP_SPLIT_RE = re.compile(r"(==|!=|>=|<=|>|<|\bis\b)", re.IGNORECASE)
AND_SPLIT_RE = re.compile(r"\band\b", re.IGNORECASE)


@dataclass(frozen=True)
class Atom:
    """Single relational comparison predicate: `lhs_expr <op> rhs`."""

    lhs_expr: str
    op: str
    rhs_kind: str  # "literal" | "expr"
    rhs_value: Any  # float | str (if literal) or str expression (if expr)
    is_numeric: bool = True

    def format(self) -> str:
        if self.rhs_kind == "literal":
            if isinstance(self.rhs_value, str):
                return f'{self.lhs_expr} {self.op} "{self.rhs_value}"'
            if isinstance(self.rhs_value, float):
                return f"{self.lhs_expr} {self.op} {_fmt_num(self.rhs_value)}"
            return f"{self.lhs_expr} {self.op} {self.rhs_value}"
        return f"{self.lhs_expr} {self.op} {self.rhs_value}"

    def is_relational(self) -> bool:
        """True if atom involves >=2 distinct features or arithmetic operators."""
        if self.rhs_kind == "expr":
            return True
        if any(ch in self.lhs_expr for ch in "+-*/("):
            return True
        return False


@dataclass
class RuleMetrics:
    """Support-bank evaluation statistics for a compiled rule."""

    tp: int
    fp: int
    n_pos: int
    n_neg: int
    precision: float
    laplace_precision: float
    wilson_lcb: float
    recall: float
    fpr: float
    support: int
    objective: float

    def prior_adjusted_posterior(self, target_prior: float) -> float:
        """Bayes posterior P(rule_label | fires, target_prior) with Jeffreys smoothing."""
        tpr = (self.tp + 0.5) / (self.n_pos + 1.0)
        fpr_s = (self.fp + 0.5) / (self.n_neg + 1.0)
        num = tpr * target_prior
        den = num + fpr_s * (1.0 - target_prior)
        return num / den if den > 0 else 0.0


@dataclass
class CompiledRule:
    """Executable relational conjunctive rule with provenance and reliability stats."""

    atoms: tuple[Atom, ...]
    label: str
    raw_text: str = ""
    rationale: str = ""
    source_ids: tuple[str, ...] = ()
    metrics: RuleMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def applies(self, features: dict[str, Any]) -> bool:
        for atom in self.atoms:
            if not eval_atom(atom, features):
                return False
        return True

    def is_relational(self) -> bool:
        return any(a.is_relational() for a in self.atoms)

    def to_text(self) -> str:
        return format_rule(self.atoms, self.label, self.rationale)


def _fmt_num(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) < 1e-9 and abs(val) < 1e9:
        return str(int(round(val)))
    return f"{val:.4g}"


def _clean_nice_threshold(lo: float, hi: float) -> float:
    """Compute a human-readable max-margin midpoint strictly inside (lo, hi)."""
    if lo > 0 and hi > 0 and hi / lo > 4.0:
        mid = math.sqrt(lo * hi)
    else:
        mid = 0.5 * (lo + hi)
    # Try rounding to 2..4 significant figures if still strictly inside (lo, hi)
    for sig in (2, 3, 4):
        if mid == 0:
            cand = 0.0
        else:
            exp = math.floor(math.log10(abs(mid)))
            cand = round(mid, sig - 1 - exp)
        if lo < cand < hi:
            return float(cand)
    return float(mid)


def _validate_ast(node: ast.AST, allowed_features: set[str]) -> set[str]:
    """Validate that an AST uses only whitelisted arithmetic and feature names."""
    used: set[str] = set()
    if isinstance(node, ast.Expression):
        return _validate_ast(node.body, allowed_features)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float, str)) or isinstance(node.value, bool):
            raise ValueError(f"Unsupported literal type: {type(node.value).__name__}")
        return used
    if isinstance(node, ast.Name):
        if node.id not in allowed_features:
            raise ValueError(f"Unknown feature: {node.id}")
        used.add(node.id)
        return used
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        return _validate_ast(node.operand, allowed_features)
    if isinstance(node, ast.BinOp):
        if type(node.op) not in BIN_OPS:
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        used |= _validate_ast(node.left, allowed_features)
        used |= _validate_ast(node.right, allowed_features)
        return used
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCS:
            raise ValueError("Unsupported function call in expression")
        if node.keywords:
            raise ValueError("Keyword arguments not allowed")
        for arg in node.args:
            used |= _validate_ast(arg, allowed_features)
        return used
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


_EXPR_CACHE: dict[tuple[str, frozenset[str]], ast.AST] = {}


def _compile_expr_ast(expr: str, allowed_features: Iterable[str]) -> ast.AST:
    feat_set = frozenset(allowed_features)
    key = (expr.strip(), feat_set)
    cached = _EXPR_CACHE.get(key)
    if cached is not None:
        return cached
    tree = ast.parse(expr.strip(), mode="eval")
    _validate_ast(tree, set(feat_set))
    _EXPR_CACHE[key] = tree
    return tree


def _eval_node(node: ast.AST, features: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, features)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return features[node.id]
    if isinstance(node, ast.UnaryOp):
        val = float(_eval_node(node.operand, features))
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = float(_eval_node(node.left, features))
        right = float(_eval_node(node.right, features))
        if isinstance(node.op, ast.Div):
            if abs(right) < 1e-12:
                return None
            return left / right
        return BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call):
        fn = SAFE_FUNCS[node.func.id]  # type: ignore[union-attr]
        args = [_eval_node(a, features) for a in node.args]
        if any(a is None for a in args):
            return None
        return fn(*[float(a) for a in args])
    return None


_NON_IDENT_CACHE: dict[frozenset[str], tuple[tuple[str, str], ...]] = {}


def _non_identifier_aliases(feat_keys: Iterable[str]) -> tuple[tuple[str, str], ...]:
    fset = frozenset(feat_keys)
    cached = _NON_IDENT_CACHE.get(fset)
    if cached is not None:
        return cached
    pairs = tuple(
        (feat, "__f_" + re.sub(r"[^0-9a-zA-Z_]", "_", feat))
        for feat in sorted(fset, key=len, reverse=True)
        if not feat.isidentifier()
    )
    _NON_IDENT_CACHE[fset] = pairs
    return pairs


def _restore_human_expr(expr: str, alias_map: dict[str, str]) -> str:
    """Restore internal `__f_*` aliases back to backticked original feature names."""
    if not alias_map:
        return expr
    out = expr
    for alias, orig in sorted(alias_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        out = out.replace(alias, f"`{orig}`")
    return out


def eval_expr(expr: str, features: dict[str, Any]) -> Any:
    """Safely evaluate an expression string over `features`; returns None on error."""
    key = expr.strip()
    unquoted = key[1:-1] if (len(key) >= 2 and key[0] == "`" and key[-1] == "`") else key
    if unquoted in features:
        val = features[unquoted]
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    try:
        pairs = _non_identifier_aliases(features.keys())
        if pairs:
            norm_expr = key
            eval_feats = dict(features)
            for orig, alias in pairs:
                eval_feats[alias] = features[orig]
                if orig in norm_expr:
                    norm_expr = norm_expr.replace(f"`{orig}`", alias).replace(f'"{orig}"', alias).replace(orig, alias)
            tree = _compile_expr_ast(norm_expr, eval_feats.keys())
            val = _eval_node(tree, eval_feats)
        else:
            tree = _compile_expr_ast(key, features.keys())
            val = _eval_node(tree, features)
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    except Exception:
        return None


def eval_atom(atom: Atom, features: dict[str, Any]) -> bool:
    """Evaluate a single relational Atom on a feature dictionary."""
    lhs = eval_expr(atom.lhs_expr, features)
    if lhs is None:
        return False
    if atom.rhs_kind == "expr":
        rhs = eval_expr(str(atom.rhs_value), features)
        if rhs is None:
            return False
    else:
        rhs = atom.rhs_value
    try:
        if isinstance(lhs, str) or isinstance(rhs, str):
            if atom.op not in ("==", "!="):
                return False
            return OPS[atom.op](str(lhs), str(rhs))
        return bool(OPS[atom.op](float(lhs), float(rhs)))
    except Exception:
        return False


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _normalize_feature_names_for_spaces(clause: str, features: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Map feature names containing spaces/slashes (e.g. CICIDS2017) to safe identifiers."""
    alias_to_orig: dict[str, str] = {}
    out = clause
    # Sort longest first to avoid partial prefix replacement
    for feat in sorted(features.keys(), key=len, reverse=True):
        if not feat.isidentifier():
            alias = "__f_" + re.sub(r"[^0-9a-zA-Z_]", "_", feat)
            alias_to_orig[alias] = feat
            out = out.replace(f"`{feat}`", alias).replace(f'"{feat}"', alias).replace(feat, alias)
    return out, alias_to_orig


def parse_label(text: str, valid_labels: Sequence[str] | None = None) -> str | None:
    """Extract consequent label from THEN clause."""
    parts = re.split(r"\bthen\b", text, flags=re.IGNORECASE)
    if len(parts) < 2:
        return None
    after = parts[-1]
    if valid_labels is None:
        m = re.search(r"(?:label\s*=\s*)?[\"`']?([A-Za-z0-9_\-]+)[\"`']?", after.strip())
        # Prefer explicit BENIGN / MALICIOUS if present
        bm = re.findall(r"\b(BENIGN|MALICIOUS)\b", after, flags=re.IGNORECASE)
        if bm:
            return bm[0].upper()
        return m.group(1) if m else None
    # Match longest valid label first
    for lbl in sorted(valid_labels, key=len, reverse=True):
        if re.search(rf"(?:label\s*=\s*)?[\"`']?{re.escape(lbl)}[\"`']?(?:\b|$)", after, flags=re.IGNORECASE):
            return lbl
    return None


def parse_relational_rule(
    text: str,
    features: dict[str, Any],
    valid_labels: Sequence[str] | None = None,
) -> tuple[list[Atom] | None, str | None, str]:
    """Parse an `if <cond_1> and <cond_2> ... then label = <CLASS>` rule.

    Returns `(atoms, pred_label, error_message)`. On failure, `atoms` is None.
    """
    if not text or not isinstance(text, str):
        return None, None, "empty rule text"
    m = re.search(r"\bif\b(.*?)\bthen\b", text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None, None, "no complete IF/THEN condition"
    pred_lbl = parse_label(text, valid_labels=valid_labels)
    if pred_lbl is None:
        return None, None, "no valid consequent label found after THEN"

    clause = m.group(1).strip()
    if re.search(r"\bor\b", clause, flags=re.IGNORECASE):
        return None, pred_lbl, "disjunctive OR not supported in conjunctive rule grammar"
    if ">>" in clause or "<<" in clause:
        return None, pred_lbl, "ambiguous bitshift/>> comparison"

    norm_clause, alias_map = _normalize_feature_names_for_spaces(clause, features)
    # Build extended feature key set (with aliases if needed)
    feat_keys = set(features.keys()) | set(alias_map.keys())
    raw_parts = [p.strip().strip(",") for p in AND_SPLIT_RE.split(norm_clause) if p.strip().strip(",")]
    if not raw_parts:
        return None, pred_lbl, "empty antecedent"

    atoms: list[Atom] = []
    for part in raw_parts:
        part = _strip_outer_parens(part).replace("`", "")
        pieces = COMP_SPLIT_RE.split(part)
        if len(pieces) != 3:
            return None, pred_lbl, f"could not parse comparison atom: {part!r}"
        lhs_raw, op_raw, rhs_raw = pieces[0].strip(), pieces[1].strip(), pieces[2].strip()
        op = "==" if op_raw.lower() == "is" else op_raw
        if op not in OPS:
            return None, pred_lbl, f"unsupported operator: {op!r}"
        if not lhs_raw or not rhs_raw:
            return None, pred_lbl, f"empty operand in atom: {part!r}"

        # Validate LHS as safe AST over features
        try:
            lhs_tree = _compile_expr_ast(lhs_raw, feat_keys)
            used_lhs = _validate_ast(lhs_tree, feat_keys)
        except Exception as exc:
            return None, pred_lbl, f"invalid LHS expression {lhs_raw!r}: {exc}"
        if not used_lhs:
            return None, pred_lbl, f"LHS has no feature reference: {lhs_raw!r}"

        # Parse RHS: string literal, numeric literal, or feature/arithmetic expression
        rhs_clean = rhs_raw.strip()
        is_quoted = (
            (rhs_clean.startswith('"') and rhs_clean.endswith('"'))
            or (rhs_clean.startswith("'") and rhs_clean.endswith("'"))
        )
        if is_quoted:
            rhs_kind = "literal"
            rhs_val: Any = rhs_clean[1:-1]
            is_num = False
        else:
            # Try numeric literal first
            try:
                num = float(rhs_clean)
                if not math.isfinite(num):
                    raise ValueError("non-finite")
                rhs_kind = "literal"
                rhs_val = num
                is_num = True
            except ValueError:
                # Could be a feature/arithmetic expression OR an unquoted categorical string (e.g., tcp, FIN)
                try:
                    rhs_tree = _compile_expr_ast(rhs_clean, feat_keys)
                    used_rhs = _validate_ast(rhs_tree, feat_keys)
                    if used_rhs:
                        rhs_kind = "expr"
                        rhs_val = rhs_clean
                        is_num = True
                    else:
                        rhs_kind = "literal"
                        rhs_val = rhs_clean
                        is_num = False
                except Exception:
                    # Only treat bare alphanumeric token as string literal for ==/!= on categorical feature
                    if op in ("==", "!=") and re.fullmatch(r"[A-Za-z0-9_\-\.]+", rhs_clean):
                        rhs_kind = "literal"
                        rhs_val = rhs_clean
                        is_num = False
                    else:
                        return None, pred_lbl, f"invalid RHS {rhs_raw!r}"

        # Verify categorical vs numeric compatibility on sample feature dict
        sample_lhs = eval_expr(lhs_raw, _alias_features(features, alias_map))
        if isinstance(sample_lhs, str):
            is_num = False
            if op not in ("==", "!="):
                return None, pred_lbl, f"ordering op {op} on categorical feature {lhs_raw}"
            if rhs_kind == "literal":
                rhs_val = str(rhs_val)
        elif not is_num and rhs_kind == "literal":
            return None, pred_lbl, f"string literal {rhs_val!r} compared with numeric expr {lhs_raw}"

        human_lhs = _restore_human_expr(lhs_raw, alias_map)
        human_rhs = _restore_human_expr(str(rhs_val), alias_map) if rhs_kind == "expr" else rhs_val
        atoms.append(Atom(lhs_expr=human_lhs, op=op, rhs_kind=rhs_kind, rhs_value=human_rhs, is_numeric=is_num))

    return atoms, pred_lbl, ""


def _alias_features(features: dict[str, Any], alias_map: dict[str, str]) -> dict[str, Any]:
    if not alias_map:
        return features
    ext = dict(features)
    for alias, orig in alias_map.items():
        ext[alias] = features[orig]
    return ext


def check_memorization(atoms: Sequence[Atom]) -> str:
    """Block exact equality against nonzero literals on continuous fields."""
    for atom in atoms:
        if (
            atom.op == "=="
            and atom.rhs_kind == "literal"
            and atom.lhs_expr.strip() in CONTINUOUS_NO_NONZERO_EQ
            and isinstance(atom.rhs_value, (int, float))
            and abs(float(atom.rhs_value)) > 1e-12
        ):
            return (
                f"Do not use exact equality (== {atom.rhs_value}) on continuous field "
                f"`{atom.lhs_expr}`; use >=, <=, >, or < instead."
            )
    return ""


def format_rule(atoms: Sequence[Atom], label: str, rationale: str = "") -> str:
    cond = " and ".join(a.format() for a in atoms)
    base = f"if {cond} then label = {label}"
    if rationale:
        return f"{base}. Rationale: {rationale.strip()}"
    return base


def wilson_lower_bound(tp: int, n: int, z: float = 1.28155) -> float:
    """One-sided Wilson score lower confidence bound (default z=1.28155 -> 90%)."""
    if n <= 0:
        return 0.0
    p = tp / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom)


def score_rule(
    atoms: Sequence[Atom],
    rule_label: str,
    rows: Sequence[dict[str, Any]],
    fp_penalty: float = 2.0,
    complexity_penalty: float = 0.015,
    z_wilson: float = 1.28155,
) -> RuleMetrics:
    """Evaluate conjunctive `atoms` on `rows` and compute regularized objective."""
    tp = 0
    fp = 0
    n_pos = 0
    n_neg = 0
    for row in rows:
        is_pos = row["label"] == rule_label
        if is_pos:
            n_pos += 1
        else:
            n_neg += 1
        if all(eval_atom(a, row["features"]) for a in atoms):
            if is_pos:
                tp += 1
            else:
                fp += 1

    support = tp + fp
    precision = tp / support if support > 0 else 0.0
    laplace = (tp + 1.0) / (support + 2.0)
    w_lcb = wilson_lower_bound(tp, support, z=z_wilson)
    recall = tp / max(1, n_pos)
    fpr = fp / max(1, n_neg)

    # Regularized objective: balances high precision (heavily penalizing FP),
    # positive coverage (avoiding 1-sample memorization), and rule parsimony.
    if tp == 0:
        obj = -1.0
    else:
        penalized_prec = (tp + 0.5) / (tp + fp_penalty * fp + 1.5)
        coverage_factor = math.sqrt((tp + 0.5) / (n_pos + 0.5))
        obj = penalized_prec * (0.65 + 0.35 * coverage_factor) * (0.5 + 0.5 * w_lcb)
        obj -= complexity_penalty * max(0, len(atoms) - 1)

    return RuleMetrics(
        tp=tp,
        fp=fp,
        n_pos=n_pos,
        n_neg=n_neg,
        precision=precision,
        laplace_precision=laplace,
        wilson_lcb=w_lcb,
        recall=recall,
        fpr=fpr,
        support=support,
        objective=obj,
    )


def _atom_matches_value(val: float, op: str, thr: float) -> bool:
    if op == ">":
        return val > thr
    if op == ">=":
        return val >= thr
    if op == "<":
        return val < thr
    if op == "<=":
        return val <= thr
    return False


def calibrate_rule_thresholds(
    atoms: Sequence[Atom],
    rule_label: str,
    rows: Sequence[dict[str, Any]],
    fp_penalty: float = 2.0,
    complexity_penalty: float = 0.015,
    max_ce: int | None = 0,
    n_passes: int = 2,
    anchor_row: dict[str, Any] | None = None,
) -> list[Atom]:
    """Coordinate max-margin threshold calibration over numeric inequality atoms.

    Preserves the LLM-chosen symbolic expressions and inequality directions while
    replacing brittle sample-hugging thresholds with max-margin midpoints that
    maximize regularized support-bank reliability.
    """
    cur_atoms = list(atoms)
    if not cur_atoms or not rows:
        return cur_atoms

    n_pos_total = sum(1 for r in rows if r["label"] == rule_label)

    # Warm-start overly strict raw LLM numeric thresholds when initial conjunction
    # matches zero positive flows, preventing coordinate-descent dead-zones.
    init_m = score_rule(cur_atoms, rule_label, rows, fp_penalty=fp_penalty, complexity_penalty=complexity_penalty)
    if init_m.tp == 0 and len(cur_atoms) > 1:
        pos_rows = [r for r in rows if r["label"] == rule_label]
        for idx, atom in enumerate(cur_atoms):
            if not atom.is_numeric or atom.rhs_kind != "literal" or atom.op not in (">", ">=", "<", "<="):
                continue
            pvals = [eval_expr(atom.lhs_expr, r["features"]) for r in pos_rows]
            pvals = sorted(float(v) for v in pvals if v is not None)
            if not pvals:
                continue
            if atom.op in (">", ">="):
                warm_thr = pvals[max(0, int(0.1 * (len(pvals) - 1)))] - 1e-6
            else:
                warm_thr = pvals[min(len(pvals) - 1, int(0.9 * (len(pvals) - 1)))] + 1e-6
            cur_atoms[idx] = Atom(
                lhs_expr=atom.lhs_expr,
                op=atom.op,
                rhs_kind="literal",
                rhs_value=warm_thr,
                is_numeric=True,
            )

    for _ in range(n_passes):
        changed = False
        for idx, atom in enumerate(cur_atoms):
            if not atom.is_numeric or atom.rhs_kind != "literal" or atom.op not in (">", ">=", "<", "<="):
                continue

            other_atoms = [a for j, a in enumerate(cur_atoms) if j != idx]
            # Filter rows that satisfy all OTHER atoms
            active_vals: list[tuple[float, bool]] = []
            for r in rows:
                if all(eval_atom(oa, r["features"]) for oa in other_atoms):
                    v = eval_expr(atom.lhs_expr, r["features"])
                    if v is not None:
                        active_vals.append((float(v), r["label"] == rule_label))

            if len(active_vals) < 2:
                continue

            anchor_val = None
            if anchor_row is not None:
                av = eval_expr(atom.lhs_expr, anchor_row["features"])
                if av is not None:
                    anchor_val = float(av)

            import bisect

            active_vals.sort(key=lambda x: x[0])
            sorted_vs = [v for v, _ in active_vals]
            pref_pos = [0]
            pref_neg = [0]
            for _, is_p in active_vals:
                pref_pos.append(pref_pos[-1] + (1 if is_p else 0))
                pref_neg.append(pref_neg[-1] + (0 if is_p else 1))
            tot_p = pref_pos[-1]
            tot_n = pref_neg[-1]

            uniq_vals = sorted(set(sorted_vs))
            if len(uniq_vals) < 2:
                continue

            # Candidate thresholds: max-margin midpoints between adjacent unique values
            # plus keeping the current threshold as a candidate.
            candidates: list[tuple[float, float]] = []  # (threshold, normalized_margin)
            val_span = max(uniq_vals[-1] - uniq_vals[0], 1e-9)
            candidates.append((float(atom.rhs_value), 0.0))
            for u_lo, u_hi in zip(uniq_vals[:-1], uniq_vals[1:]):
                mid = _clean_nice_threshold(u_lo, u_hi)
                margin = (u_hi - u_lo) / val_span
                candidates.append((mid, margin))

            best_thr = float(atom.rhs_value)
            best_key = (-1e9, -1e9, -1e9)
            op = atom.op

            for thr, margin in candidates:
                if anchor_val is not None and not _atom_matches_value(anchor_val, op, thr):
                    continue
                if op == ">":
                    pos_idx = bisect.bisect_right(sorted_vs, thr)
                    tp = tot_p - pref_pos[pos_idx]
                    fp = tot_n - pref_neg[pos_idx]
                elif op == ">=":
                    pos_idx = bisect.bisect_left(sorted_vs, thr)
                    tp = tot_p - pref_pos[pos_idx]
                    fp = tot_n - pref_neg[pos_idx]
                elif op == "<":
                    pos_idx = bisect.bisect_left(sorted_vs, thr)
                    tp = pref_pos[pos_idx]
                    fp = pref_neg[pos_idx]
                else:  # <=
                    pos_idx = bisect.bisect_right(sorted_vs, thr)
                    tp = pref_pos[pos_idx]
                    fp = pref_neg[pos_idx]
                if max_ce is not None and fp > max_ce:
                    continue
                if tp == 0:
                    continue
                w_lcb = wilson_lower_bound(tp, tp + fp)
                penalized_prec = (tp + 0.5) / (tp + fp_penalty * fp + 1.5)
                coverage_factor = math.sqrt((tp + 0.5) / (n_pos_total + 0.5))
                obj = (
                    penalized_prec * (0.65 + 0.35 * coverage_factor) * (0.5 + 0.5 * w_lcb)
                    - complexity_penalty * max(0, len(cur_atoms) - 1)
                )
                key = (round(obj, 6), tp, margin)
                if key > best_key:
                    best_key = key
                    best_thr = thr

            if abs(best_thr - float(atom.rhs_value)) > 1e-12:
                cur_atoms[idx] = Atom(
                    lhs_expr=atom.lhs_expr,
                    op=atom.op,
                    rhs_kind="literal",
                    rhs_value=best_thr,
                    is_numeric=True,
                )
                changed = True
        if not changed:
            break

    return cur_atoms


def prune_rule(
    atoms: Sequence[Atom],
    rule_label: str,
    rows: Sequence[dict[str, Any]],
    fp_penalty: float = 2.0,
    complexity_penalty: float = 0.015,
    max_ce: int | None = 0,
    recalibrate: bool = True,
    anchor_row: dict[str, Any] | None = None,
) -> tuple[list[Atom], RuleMetrics]:
    """IREP-style greedy clause pruning: drop redundant atoms that hurt generalization."""
    cur_atoms = list(atoms)
    cur_metrics = score_rule(cur_atoms, rule_label, rows, fp_penalty=fp_penalty, complexity_penalty=complexity_penalty)

    while len(cur_atoms) > 1:
        best_cand: list[Atom] | None = None
        best_metrics: RuleMetrics | None = None

        for drop_idx in range(len(cur_atoms)):
            reduced = [a for i, a in enumerate(cur_atoms) if i != drop_idx]
            if recalibrate:
                reduced = calibrate_rule_thresholds(
                    reduced,
                    rule_label,
                    rows,
                    fp_penalty=fp_penalty,
                    complexity_penalty=complexity_penalty,
                    max_ce=max_ce,
                    n_passes=1,
                    anchor_row=anchor_row,
                )
            m = score_rule(reduced, rule_label, rows, fp_penalty=fp_penalty, complexity_penalty=complexity_penalty)
            if max_ce is not None and m.fp > max_ce:
                continue
            if m.tp == 0:
                continue
            # Accept drop if objective does not drop (or improves) and FP does not exceed budget
            if m.objective >= cur_metrics.objective - 1e-9:
                if best_metrics is None or (m.objective, m.tp, -m.fp) > (
                    best_metrics.objective,
                    best_metrics.tp,
                    -best_metrics.fp,
                ):
                    best_cand = reduced
                    best_metrics = m

        if best_cand is not None and best_metrics is not None:
            cur_atoms = best_cand
            cur_metrics = best_metrics
        else:
            break

    return cur_atoms, cur_metrics


def calibrate_and_prune_rule(
    atoms: Sequence[Atom],
    rule_label: str,
    rows: Sequence[dict[str, Any]],
    fp_penalty: float = 2.0,
    complexity_penalty: float = 0.015,
    max_ce: int | None = 0,
    anchor_row: dict[str, Any] | None = None,
) -> tuple[list[Atom], RuleMetrics]:
    """Full deterministic compiler optimization: calibrate thresholds -> prune -> finalize."""
    cal = calibrate_rule_thresholds(
        atoms,
        rule_label,
        rows,
        fp_penalty=fp_penalty,
        complexity_penalty=complexity_penalty,
        max_ce=max_ce,
        n_passes=2,
        anchor_row=anchor_row,
    )
    pruned, metrics = prune_rule(
        cal,
        rule_label,
        rows,
        fp_penalty=fp_penalty,
        complexity_penalty=complexity_penalty,
        max_ce=max_ce,
        recalibrate=True,
        anchor_row=anchor_row,
    )
    return pruned, metrics


def compile_rule(
    text: str,
    sample_features: dict[str, Any],
    rows: Sequence[dict[str, Any]] | None = None,
    valid_labels: Sequence[str] | None = None,
    expected_label: str | None = None,
    calibrate: bool = False,
    prune: bool = False,
    max_ce: int | None = 0,
    fp_penalty: float = 2.0,
    anchor_row: dict[str, Any] | None = None,
) -> tuple[CompiledRule | None, str]:
    """Parse, validate, and optionally calibrate & prune a textual rule."""
    atoms, pred_lbl, err = parse_relational_rule(text, sample_features, valid_labels=valid_labels)
    if atoms is None or pred_lbl is None:
        return None, err
    if expected_label is not None and pred_lbl != expected_label:
        return None, f"consequent label {pred_lbl} contradicts expected {expected_label}"
    mem_err = check_memorization(atoms)
    if mem_err:
        return None, mem_err

    # Extract optional rationale
    rat = ""
    rat_m = re.search(r"Rationale\s*:\s*(.+)$", text, flags=re.IGNORECASE | re.DOTALL)
    if rat_m:
        rat = rat_m.group(1).strip()

    metrics = None
    if rows is not None:
        if calibrate and prune:
            atoms, metrics = calibrate_and_prune_rule(
                atoms, pred_lbl, rows, fp_penalty=fp_penalty, max_ce=max_ce, anchor_row=anchor_row
            )
        elif calibrate:
            atoms = calibrate_rule_thresholds(
                atoms, pred_lbl, rows, fp_penalty=fp_penalty, max_ce=max_ce, anchor_row=anchor_row
            )
            metrics = score_rule(atoms, pred_lbl, rows, fp_penalty=fp_penalty)
        elif prune:
            atoms, metrics = prune_rule(
                atoms, pred_lbl, rows, fp_penalty=fp_penalty, max_ce=max_ce, recalibrate=False, anchor_row=anchor_row
            )
        else:
            metrics = score_rule(atoms, pred_lbl, rows, fp_penalty=fp_penalty)

    rule = CompiledRule(
        atoms=tuple(atoms),
        label=pred_lbl,
        raw_text=text,
        rationale=rat,
        metrics=metrics,
    )
    return rule, ""
