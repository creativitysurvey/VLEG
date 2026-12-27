"""Sequential-covering relational rule induction and V1 checkpoint calibration.

Replaces V1's O(N) per-episode refinement with O(M) sequential covering over
uncovered prototypes, decoupling LLM symbolic structure proposal from
deterministic max-margin threshold calibration and IREP clause pruning.
Supports both:
- `ollama` backend (for dual-A800 multi-model runs with optional cross-family verifier)
- `relational_covering` deterministic PoC backend (CPU validation over the exact
  same relational grammar and compiler pipeline)
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from typing import Any, Callable, Sequence

from traffic.vleg_cr_v2.compiler import (
    Atom,
    CompiledRule,
    calibrate_and_prune_rule,
    compile_rule,
    eval_atom,
    eval_expr,
    format_rule,
    score_rule,
)
from traffic.vleg_cr_v2.relational_features import (
    CATEGORICAL_COLS,
    RelationalExprSpec,
    available_relational_specs,
)

# Prompts for live Ollama relational covering induction (Phase 1 v2)
RELATIONAL_GENERATOR_PROMPT = (
    "You are a network security analyst inducing concise, auditable flow triage rules.\n"
    "Given a cluster of historical flows sharing the target class and a set of contrary-label "
    "counterexamples, write ONE generalizable conjunctive rule of the exact form:\n"
    "  if <cond_1> and <cond_2> ... then label = <CLASS>. Rationale: <short protocol explanation>\n"
    "Allowed syntax:\n"
    "- 1 to 3 concise clauses joined by `and` (avoid overfitting with >3 clauses).\n"
    "- Categorical equality/inequality using double quotes, e.g. proto == \"tcp\", state != \"INT\".\n"
    "- Numeric inequality thresholds (`>`, `>=`, `<`, `<=`) on raw features OR cross-feature "
    "relational expressions using +, -, *, /, abs(), e.g.:\n"
    "  `(sbytes + 1) / (dbytes + 1) > 4.0`, `(spkts + 1) / (dpkts + 1) >= 2`, `abs(sttl - dttl) > 50`, "
    "`(sload + 1) / (dload + 1) > 5`, `(smean + 1) / (dmean + 1) > 2`, `sbytes > dbytes`.\n"
    "- NEVER use exact `==` on continuous float/byte/rate fields.\n"
    "- Prefer cross-feature relational expressions and protocol semantics that generalize across "
    "the cluster rather than memorizing one flow's exact numbers. Keep total length < 550 chars."
)

PROTOCOL_VERIFIER_PROMPT = (
    "Audit a candidate network-flow triage rule that has ALREADY passed deterministic compiler "
    "syntax and support-bank counterexample checks. Note that the deterministic compiler may "
    "re-calibrate numeric thresholds or prune redundant clauses from the original LLM proposal. "
    "Verify ONLY whether:\n"
    "1. Its stated label matches the target class.\n"
    "2. Its rationale gives a plausible protocol/traffic interpretation using real telemetry "
    "concepts from the supplied feature schema (do NOT reject solely because the original "
    "rationale mentions a feature from a compiler-pruned clause; DO reject if it hallucinates "
    "raw packet payloads, IP addresses, or contradicts the target class).\n"
    'Reply with ONLY valid JSON: {"valid": true or false, "critique": "brief reason"}.'
)


def _rule_signature(rule: CompiledRule) -> tuple[str, tuple[str, ...]]:
    return (rule.label, tuple(sorted(a.format() for a in rule.atoms)))


def upgrade_v1_checkpoint_rules(
    v1_checkpoint: dict[str, Any],
    mem_rows: Sequence[dict[str, Any]],
    max_ce: int | None = 0,
    fp_penalty: float = 2.0,
    deduplicate: bool = True,
) -> tuple[list[CompiledRule], list[CompiledRule]]:
    """Retroactively parse, calibrate, and prune saved V1 Llama-3.3-70B rules.

    Returns `(raw_v1_rules, calibrated_v2_rules)` so before/after clause count,
    support, and cross-seed counterexample rates can be compared directly.
    """
    mem_by_id = {r["id"]: r for r in mem_rows}
    raw_rules: list[CompiledRule] = []
    upgraded_rules: list[CompiledRule] = []
    seen_sigs: set[tuple[str, tuple[str, ...]]] = set()

    for mid, entry in v1_checkpoint.get("memory", {}).items():
        txt = entry.get("vleg_cr")
        if not txt or mid not in mem_by_id:
            continue
        src_row = mem_by_id[mid]
        r_raw, err = compile_rule(
            txt,
            src_row["features"],
            rows=mem_rows,
            expected_label=src_row["label"],
            calibrate=False,
            prune=False,
            fp_penalty=fp_penalty,
        )
        if r_raw is None:
            continue
        r_raw.source_ids = (mid,)
        raw_rules.append(r_raw)

        # Calibrate max-margin thresholds and IREP-prune redundant clauses
        cal_atoms, cal_metrics = calibrate_and_prune_rule(
            r_raw.atoms,
            r_raw.label,
            mem_rows,
            fp_penalty=fp_penalty,
            max_ce=max_ce,
            anchor_row=None,  # Allow generalization across cluster, not pinned to single outlier
        )
        r_up = CompiledRule(
            atoms=tuple(cal_atoms),
            label=r_raw.label,
            raw_text=format_rule(cal_atoms, r_raw.label, r_raw.rationale),
            rationale=r_raw.rationale,
            source_ids=(mid,),
            metrics=cal_metrics,
            metadata={"orig_atoms": len(r_raw.atoms), "pruned_atoms": len(cal_atoms)},
        )
        sig = _rule_signature(r_up)
        if deduplicate and sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        upgraded_rules.append(r_up)

    # Sort upgraded rules by regularized objective (best first)
    upgraded_rules.sort(
        key=lambda r: (r.metrics.objective if r.metrics else -1.0, r.metrics.wilson_lcb if r.metrics else 0.0),
        reverse=True,
    )
    return raw_rules, upgraded_rules


def _candidate_single_atoms(
    rows: Sequence[dict[str, Any]],
    target_label: str,
    rel_specs: Sequence[RelationalExprSpec],
    include_raw: bool = True,
    max_thresholds_per_expr: int = 8,
) -> list[tuple[Atom, str]]:
    """Generate max-margin candidate single atoms over relational + raw expressions."""
    if not rows:
        return []
    sample_feats = rows[0]["features"]
    exprs: list[tuple[str, bool, str]] = []  # (expr_str, is_cat, rationale)

    for spec in rel_specs:
        exprs.append((spec.expr, False, spec.rationale))

    if include_raw:
        for k in sorted(sample_feats.keys()):
            is_cat = k in CATEGORICAL_COLS or isinstance(sample_feats[k], str)
            expr_k = k if k.isidentifier() else f"`{k}`"
            exprs.append((expr_k, is_cat, f"intrinsic flow attribute {k}"))

    atoms_out: list[tuple[Atom, str]] = []
    pos_rows = [r for r in rows if r["label"] == target_label]
    neg_rows = [r for r in rows if r["label"] != target_label]
    if not pos_rows or not neg_rows:
        return []

    for expr_str, is_cat, rationale in exprs:
        if is_cat:
            pos_vals = Counter(str(r["features"][expr_str]) for r in pos_rows)
            neg_vals = Counter(str(r["features"][expr_str]) for r in neg_rows)
            for val, cnt in pos_vals.most_common(4):
                atoms_out.append((Atom(expr_str, "==", "literal", val, is_numeric=False), rationale))
            for val, cnt in neg_vals.most_common(3):
                if pos_vals.get(val, 0) < len(pos_rows):
                    atoms_out.append((Atom(expr_str, "!=", "literal", val, is_numeric=False), rationale))
        else:
            vals_labels: list[tuple[float, bool]] = []
            for r in rows:
                v = eval_expr(expr_str, r["features"])
                if v is not None:
                    vals_labels.append((float(v), r["label"] == target_label))
            if len(vals_labels) < 2:
                continue
            vals_labels.sort(key=lambda x: x[0])
            # Identify boundary midpoints where class label flips
            mids: list[tuple[float, float]] = []
            uniq = sorted({v for v, _ in vals_labels})
            if len(uniq) < 2:
                continue
            # Subsample midpoints if there are many unique values (for large N scalability)
            if len(uniq) > max_thresholds_per_expr + 2:
                # Focus on quantile boundaries + class-transition boundaries
                pos_only = sorted(v for v, is_p in vals_labels if is_p)
                neg_only = sorted(v for v, is_p in vals_labels if not is_p)
                cand_cuts = set()
                for arr in (pos_only, neg_only, uniq):
                    for q in (0.15, 0.3, 0.5, 0.7, 0.85):
                        idx = min(len(arr) - 1, max(0, int(q * (len(arr) - 1))))
                        cand_cuts.add(arr[idx])
                # Also add exact transitions
                for (v1, l1), (v2, l2) in zip(vals_labels[:-1], vals_labels[1:]):
                    if l1 != l2 and v2 > v1:
                        cand_cuts.add(0.5 * (v1 + v2))
                sorted_cuts = sorted(cand_cuts)
                if len(sorted_cuts) > max_thresholds_per_expr * 2:
                    step = max(1, len(sorted_cuts) // (max_thresholds_per_expr * 2))
                    sorted_cuts = sorted_cuts[::step]
                cut_vals = sorted_cuts
            else:
                cut_vals = [0.5 * (a + b) for a, b in zip(uniq[:-1], uniq[1:])]

            # Keep top discriminative cuts by single-atom precision*sqrt(recall)
            scored_cuts: list[tuple[float, Atom]] = []
            n_pos = len(pos_rows)
            for thr in cut_vals:
                for op in (">", "<="):
                    tp = 0
                    fp = 0
                    for v, is_p in vals_labels:
                        hit = (v > thr) if op == ">" else (v <= thr)
                        if hit:
                            if is_p:
                                tp += 1
                            else:
                                fp += 1
                    if tp == 0:
                        continue
                    sc = ((tp + 0.5) / (tp + 2.0 * fp + 1.5)) * math.sqrt(tp / n_pos)
                    scored_cuts.append((sc, Atom(expr_str, op, "literal", float(thr), is_numeric=True)))
            scored_cuts.sort(key=lambda x: x[0], reverse=True)
            for _, atom in scored_cuts[:4]:
                atoms_out.append((atom, rationale))

    return atoms_out


def _induce_one_deterministic_rule(
    uncovered_pos: Sequence[dict[str, Any]],
    all_rows: Sequence[dict[str, Any]],
    target_label: str,
    rel_specs: Sequence[RelationalExprSpec],
    max_clauses: int = 3,
    beam_width: int = 6,
    max_ce: int | None = 0,
    fp_penalty: float = 2.0,
    relational_bonus: float = 0.02,
) -> CompiledRule | None:
    """Beam-search one high-margin relational conjunctive rule covering `uncovered_pos`."""
    neg_rows = [r for r in all_rows if r["label"] != target_label]
    # Focus scoring on uncovered positives + ALL negatives (FOIL/RIPPER covering)
    working_rows = list(uncovered_pos) + neg_rows
    cands = _candidate_single_atoms(working_rows, target_label, rel_specs, include_raw=True)
    if not cands:
        return None

    # Pre-score single atoms
    rationale_by_expr = {a.lhs_expr: rat for a, rat in cands}

    def eval_cand(atom_list: list[Atom]) -> tuple[float, int, int]:
        m = score_rule(atom_list, target_label, working_rows, fp_penalty=fp_penalty)
        rel_b = relational_bonus if any(a.is_relational() for a in atom_list) else 0.0
        return (m.objective + rel_b, m.tp, -m.fp)

    beam: list[tuple[tuple[float, int, int], list[Atom]]] = []
    for atom, _ in cands:
        key = eval_cand([atom])
        if key[1] > 0:
            beam.append((key, [atom]))
    beam.sort(key=lambda x: x[0], reverse=True)
    beam = beam[:beam_width]

    best_overall: tuple[tuple[float, int, int], list[Atom]] | None = None
    for key, alist in beam:
        m_all = score_rule(alist, target_label, all_rows, fp_penalty=fp_penalty)
        if max_ce is None or m_all.fp <= max_ce:
            if best_overall is None or key > best_overall[0]:
                best_overall = (key, alist)

    # Expand conjunctions up to max_clauses
    top_atoms = [a for _, a in [(eval_cand([a]), a) for a, _ in cands]]
    # Limit expansion pool to top 24 single atoms for speed
    top_atom_pool = [alist[0] for _, alist in sorted(
        [(eval_cand([a]), [a]) for a, _ in cands], key=lambda x: x[0], reverse=True
    )[:24]]

    for depth in range(2, max_clauses + 1):
        next_beam: list[tuple[tuple[float, int, int], list[Atom]]] = []
        seen_expr_sets: set[tuple[str, ...]] = set()
        for _, cur_atoms in beam:
            cur_exprs = {a.lhs_expr for a in cur_atoms}
            # Early stop expanding already-pure high-coverage rules
            cur_m = score_rule(cur_atoms, target_label, working_rows, fp_penalty=fp_penalty)
            if cur_m.fp == 0 and cur_m.tp >= max(2, len(uncovered_pos) // 2):
                continue
            for new_atom in top_atom_pool:
                if new_atom.lhs_expr in cur_exprs:
                    continue
                combo = cur_atoms + [new_atom]
                sig = tuple(sorted(a.format() for a in combo))
                if sig in seen_expr_sets:
                    continue
                seen_expr_sets.add(sig)
                key = eval_cand(combo)
                if key[1] == 0:
                    continue
                next_beam.append((key, combo))
                m_all = score_rule(combo, target_label, all_rows, fp_penalty=fp_penalty)
                if max_ce is None or m_all.fp <= max_ce:
                    if best_overall is None or key > best_overall[0]:
                        best_overall = (key, combo)
        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:beam_width]

    if best_overall is None:
        # Relax slightly if strict max_ce=0 found no multi-sample rule
        if beam:
            best_overall = beam[0]
        else:
            return None

    # Final deterministic max-margin calibration and IREP clause pruning on full support bank
    cal_atoms, cal_metrics = calibrate_and_prune_rule(
        best_overall[1],
        target_label,
        all_rows,
        fp_penalty=fp_penalty,
        max_ce=max_ce,
    )
    if cal_metrics.tp == 0:
        return None
    if max_ce is not None and cal_metrics.fp > max_ce:
        return None

    rats = []
    for a in cal_atoms:
        r_txt = rationale_by_expr.get(a.lhs_expr)
        if r_txt and r_txt not in rats:
            rats.append(r_txt)
    rationale = "; ".join(rats[:2])
    covered_ids = tuple(
        r["id"] for r in all_rows if r["label"] == target_label and all(eval_atom(a, r["features"]) for a in cal_atoms)
    )
    return CompiledRule(
        atoms=tuple(cal_atoms),
        label=target_label,
        raw_text=format_rule(cal_atoms, target_label, rationale),
        rationale=rationale,
        source_ids=covered_ids,
        metrics=cal_metrics,
        metadata={"proposer": "relational_covering"},
    )


def _summarize_cluster_for_llm(
    cluster_rows: Sequence[dict[str, Any]],
    ce_rows: Sequence[dict[str, Any]],
    rel_specs: Sequence[RelationalExprSpec],
    target_label: str,
) -> str:
    """Build compact, counterexample-contrasting prompt input for Ollama covering proposer."""
    lines = [f"Target class to cover: {target_label} ({len(cluster_rows)} uncovered flows in cluster)."]
    lines.append("Representative target flows:")
    for i, r in enumerate(cluster_rows[:3], 1):
        lines.append(f"  [T{i}] {json.dumps(r['features'], sort_keys=True)}")
    if rel_specs:
        lines.append("Available relational expressions (strongly encouraged when discriminative):")
        rel_hints = []
        for spec in rel_specs[:8]:
            t_vals = [eval_expr(spec.expr, r["features"]) for r in cluster_rows]
            t_vals = [float(v) for v in t_vals if v is not None]
            c_vals = [eval_expr(spec.expr, r["features"]) for r in ce_rows]
            c_vals = [float(v) for v in c_vals if v is not None]
            if t_vals and c_vals:
                t_med = sorted(t_vals)[len(t_vals) // 2]
                c_med = sorted(c_vals)[len(c_vals) // 2]
                rel_hints.append(f"  - `{spec.expr}` (target median={t_med:.3g}, contrary median={c_med:.3g})")
        lines.extend(rel_hints[:6])
    if ce_rows:
        lines.append(f"Contrary-label counterexamples to EXCLUDE ({len(ce_rows)} shown):")
        for i, r in enumerate(ce_rows[:3], 1):
            lines.append(f"  [CE{i}, label={r['label']}] {json.dumps(r['features'], sort_keys=True)}")
    lines.append(
        f"IMPORTANT: Induce a rule that covers the TARGET class `{target_label}` (NOT the counterexamples). "
        f"Your output MUST end with: `then label = {target_label}. Rationale: <short protocol explanation>`"
    )
    return "\n".join(lines)


def induce_covering_rules(
    mem_rows: Sequence[dict[str, Any]],
    dataset: str = "unsw",
    proposer: str = "relational_covering",
    max_rules_per_class: int = 6,
    max_clauses: int = 3,
    max_ce: int | None = 0,
    fp_penalty: float = 2.0,
    K_cr: int = 3,
    llm_call: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
    verifier_call: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
    min_uncovered_stop: int = 1,
) -> tuple[list[CompiledRule], dict[str, Any]]:
    """Induce a compact O(M) sequential-covering rule bank over `mem_rows`.

    Works identically for binary (`BENIGN`/`MALICIOUS`) and multi-class datasets.
    When `proposer="ollama"`, invokes `llm_call(system_prompt, user_prompt)` at most
    `max_rules_per_class * n_classes * K_cr` times — independent of support bank size N!
    """
    t0 = time.perf_counter()
    if not mem_rows:
        return [], {"seconds": 0.0, "rules": 0, "llm_calls": 0}

    feature_names = list(mem_rows[0]["features"].keys())
    rel_specs = available_relational_specs(feature_names, dataset=dataset)
    labels = sorted({r["label"] for r in mem_rows})
    induced: list[CompiledRule] = []
    seen_sigs: set[tuple[str, tuple[str, ...]]] = set()

    audit_stats: dict[str, Any] = {
        "proposer": proposer,
        "n_support": len(mem_rows),
        "classes": labels,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "verifier_checked": 0,
        "verifier_accepted": 0,
        "verifier_rejected": 0,
        "compiler_rejected": 0,
        "attempt_logs": [],
        "seconds": 0.0,
    }

    for target_label in labels:
        uncovered = [r for r in mem_rows if r["label"] == target_label]
        neg_all = [r for r in mem_rows if r["label"] != target_label]

        for round_idx in range(max_rules_per_class):
            if len(uncovered) < min_uncovered_stop:
                break

            rule: CompiledRule | None = None
            if proposer == "relational_covering":
                rule = _induce_one_deterministic_rule(
                    uncovered_pos=uncovered,
                    all_rows=mem_rows,
                    target_label=target_label,
                    rel_specs=rel_specs,
                    max_clauses=max_clauses,
                    max_ce=max_ce,
                    fp_penalty=fp_penalty,
                )
            elif proposer == "ollama":
                if llm_call is None:
                    raise ValueError("llm_call must be provided when proposer='ollama'")
                from core.verification_response import parse_verification_response

                ce_sample = neg_all[:3]
                prev_cand = ""
                critique = ""
                for attempt in range(K_cr):
                    user_prompt = _summarize_cluster_for_llm(uncovered, ce_sample, rel_specs, target_label)
                    if prev_cand:
                        user_prompt += f"\n\nPrevious candidate: {prev_cand}\nCompiler/Verifier feedback: {critique}"
                    cand_txt, cost = llm_call(RELATIONAL_GENERATOR_PROMPT, user_prompt)
                    audit_stats["llm_calls"] += cost.get("calls", 1)
                    audit_stats["prompt_tokens"] += cost.get("prompt_tokens", 0)
                    audit_stats["completion_tokens"] += cost.get("completion_tokens", 0)

                    # Deterministic compiler parse + max-margin calibration + IREP pruning
                    cand_rule, err = compile_rule(
                        cand_txt,
                        uncovered[0]["features"],
                        rows=mem_rows,
                        valid_labels=labels,
                        expected_label=target_label,
                        calibrate=True,
                        prune=True,
                        max_ce=max_ce,
                        fp_penalty=fp_penalty,
                    )
                    if cand_rule is None:
                        audit_stats["compiler_rejected"] += 1
                        audit_stats["attempt_logs"].append({
                            "class": target_label, "round": round_idx, "attempt": attempt,
                            "compiler_ok": False, "compiler_error": err, "verifier_ok": None,
                        })
                        prev_cand = cand_txt
                        critique = f"Syntax/compiler error: {err}. Please output valid conjunctive IF ... THEN label = {target_label}."
                        continue

                    m = cand_rule.metrics
                    # Check if rule actually covers at least 1 uncovered target flow and satisfies max_ce
                    newly_cov = [r for r in uncovered if cand_rule.applies(r["features"])]
                    bad_ce = [r for r in neg_all if cand_rule.applies(r["features"])]
                    if not newly_cov or (max_ce is not None and len(bad_ce) > max_ce):
                        audit_stats["compiler_rejected"] += 1
                        audit_stats["attempt_logs"].append({
                            "class": target_label, "round": round_idx, "attempt": attempt,
                            "compiler_ok": False, "compiler_error": f"newly_cov={len(newly_cov)}, bad_ce={len(bad_ce)}",
                            "verifier_ok": None,
                        })
                        prev_cand = cand_rule.to_text()
                        if bad_ce:
                            ce_sample = bad_ce[:3]
                            critique = (
                                f"Rule falsely matched {len(bad_ce)} contrary-label flow(s) even after threshold calibration. "
                                f"Add a discriminating relational or protocol clause to exclude them while covering target flows."
                            )
                        else:
                            critique = "Rule matched 0 uncovered target flows. Broaden conditions using relational bounds."
                        continue

                    # Optional independent / cross-family LLM protocol plausibility audit
                    if verifier_call is not None:
                        v_user = (
                            f"Target class: {target_label}\n"
                            f"Compiler support metrics: TP={m.tp}/{m.n_pos}, FP={m.fp}/{m.n_neg}, WilsonLCB={m.wilson_lcb:.2f}\n"
                            f"Original LLM proposal: {cand_txt.strip()}\n"
                            f"Compiled (calibrated & pruned) rule: {cand_rule.to_text()}"
                        )
                        v_reply, v_cost = verifier_call(PROTOCOL_VERIFIER_PROMPT, v_user)
                        audit_stats["llm_calls"] += v_cost.get("calls", 1)
                        audit_stats["prompt_tokens"] += v_cost.get("prompt_tokens", 0)
                        audit_stats["completion_tokens"] += v_cost.get("completion_tokens", 0)
                        audit_stats["verifier_checked"] += 1
                        verdict = parse_verification_response(v_reply)
                        audit_stats["attempt_logs"].append({
                            "class": target_label, "round": round_idx, "attempt": attempt,
                            "compiler_ok": True, "tp": m.tp, "fp": m.fp,
                            "verifier_ok": verdict["valid"], "verifier_critique": verdict["critique"][:200],
                        })
                        if not verdict["valid"]:
                            audit_stats["verifier_rejected"] += 1
                            prev_cand = cand_rule.to_text()
                            critique = f"Protocol verifier rejected rationale: {verdict['critique']}"
                            continue
                        audit_stats["verifier_accepted"] += 1
                    else:
                        audit_stats["attempt_logs"].append({
                            "class": target_label, "round": round_idx, "attempt": attempt,
                            "compiler_ok": True, "tp": m.tp, "fp": m.fp, "verifier_ok": None,
                        })

                    cand_rule.source_ids = tuple(r["id"] for r in newly_cov)
                    cand_rule.metadata = {
                        "proposer": "ollama",
                        "round": round_idx,
                        "attempts": attempt + 1,
                    }
                    rule = cand_rule
                    break
            else:
                raise ValueError(f"Unknown proposer: {proposer}")

            if rule is None:
                break

            newly_covered_ids = {r["id"] for r in uncovered if rule.applies(r["features"])}
            if not newly_covered_ids:
                break

            sig = _rule_signature(rule)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                induced.append(rule)

            # Remove newly covered positives for next sequential-covering round
            uncovered = [r for r in uncovered if r["id"] not in newly_covered_ids]

    induced.sort(
        key=lambda r: (r.metrics.objective if r.metrics else -1.0, r.metrics.wilson_lcb if r.metrics else 0.0),
        reverse=True,
    )
    audit_stats["seconds"] = time.perf_counter() - t0
    audit_stats["rules"] = len(induced)
    audit_stats["relational_rules"] = sum(1 for r in induced if r.is_relational())
    audit_stats["mean_clauses"] = (
        sum(len(r.atoms) for r in induced) / len(induced) if induced else 0.0
    )
    return induced, audit_stats
