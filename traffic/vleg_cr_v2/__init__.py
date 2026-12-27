"""VLEG-CR v2: Relational Counterexample-Refined Neuro-Symbolic Traffic Analysis.

Key algorithmic upgrades over VLEG-CR v1:
1. Safe AST-based relational expression compiler supporting cross-feature ratios,
   differences, and protocol-state predicates beyond axis-aligned CART splits.
2. Deterministic max-margin threshold calibration and IREP-style greedy clause
   pruning decoupled from LLM structure generation.
3. Sequential-covering / prototype-clustered O(M) rule induction (scalable in N).
4. Relational-predicate-augmented shallow trees (VLEG-CR-Tree) and asymmetric
   prior-calibrated precision gating for low-FPR SOC triage.
5. Standardized numeric & Gower mixed-type retrieval and classical symbolic
   baselines (RIPPER, Trustee, RuleFit, CART, RF, GBDT).
"""

from traffic.vleg_cr_v2.compiler import (
    Atom,
    CompiledRule,
    RuleMetrics,
    calibrate_and_prune_rule,
    calibrate_rule_thresholds,
    check_memorization,
    compile_rule,
    eval_expr,
    format_rule,
    parse_relational_rule,
    prune_rule,
    score_rule,
    wilson_lower_bound,
)

from traffic.vleg_cr_v2.models import (
    FlowEncoder,
    NumericKNNClassifier,
    NumericRetriever,
    RelationalGowerClassifier,
    VLEGCRNeuroSymbolicV2,
    VLEGCRPrecisionGatedHybrid,
    VLEGCRRelationalTree,
    VLEGCRSparseRuleScorer,
)

__all__ = [
    "Atom",
    "CompiledRule",
    "FlowEncoder",
    "NumericKNNClassifier",
    "NumericRetriever",
    "RelationalGowerClassifier",
    "RuleMetrics",
    "VLEGCRNeuroSymbolicV2",
    "VLEGCRPrecisionGatedHybrid",
    "VLEGCRRelationalTree",
    "VLEGCRSparseRuleScorer",
    "calibrate_and_prune_rule",
    "calibrate_rule_thresholds",
    "check_memorization",
    "compile_rule",
    "eval_expr",
    "format_rule",
    "parse_relational_rule",
    "prune_rule",
    "score_rule",
    "wilson_lower_bound",
]
