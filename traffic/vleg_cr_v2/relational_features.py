"""Domain-grounded relational traffic predicates and feature sets for VLEG-CR v2.

Provides:
1. Feature allowlists for UNSW-NB15 (19-feature legacy, 28-feature non-leaky
   intrinsic per-flow, and 42-feature full ablation) and CICIDS2017.
2. Protocol-semantic relational expressions expressible directly in the
   VLEG-CR v2 compiler AST (ratios, asymmetries, TTL differentials, packet rates).
3. Blind brute-force pairwise ratio generator for controlled ablation
   (LLM/domain-guided relational predicates vs. blind O(d^2) ratios).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from traffic.vleg_cr_v2.compiler import eval_expr

# Strictly per-flow feature sets for UNSW-NB15
UNSW_FEATURES_19 = [
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload", "sinpkt", "dinpkt", "sjit",
    "djit", "smean", "dmean",
]

# Non-leaky intrinsic per-flow features: adds single-flow TCP loss/window/RTT
# and HTTP body metadata while STILL strictly excluding all 100-connection
# sliding-window aggregates (ct_*), TCP sequence numbers (stcpb/dtcpb), and
# is_sm_ips_ports.
UNSW_FEATURES_INTRINSIC_28 = UNSW_FEATURES_19 + [
    "sloss", "dloss", "swin", "dwin", "tcprtt", "synack", "ackdat",
    "trans_depth", "response_body_len",
]

# All 42 raw UNSW-NB15 attributes (used ONLY for R4 #11 feature-ablation study)
UNSW_FEATURES_ALL_42 = UNSW_FEATURES_INTRINSIC_28 + [
    "stcpb", "dtcpb", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login",
    "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports",
]

CICIDS2017_FEATURES_14 = [
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Fwd Packet Length Mean",
    "Bwd Packet Length Mean", "SYN Flag Count", "ACK Flag Count",
]

CATEGORICAL_COLS = {"proto", "service", "state"}


@dataclass(frozen=True)
class RelationalExprSpec:
    """Human-auditable cross-feature relational expression."""

    name: str
    expr: str
    required_fields: tuple[str, ...]
    rationale: str


# Protocol-semantic relational expressions expressible in compiler.py AST.
# None of these can be represented by a single axis-aligned CART split.
DOMAIN_RELATIONAL_SPECS: dict[str, tuple[RelationalExprSpec, ...]] = {
    "unsw": (
        RelationalExprSpec(
            name="rel_byte_ratio",
            expr="(sbytes + 1) / (dbytes + 1)",
            required_fields=("sbytes", "dbytes"),
            rationale="Directional byte asymmetry (exfiltration, scanning, or one-way flood vs. balanced reply).",
        ),
        RelationalExprSpec(
            name="rel_pkt_ratio",
            expr="(spkts + 1) / (dpkts + 1)",
            required_fields=("spkts", "dpkts"),
            rationale="Forward-to-reverse packet count asymmetry indicating unanswered probes or asymmetric bursts.",
        ),
        RelationalExprSpec(
            name="rel_ttl_diff",
            expr="sttl - dttl",
            required_fields=("sttl", "dttl"),
            rationale="Signed source-minus-destination TTL differential capturing spoofed/one-way hops or OS mismatch.",
        ),
        RelationalExprSpec(
            name="rel_ttl_abs_diff",
            expr="abs(sttl - dttl)",
            required_fields=("sttl", "dttl"),
            rationale="Absolute TTL path asymmetry between forward and reverse directions.",
        ),
        RelationalExprSpec(
            name="rel_load_ratio",
            expr="(sload + 1) / (dload + 1)",
            required_fields=("sload", "dload"),
            rationale="Bandwidth asymmetry between source and destination bitrates.",
        ),
        RelationalExprSpec(
            name="rel_mean_pkt_ratio",
            expr="(smean + 1) / (dmean + 1)",
            required_fields=("smean", "dmean"),
            rationale="Mean payload size ratio separating small-request/large-response web traffic from outbound exploits.",
        ),
        RelationalExprSpec(
            name="rel_inpkt_ratio",
            expr="(sinpkt + 1) / (dinpkt + 1)",
            required_fields=("sinpkt", "dinpkt"),
            rationale="Inter-packet timing asymmetry between initiator and responder.",
        ),
        RelationalExprSpec(
            name="rel_jit_ratio",
            expr="(sjit + 1) / (djit + 1)",
            required_fields=("sjit", "djit"),
            rationale="Jitter asymmetry reflecting automated attack pacing vs. natural interactive traffic.",
        ),
        RelationalExprSpec(
            name="rel_total_bytes_per_pkt",
            expr="(sbytes + dbytes) / (spkts + dpkts + 1)",
            required_fields=("sbytes", "dbytes", "spkts", "dpkts"),
            rationale="Overall average packet size across the bidirectional flow.",
        ),
        RelationalExprSpec(
            name="rel_effective_pps",
            expr="(spkts + dpkts) / (dur + 0.0001)",
            required_fields=("spkts", "dpkts", "dur"),
            rationale="Total bidirectional packet rate separating micro-burst scans/DoS from sustained sessions.",
        ),
        RelationalExprSpec(
            name="rel_effective_bps",
            expr="(sbytes + dbytes) / (dur + 0.0001)",
            required_fields=("sbytes", "dbytes", "dur"),
            rationale="Total bidirectional byte throughput over flow duration.",
        ),
        RelationalExprSpec(
            name="rel_sjit_per_sinpkt",
            expr="sjit / (sinpkt + 1)",
            required_fields=("sjit", "sinpkt"),
            rationale="Normalized sender jitter relative to sender inter-packet arrival time.",
        ),
        # Activated automatically when using 28-feature intrinsic schema:
        RelationalExprSpec(
            name="rel_win_diff",
            expr="swin - dwin",
            required_fields=("swin", "dwin"),
            rationale="TCP advertised window asymmetry (half-open/unanswered connections have dwin == 0).",
        ),
        RelationalExprSpec(
            name="rel_handshake_ratio",
            expr="(synack + 0.0001) / (ackdat + 0.0001)",
            required_fields=("synack", "ackdat"),
            rationale="TCP 3-way handshake timing ratio between SYN-ACK and ACK-DATA phases.",
        ),
        RelationalExprSpec(
            name="rel_loss_rate",
            expr="(sloss + dloss) / (spkts + dpkts + 1)",
            required_fields=("sloss", "dloss", "spkts", "dpkts"),
            rationale="Retransmission/loss fraction over total packets in the flow.",
        ),
    ),
    "cicids2017": (
        RelationalExprSpec(
            name="rel_fwd_bwd_pkt_ratio",
            expr="(`Total Fwd Packets` + 1) / (`Total Backward Packets` + 1)",
            required_fields=("Total Fwd Packets", "Total Backward Packets"),
            rationale="Forward-to-backward packet asymmetry separating floods/scans from interactive flows.",
        ),
        RelationalExprSpec(
            name="rel_fwd_bwd_len_ratio",
            expr="(`Total Length of Fwd Packets` + 1) / (`Total Length of Bwd Packets` + 1)",
            required_fields=("Total Length of Fwd Packets", "Total Length of Bwd Packets"),
            rationale="Payload byte asymmetry across directions.",
        ),
        RelationalExprSpec(
            name="rel_mean_len_ratio",
            expr="(`Fwd Packet Length Mean` + 1) / (`Bwd Packet Length Mean` + 1)",
            required_fields=("Fwd Packet Length Mean", "Bwd Packet Length Mean"),
            rationale="Average forward vs. backward packet size ratio.",
        ),
        RelationalExprSpec(
            name="rel_iat_cv",
            expr="`Flow IAT Std` / (`Flow IAT Mean` + 1)",
            required_fields=("Flow IAT Std", "Flow IAT Mean"),
            rationale="Coefficient of variation of inter-arrival times (low CV indicates periodic automated tools).",
        ),
        RelationalExprSpec(
            name="rel_syn_ack_diff",
            expr="`SYN Flag Count` - `ACK Flag Count`",
            required_fields=("SYN Flag Count", "ACK Flag Count"),
            rationale="SYN minus ACK flag imbalance indicating SYN floods or unanswered port scans.",
        ),
    ),
}


def available_relational_specs(
    feature_names: Sequence[str], dataset: str = "unsw"
) -> list[RelationalExprSpec]:
    """Return domain relational specs whose required fields exist in `feature_names`."""
    fset = set(feature_names)
    specs = DOMAIN_RELATIONAL_SPECS.get(dataset, ())
    return [s for s in specs if set(s.required_fields).issubset(fset)]


def eval_relational_specs(
    rows: Sequence[dict[str, Any]], specs: Sequence[RelationalExprSpec]
) -> np.ndarray:
    """Evaluate a list of RelationalExprSpecs into a float64 matrix (N, len(specs))."""
    if not specs:
        return np.zeros((len(rows), 0), dtype=np.float64)
    mat = np.zeros((len(rows), len(specs)), dtype=np.float64)
    for i, r in enumerate(rows):
        feats = r["features"]
        for j, spec in enumerate(specs):
            v = eval_expr(spec.expr, feats)
            mat[i, j] = float(v) if v is not None else 0.0
    return np.nan_to_num(mat, nan=0.0, posinf=1e9, neginf=-1e9)


def build_brute_force_ratio_features(
    mem_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
    num_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Blind O(d^2) pairwise ratio baseline (for ablation against domain/LLM relational predicates)."""
    names: list[str] = []
    pairs: list[tuple[str, str]] = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            a, b = num_cols[i], num_cols[j]
            pairs.append((a, b))
            names.append(f"bf_ratio_{a}_over_{b}")

    def compute(rows: Sequence[dict[str, Any]]) -> np.ndarray:
        out = np.zeros((len(rows), len(pairs)), dtype=np.float64)
        for r_idx, row in enumerate(rows):
            f = row["features"]
            for p_idx, (a, b) in enumerate(pairs):
                va = float(f[a])
                vb = float(f[b])
                denom = abs(vb) + 1.0
                out[r_idx, p_idx] = (va + 1.0) / denom
        return np.nan_to_num(out, nan=0.0, posinf=1e9, neginf=-1e9)

    return compute(mem_rows), compute(test_rows), names
