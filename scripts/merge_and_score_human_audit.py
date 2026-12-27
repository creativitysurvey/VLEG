"""Merge independent Rater 1 & Rater 2 blind audit CSVs and compute full statistics.

Supports CSVs exported from either `docs/human_audit/blind_audit_form.html` or
filled in Excel/WPS via `docs/human_audit/rater{1,2}_blind_sheet.csv`.

Computes per-dataset (UNSW-NB15, CICIDS2017) and pooled (38-item) summaries:
  - Quadratic weighted Cohen's kappa (with exact & within-1 agreement rates)
  - Per-method Mean +/- SD on Readability, Protocol Plausibility, SOC Actionability, and Overall
  - Two-sided Mann-Whitney U tests comparing VLEG-CR v2 vs baseline symbolic methods
  - Optional write-back into the official `results/vleg_cr_v2_a800/.../human_audit_blind.csv` files
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import mannwhitneyu
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
AXES = ("readability_1to5", "protocol_plausibility_1to5", "soc_actionable_1to5")
METHOD_ORDER = (
    "vleg_cr_v2",
    "vleg_cr_v2_relational_tree",
    "cart_depth3",
    "ripper",
    "trustee_depth3",
)
METHOD_LABELS = {
    "vleg_cr_v2": "VLEG-CR v2 (Compiled Rules)",
    "vleg_cr_v2_relational_tree": "VLEG-CR v2 Relational-Tree",
    "cart_depth3": "CART (depth=3)",
    "ripper": "RIPPER (wittgenstein)",
    "trustee_depth3": "Trustee (RF->Tree d=3)",
}
DATASET_DIRS = {
    "UNSW-NB15": ROOT / "results/vleg_cr_v2_a800/unsw28_binary_qwen2.5_32b-instruct",
    "CICIDS2017": ROOT / "results/vleg_cr_v2_a800/cicids2017_binary_qwen2.5_32b-instruct",
}


def _load_rater_csv(path: Path, rater_tag: str) -> dict[tuple[str, str], dict[str, int | str]]:
    out: dict[tuple[str, str], dict[str, int | str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"].strip()
            aid = row["audit_id"].strip()
            entry: dict[str, int | str] = {"notes": (row.get("notes") or "").strip()}
            for ax in AXES:
                col = f"{rater_tag}_{ax}"
                raw = (row.get(col) or row.get(ax) or "").strip()
                if not raw:
                    raise ValueError(f"Missing score in {path}: ({ds}, {aid}) column {col}")
                val = int(raw)
                if not (1 <= val <= 5):
                    raise ValueError(f"Score out of range [1,5] in {path}: ({ds}, {aid}) {col}={val}")
                entry[ax] = val
            out[(ds, aid)] = entry
    return out


def _summarize_subset(records: list[dict]) -> dict:
    agreement: dict[str, dict[str, float]] = {}
    for ax in AXES:
        r1 = [rec["r1"][ax] for rec in records]
        r2 = [rec["r2"][ax] for rec in records]
        exact = sum(a == b for a, b in zip(r1, r2)) / len(r1)
        within1 = sum(abs(a - b) <= 1 for a, b in zip(r1, r2)) / len(r1)
        # Guard against zero-variance edge case in cohen_kappa_score
        if len(set(r1)) == 1 and set(r1) == set(r2):
            kappa = 1.0
        else:
            kappa = float(cohen_kappa_score(r1, r2, weights="quadratic"))
        agreement[ax] = {
            "quadratic_kappa": round(kappa, 4),
            "exact_agreement_pct": round(100.0 * exact, 1),
            "within_1_agreement_pct": round(100.0 * within1, 1),
            "n": len(r1),
        }

    # Overall pooled kappa across all 3 axes concatenated
    r1_all = [rec["r1"][ax] for rec in records for ax in AXES]
    r2_all = [rec["r2"][ax] for rec in records for ax in AXES]
    overall_kappa = (
        1.0
        if len(set(r1_all)) == 1 and set(r1_all) == set(r2_all)
        else float(cohen_kappa_score(r1_all, r2_all, weights="quadratic"))
    )
    agreement["overall_3axes"] = {
        "quadratic_kappa": round(overall_kappa, 4),
        "exact_agreement_pct": round(100.0 * sum(a == b for a, b in zip(r1_all, r2_all)) / len(r1_all), 1),
        "within_1_agreement_pct": round(100.0 * sum(abs(a - b) <= 1 for a, b in zip(r1_all, r2_all)) / len(r1_all), 1),
        "n": len(r1_all),
    }

    by_method_raw: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        m = rec["method"]
        means_this = []
        for ax in AXES:
            avg = 0.5 * (rec["r1"][ax] + rec["r2"][ax])
            by_method_raw[m][ax].append(avg)
            means_this.append(avg)
        by_method_raw[m]["composite"].append(statistics.mean(means_this))

    by_method: dict[str, dict[str, object]] = {}
    for m in METHOD_ORDER:
        if m not in by_method_raw:
            continue
        ax_map = by_method_raw[m]
        by_method[m] = {
            "n": len(ax_map["composite"]),
            **{
                k: {
                    "mean": round(statistics.mean(vals), 2),
                    "sd": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 2),
                    "formatted": f"{statistics.mean(vals):.2f} +/- {(statistics.stdev(vals) if len(vals) > 1 else 0.0):.2f}",
                }
                for k, vals in ax_map.items()
            },
        }

    # Mann-Whitney U comparisons: vleg_cr_v2 vs each baseline on composite score
    mwu_vs_vleg: dict[str, dict[str, float]] = {}
    if "vleg_cr_v2" in by_method_raw:
        vleg_vals = by_method_raw["vleg_cr_v2"]["composite"]
        for m in METHOD_ORDER:
            if m == "vleg_cr_v2" or m not in by_method_raw:
                continue
            stat, pval = mannwhitneyu(vleg_vals, by_method_raw[m]["composite"], alternative="two-sided")
            mwu_vs_vleg[m] = {
                "u_stat": round(float(stat), 2),
                "p_two_sided": round(float(pval), 4),
                "delta_mean": round(statistics.mean(vleg_vals) - statistics.mean(by_method_raw[m]["composite"]), 2),
            }

    return {
        "n_items": len(records),
        "agreement": agreement,
        "by_method": by_method,
        "mwu_composite_vleg_vs": mwu_vs_vleg,
    }


def _write_back_official_csvs(
    r1_map: dict[tuple[str, str], dict[str, int | str]],
    r2_map: dict[tuple[str, str], dict[str, int | str]],
) -> None:
    for ds_name, ds_dir in DATASET_DIRS.items():
        csv_path = ds_dir / "human_audit_blind.csv"
        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        for row in rows:
            key = (ds_name, row["audit_id"].strip())
            e1, e2 = r1_map[key], r2_map[key]
            for ax in AXES:
                row[f"rater1_{ax}"] = str(e1[ax])
                row[f"rater2_{ax}"] = str(e2[ax])
            notes = [n for n in (f"R1: {e1['notes']}" if e1["notes"] else "", f"R2: {e2['notes']}" if e2["notes"] else "") if n]
            row["notes"] = " | ".join(notes)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _format_latex_table(pooled: dict) -> str:
    lines = [
        "% Ready-to-paste rows for Section 4.7 Double-Blind Human Audit Table",
    ]
    bm = pooled["by_method"]
    for m in METHOD_ORDER:
        if m not in bm:
            continue
        row = bm[m]
        label = METHOD_LABELS[m]
        r = row["readability_1to5"]
        p = row["protocol_plausibility_1to5"]
        s = row["soc_actionable_1to5"]
        c = row["composite"]
        lines.append(
            f"{label} & {row['n']} & "
            f"{r['mean']:.2f} $\\pm$ {r['sd']:.2f} & "
            f"{p['mean']:.2f} $\\pm$ {p['sd']:.2f} & "
            f"{s['mean']:.2f} $\\pm$ {s['sd']:.2f} & "
            f"{c['mean']:.2f} $\\pm$ {c['sd']:.2f} \\\\"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rater1", type=Path, required=True, help="Completed Rater 1 CSV file")
    ap.add_argument("--rater2", type=Path, required=True, help="Completed Rater 2 CSV file")
    ap.add_argument(
        "--write-back",
        action="store_true",
        help="Write validated ratings back into results/vleg_cr_v2_a800/*/human_audit_blind.csv",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path to save the full JSON summary",
    )
    args = ap.parse_args()

    r1_map = _load_rater_csv(args.rater1, "rater1")
    r2_map = _load_rater_csv(args.rater2, "rater2")

    records: list[dict] = []
    for ds_name, ds_dir in DATASET_DIRS.items():
        answer_key = json.loads((ds_dir / "human_audit_answer_key.json").read_text(encoding="utf-8"))
        with (ds_dir / "human_audit_blind.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                aid = row["audit_id"].strip()
                key = (ds_name, aid)
                if key not in r1_map:
                    raise ValueError(f"Rater 1 CSV missing item {key}")
                if key not in r2_map:
                    raise ValueError(f"Rater 2 CSV missing item {key}")
                records.append(
                    {
                        "dataset": ds_name,
                        "audit_id": aid,
                        "method": answer_key[aid],
                        "r1": r1_map[key],
                        "r2": r2_map[key],
                    }
                )

    report = {
        "pooled_all_38": _summarize_subset(records),
        "by_dataset": {
            ds_name: _summarize_subset([r for r in records if r["dataset"] == ds_name])
            for ds_name in DATASET_DIRS
        },
    }

    if args.write_back:
        _write_back_official_csvs(r1_map, r2_map)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print("\n" + _format_latex_table(report["pooled_all_38"]))


if __name__ == "__main__":
    main()
