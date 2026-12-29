#!/usr/bin/env python3
"""Bootstrap AVFF cutoff selection using content and stable centroid metrics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def summarize(group: pd.DataFrame) -> dict[str, float | bool]:
    result: dict[str, float | bool] = {
        "ecapa_mean": float(group["ecapa_speaker_cos"].mean()),
        "pesq_mean": float(group["pesq_wb"].mean()),
        "stoi_mean": float(group["stoi"].mean()),
        "centroid_delta_mean_hz": float(group["centroid_delta_hz"].mean()),
    }
    result["content_pass"] = bool(
        result["ecapa_mean"] >= 0.85
        and result["pesq_mean"] >= 3.0
        and result["stoi_mean"] >= 0.95
    )
    result["evidence_pass"] = bool(abs(result["centroid_delta_mean_hz"]) >= 250.0)
    result["valid"] = bool(result["content_pass"] and result["evidence_pass"])
    return result


def select_cutoff(summary: pd.DataFrame) -> float | None:
    valid = summary.loc[summary["valid"]].sort_values("cutoff_hz")
    return None if valid.empty else float(valid.iloc[0]["cutoff_hz"])


def main() -> None:
    args = parse_args()
    merged = pd.read_csv(args.measurements, dtype={"source_clip_id": str, "source_id": str})
    keys = ["source_clip_id", "source_id", "label", "cutoff_hz"]
    metrics = ["ecapa_speaker_cos", "pesq_wb", "stoi", "centroid_delta_hz"]
    if args.bootstrap < 1 or merged.empty or merged[keys].isna().any().any():
        raise ValueError("Expected positive draw count and complete clip identifiers")
    if not np.isfinite(merged[metrics + ["cutoff_hz"]]).all().all():
        raise ValueError("Non-finite audio measurements")
    if merged.duplicated(["source_clip_id", "cutoff_hz"]).any():
        raise ValueError("Duplicate audio clip/cutoff")
    n_clips = merged.source_clip_id.nunique()
    if (merged.groupby("cutoff_hz").size() != n_clips).any():
        raise ValueError("Clip sets differ across cutoffs")
    if (merged.groupby("source_clip_id")[["source_id", "label"]].nunique() != 1).any().any():
        raise ValueError("Identity or label changed across cutoffs")

    point_rows = []
    for cutoff, group in merged.groupby("cutoff_hz"):
        point_rows.append(
            {
                "cutoff_hz": float(cutoff),
                "n": int(len(group)),
                "n_source_ids": int(group["source_id"].nunique()),
                **summarize(group),
            }
        )
    point = pd.DataFrame(point_rows).sort_values("cutoff_hz").reset_index(drop=True)
    selected_point = select_cutoff(point)

    identities = sorted(merged["source_id"].astype(str).unique())
    cutoffs = sorted(merged["cutoff_hz"].unique())
    columns = ["ecapa_speaker_cos", "pesq_wb", "stoi", "centroid_delta_hz"]
    stats: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for cutoff in cutoffs:
        group = merged.loc[merged["cutoff_hz"].eq(cutoff)].assign(
            source_id=lambda frame: frame["source_id"].astype(str)
        )
        aggregate = (
            group.groupby("source_id")[columns]
            .agg(["sum", "count"])
            .reindex(identities)
        )
        sums = np.column_stack(
            [aggregate[(column, "sum")].to_numpy(dtype=np.float64) for column in columns]
        )
        counts = aggregate[(columns[0], "count")].to_numpy(dtype=np.float64)
        stats[float(cutoff)] = (sums, counts)

    rng = np.random.default_rng(args.seed)
    selections: Counter[str] = Counter()
    gate_counts = {
        float(cutoff): {"content": 0, "evidence": 0, "valid": 0}
        for cutoff in cutoffs
    }
    for _ in range(args.bootstrap):
        selected = rng.integers(0, len(identities), size=len(identities))
        rows = []
        for cutoff in cutoffs:
            sums, counts = stats[float(cutoff)]
            means = sums[selected].sum(axis=0) / counts[selected].sum()
            row = {
                "cutoff_hz": float(cutoff),
                "ecapa_mean": float(means[0]),
                "pesq_mean": float(means[1]),
                "stoi_mean": float(means[2]),
                "centroid_delta_mean_hz": float(means[3]),
            }
            row["content_pass"] = bool(
                row["ecapa_mean"] >= 0.85
                and row["pesq_mean"] >= 3.0
                and row["stoi_mean"] >= 0.95
            )
            row["evidence_pass"] = bool(abs(row["centroid_delta_mean_hz"]) >= 250.0)
            row["valid"] = bool(row["content_pass"] and row["evidence_pass"])
            gate_counts[float(cutoff)]["content"] += int(row["content_pass"])
            gate_counts[float(cutoff)]["evidence"] += int(row["evidence_pass"])
            gate_counts[float(cutoff)]["valid"] += int(row["valid"])
            rows.append(row)
        selected_cutoff = select_cutoff(pd.DataFrame(rows))
        selections["none" if selected_cutoff is None else f"{selected_cutoff:g}"] += 1

    frequencies = pd.DataFrame(
        [
            {
                "selected_cutoff_hz": key,
                "count": count,
                "frequency": count / args.bootstrap,
            }
            for key, count in sorted(selections.items())
        ]
    )
    gate_frequency = pd.DataFrame(
        [
            {
                "cutoff_hz": cutoff,
                "content_pass_frequency": counts["content"] / args.bootstrap,
                "evidence_pass_frequency": counts["evidence"] / args.bootstrap,
                "valid_frequency": counts["valid"] / args.bootstrap,
            }
            for cutoff, counts in sorted(gate_counts.items())
        ]
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    point.to_csv(out_dir / "point_summary.csv", index=False)
    frequencies.to_csv(out_dir / "selection_frequency.csv", index=False)
    gate_frequency.to_csv(out_dir / "gate_frequency.csv", index=False)
    decision = {
        "selected_cutoff_hz": selected_point,
        "selection_rule": (
            "Select the lowest cutoff satisfying mean ECAPA >= .85, PESQ >= 3, "
            "STOI >= .95, and |global spectral-centroid change| >= 250 Hz."
        ),
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_unit": "source_identity",
    }
    (out_dir / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8"
    )
    report = [
        "# AVFF cutoff selection",
        "",
        decision["selection_rule"],
        "",
        "## Point estimates",
        "",
        "```text",
        point.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "```",
        "",
        "## Identity-bootstrap selection",
        "",
        "```text",
        frequencies.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "```",
        "",
        "## Gate stability",
        "",
        "```text",
        gate_frequency.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "```",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))
    print(frequencies.to_string(index=False))
    print(gate_frequency.to_string(index=False))


if __name__ == "__main__":
    main()
