#!/usr/bin/env python3
"""Audit PESQ/STOI/SNR and centroid on serialized AVFF audio views."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profiling_mvp.metrics import spectral_centroid
from scripts.audit_avff_audio_content import load_mono_16k
from scripts.design_avff_hf_audio_probe import pesq_score, snr_db, stoi_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views-csv", required=True)
    parser.add_argument("--reference-column", default="clean_path")
    parser.add_argument("--attacked-column", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def load_pair(
    index: int, reference_path: str, attacked_path: str
) -> tuple[int, np.ndarray, np.ndarray]:
    reference = load_mono_16k(reference_path)
    attacked = load_mono_16k(attacked_path)
    length = min(reference.size, attacked.size)
    return index, reference[:length], attacked[:length]


def bootstrap_means(
    frame: pd.DataFrame, columns: list[str], replicates: int, seed: int
) -> dict[str, dict[str, float]]:
    identities = sorted(frame["source_id"].astype(str).unique())
    grouped = frame.assign(source_id=frame["source_id"].astype(str)).groupby(
        "source_id"
    )[columns]
    aggregate = grouped.agg(["sum", "count"]).reindex(identities)
    rng = np.random.default_rng(seed)
    output: dict[str, dict[str, float]] = {}
    for column in columns:
        sums = aggregate[(column, "sum")].to_numpy(dtype=np.float64)
        counts = aggregate[(column, "count")].to_numpy(dtype=np.float64)
        samples = np.empty(replicates, dtype=np.float64)
        for replicate in range(replicates):
            selected = rng.integers(0, len(identities), size=len(identities))
            samples[replicate] = sums[selected].sum() / counts[selected].sum()
        output[column] = {
            "mean": float(frame[column].mean()),
            "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)),
        }
    return output


def main() -> None:
    args = parse_args()
    views = pd.read_csv(args.views_csv).reset_index(drop=True)
    loaded: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                load_pair,
                index,
                str(row[args.reference_column]),
                str(row[args.attacked_column]),
            ): index
            for index, row in views.iterrows()
        }
        for done, future in enumerate(as_completed(futures), start=1):
            index = futures[future]
            try:
                _, reference, attacked = future.result()
                loaded[index] = (reference, attacked)
            except Exception as exc:
                errors.append(
                    {
                        "source_clip_id": str(views.loc[index, "source_clip_id"]),
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
                )
            if done == 1 or done % 25 == 0 or done == len(futures):
                print(
                    f"[serialized-quality:load] {done}/{len(futures)}, "
                    f"ok={len(loaded)}, errors={len(errors)}",
                    flush=True,
                )

    records = []
    loaded_indexes = sorted(loaded)
    for done, index in enumerate(loaded_indexes, start=1):
        reference, attacked = loaded[index]
        try:
            records.append(
                {
                    "source_clip_id": str(views.loc[index, "source_clip_id"]),
                    "source_id": str(views.loc[index, "source_id"]),
                    "label": int(views.loc[index, "label"]),
                    "pesq_wb": pesq_score(reference, attacked),
                    "stoi": stoi_score(reference, attacked),
                    "audio_snr_db": snr_db(reference, attacked),
                    "centroid_delta_hz": spectral_centroid(attacked, 16_000)
                    - spectral_centroid(reference, 16_000),
                    "common_samples": int(reference.size),
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "source_clip_id": str(views.loc[index, "source_clip_id"]),
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
        if done == 1 or done % 25 == 0 or done == len(loaded_indexes):
            print(
                f"[serialized-quality:metrics] {done}/{len(loaded_indexes)}, "
                f"ok={len(records)}, errors={len(errors)}",
                flush=True,
            )
    per_clip = pd.DataFrame(records)
    if per_clip.empty:
        raise RuntimeError("No serialized audio pairs completed")
    columns = ["pesq_wb", "stoi", "audio_snr_db", "centroid_delta_hz"]
    metrics = bootstrap_means(per_clip, columns, args.bootstrap, args.seed)
    summary = {
        "n": int(len(per_clip)),
        "n_source_ids": int(per_clip["source_id"].nunique()),
        "n_errors": int(len(errors)),
        "reference_column": args.reference_column,
        "attacked_column": args.attacked_column,
        "metrics": metrics,
        "pesq_pass": bool(metrics["pesq_wb"]["mean"] >= 3.0),
        "stoi_pass": bool(metrics["stoi"]["mean"] >= 0.95),
        "centroid_pass": bool(metrics["centroid_delta_hz"]["mean"] <= -250.0),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_clip.to_csv(out_dir / "per_clip.csv", index=False)
    pd.DataFrame(errors).to_csv(out_dir / "errors.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    lines = [
        "# AVFF serialized audio quality audit",
        "",
        f"Reference: `{args.reference_column}`; attacked: `{args.attacked_column}`.",
        "",
        "```json",
        json.dumps(summary, indent=2, sort_keys=True),
        "```",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
