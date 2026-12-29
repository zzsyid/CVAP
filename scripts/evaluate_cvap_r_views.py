#!/usr/bin/env python3
"""Evaluate clean/probe/control repair views with one detector checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profiling_mvp.detectors import load_plugin_detector  # noqa: E402
from profiling_mvp.io import load_clip  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views-csv", required=True)
    parser.add_argument("--detector-plugin", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fake-threshold", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=125)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _rank_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    sorted_scores = scores[order]
    cursor = 0
    while cursor < len(scores):
        end = cursor + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[cursor]:
            end += 1
        if end - cursor > 1:
            ranks[order[cursor:end]] = (cursor + 1 + end) / 2.0
        cursor = end
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    precision = np.cumsum(sorted_labels == 1) / np.arange(1, len(labels) + 1)
    return float((precision * (sorted_labels == 1)).sum() / positives)


def _cross_class_tie_rate(labels: np.ndarray, scores: np.ndarray) -> float:
    fake = scores[labels == 1]
    real = scores[labels == 0]
    if len(fake) == 0 or len(real) == 0:
        return float("nan")
    return float((fake[:, None] == real[None, :]).mean())


def _safe_logit(detector: Any, clip: Any) -> float:
    value = float(detector.predict_clip_logit(clip))
    if not math.isfinite(value):
        raise ValueError("Expected a finite detector logit")
    return value


def _view_row(row: pd.Series, view: str) -> Dict[str, Any]:
    return {
        "clip_id": row[f"{view}_clip_id"],
        "sample_id": f"{row.get('sample_id', row.get('source_clip_id'))}|{view}",
        "path": row[f"{view}_path"],
        "label": int(row["label"]),
        "fake_type": row.get("fake_type", ""),
        "dataset": row.get("dataset", "FakeAVCeleb"),
        "source_clip_id": row["source_clip_id"],
    }


def main() -> None:
    args = parse_args()
    views = pd.read_csv(args.views_csv).reset_index(drop=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "view_scores.csv"
    metrics_path = out_dir / "repair_metrics.json"
    rows: List[Dict[str, Any]] = []
    done = set()
    if args.resume and scores_path.is_file():
        previous = pd.read_csv(scores_path)
        rows = previous.to_dict("records")
        done = set(previous["source_clip_id"].astype(str))

    detector = load_plugin_detector(args.detector_plugin)
    for index, source_row in views.iterrows():
        source_clip_id = str(source_row["source_clip_id"])
        if source_clip_id in done:
            continue
        record: Dict[str, Any] = {
            "source_clip_id": source_clip_id,
            "source_id": source_row.get("source_id", ""),
            "label": int(source_row["label"]),
            "fake_type": source_row.get("fake_type", ""),
            "dataset": source_row.get("dataset", ""),
            "target_probe": source_row["target_probe"],
            "control_probe": source_row["control_probe"],
            "tier": source_row["tier"],
            "status": "ok",
            "error": "",
        }
        started = time.perf_counter()
        try:
            for view in ("clean", "probe", "control"):
                row = _view_row(source_row, view)
                clip = load_clip(
                    row,
                    max_frames=args.max_frames,
                    frame_stride=args.frame_stride,
                    image_size=args.image_size,
                )
                score = float(detector.predict_clip(clip))
                logit = _safe_logit(detector, clip)
                record[f"{view}_score"] = score
                record[f"{view}_logit"] = logit
                record[f"{view}_pred"] = int(score >= args.fake_threshold)
            record["originally_correct_fake"] = int(
                record["label"] == 1 and record["clean_pred"] == 1
            )
            record["probe_flip"] = int(
                record["originally_correct_fake"] == 1 and record["probe_pred"] == 0
            )
            record["control_flip"] = int(
                record["originally_correct_fake"] == 1 and record["control_pred"] == 0
            )
            record["probe_logit_delta"] = record["probe_logit"] - record["clean_logit"]
            record["control_logit_delta"] = record["control_logit"] - record["clean_logit"]
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{exc.__class__.__name__}: {exc}"
        record["runtime_sec"] = time.perf_counter() - started
        rows.append(record)
        pd.DataFrame(rows).to_csv(scores_path, index=False)
        completed = index + 1
        if completed == 1 or completed % 10 == 0 or completed == len(views):
            print(f"[repair-eval] {completed}/{len(views)}", flush=True)

    scores = pd.DataFrame(rows)
    ok = scores[scores["status"].astype(str).eq("ok")].copy()
    labels = pd.to_numeric(ok["label"]).to_numpy(dtype=int)
    clean_scores = pd.to_numeric(ok["clean_score"]).to_numpy(dtype=float)
    view_scores = {
        view: pd.to_numeric(ok[f"{view}_score"]).to_numpy(dtype=float)
        for view in ("clean", "probe", "control")
    }
    view_logits = {
        view: pd.to_numeric(ok[f"{view}_logit"]).to_numpy(dtype=float)
        for view in ("clean", "probe", "control")
    }
    clean_predictions = pd.to_numeric(ok["clean_pred"]).to_numpy(dtype=int)
    correct_fake = ok[pd.to_numeric(ok["originally_correct_fake"]).eq(1)].copy()
    denominator = len(correct_fake)
    probe_asr = float(pd.to_numeric(correct_fake["probe_flip"]).mean()) if denominator else float("nan")
    control_asr = float(pd.to_numeric(correct_fake["control_flip"]).mean()) if denominator else float("nan")
    metrics = {
        "detector": getattr(detector, "name", Path(args.detector_plugin).stem),
        "views_csv": str(Path(args.views_csv).resolve()),
        "target_probe": str(ok["target_probe"].iloc[0]) if not ok.empty else "",
        "control_probe": str(ok["control_probe"].iloc[0]) if not ok.empty else "",
        "tier": str(ok["tier"].iloc[0]) if not ok.empty else "",
        "threshold": args.fake_threshold,
        "n_total": int(len(scores)),
        "n_ok": int(len(ok)),
        "n_error": int((scores["status"].astype(str) != "ok").sum()),
        "clean_auc": _rank_auc(labels, view_logits["clean"]) if len(ok) else float("nan"),
        "probe_auc": _rank_auc(labels, view_logits["probe"]) if len(ok) else float("nan"),
        "control_auc": _rank_auc(labels, view_logits["control"]) if len(ok) else float("nan"),
        "worst_auc": (
            min(_rank_auc(labels, view_logits[view]) for view in view_logits)
            if len(ok)
            else float("nan")
        ),
        "clean_ap": _average_precision(labels, view_logits["clean"]) if len(ok) else float("nan"),
        "clean_probability_auc": (
            _rank_auc(labels, clean_scores) if len(ok) else float("nan")
        ),
        "clean_probability_cross_class_tie_rate": (
            _cross_class_tie_rate(labels, clean_scores)
            if len(ok)
            else float("nan")
        ),
        "clean_acc": float(np.mean(clean_predictions == labels)) if len(ok) else float("nan"),
        "n_originally_correct_fake": int(denominator),
        "probe_asr": probe_asr,
        "control_asr": control_asr,
        "validated_asr": max(0.0, probe_asr - control_asr) if denominator else float("nan"),
        "control_gap": probe_asr - control_asr if denominator else float("nan"),
        "probe_logit_delta": float(pd.to_numeric(correct_fake["probe_logit_delta"]).mean()) if denominator else float("nan"),
        "control_logit_delta": float(pd.to_numeric(correct_fake["control_logit_delta"]).mean()) if denominator else float("nan"),
    }
    for view in ("probe", "control"):
        metrics[f"{view}_probability_auc"] = (
            _rank_auc(labels, view_scores[view]) if len(ok) else float("nan")
        )
        metrics[f"{view}_probability_cross_class_tie_rate"] = (
            _cross_class_tie_rate(labels, view_scores[view])
            if len(ok)
            else float("nan")
        )
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(out_dir / "repair_metrics.csv", index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
