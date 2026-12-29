#!/usr/bin/env python3
"""Evaluate OpenAVFF with one persistent model load for clean or repair views."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


DEFAULT_REPO = Path("third_party/OpenAVFF")
DEFAULT_CKPT = DEFAULT_REPO / "checkpoints/stage-3.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest")
    inputs.add_argument("--views-csv")
    parser.add_argument("--repo-root", default=str(DEFAULT_REPO))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fake-threshold", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _normalize_state(checkpoint: object) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("OpenAVFF checkpoint must be a mapping")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("OpenAVFF checkpoint model payload must be a mapping")
    return {
        (str(key)[7:] if str(key).startswith("module.") else str(key)): value
        for key, value in state.items()
    }


def _infer_num_frames(state: Dict[str, torch.Tensor]) -> int:
    value = state.get("a2v.mlp.linear.weight")
    if value is not None and int(value.shape[1]) % 32 == 0:
        return int(value.shape[1]) // 32
    return 16


def _audio_config() -> Dict[str, object]:
    return {
        "num_mel_bins": 128,
        "target_length": 1024,
        "freqm": 0,
        "timem": 0,
        "mixup": 0,
        "mode": "eval",
        "mean": -5.081,
        "std": 4.4849,
        "noise": False,
        "im_res": 224,
    }


def _load_model(args: argparse.Namespace):
    repo = Path(args.repo_root).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    dataloader = importlib.import_module("src.dataloader")
    model_module = importlib.import_module("src.models.video_cav_mae")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = _normalize_state(checkpoint)
    num_frames = _infer_num_frames(state)
    model = model_module.VideoCAVMAEFT(n_frames=num_frames)
    model_state = model.state_dict()
    compatible = {
        key: value for key, value in state.items()
        if key in model_state and tuple(model_state[key].shape) == tuple(value.shape)
    }
    coverage = len(compatible) / max(1, len(model_state))
    if coverage < 0.95:
        raise RuntimeError(
            f"OpenAVFF checkpoint coverage too low: {len(compatible)}/{len(model_state)}"
        )
    model.load_state_dict(compatible, strict=False)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    return dataloader, model, device, num_frames, len(compatible), len(model_state)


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
    return float(
        (ranks[labels == 1].sum() - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def _cross_class_tie_rate(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    return float((positives[:, None] == negatives[None, :]).mean())


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    precision = np.cumsum(sorted_labels == 1) / np.arange(1, len(labels) + 1)
    return float((precision * (sorted_labels == 1)).sum() / positives)


def _eer(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    best_gap = float("inf")
    best_eer = float("nan")
    for threshold in np.unique(np.concatenate([scores, [scores.min() - 1e-9, scores.max() + 1e-9]])):
        predictions = scores >= threshold
        fpr = float(((predictions == 1) & (labels == 0)).sum() / negatives)
        fnr = float(((predictions == 0) & (labels == 1)).sum() / positives)
        if abs(fpr - fnr) < best_gap:
            best_gap = abs(fpr - fnr)
            best_eer = (fpr + fnr) / 2.0
    return float(best_eer)


def _write_dataset_csv(rows: pd.DataFrame, path: Path, path_column: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_name", "label"])
        for _, row in rows.iterrows():
            writer.writerow([row[path_column], int(row["label"])])


@torch.inference_mode()
def _score_dataset(model, dataset, device: torch.device, batch_size: int, num_workers: int) -> Tuple[List[float], List[float]]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    scores: List[float] = []
    logits: List[float] = []
    for index, batch in enumerate(loader):
        audio, video = batch[0].to(device), batch[1].to(device)
        with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
            output = model(audio, video)
        fake_logit = output[:, 0].float()
        logits.extend(fake_logit.cpu().tolist())
        scores.extend(torch.sigmoid(fake_logit).cpu().tolist())
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(loader):
            print(f"[avff-direct] batches {index + 1}/{len(loader)}", flush=True)
    return scores, logits


def _clean_eval(args: argparse.Namespace, dataloader, model, device, num_frames, loaded, total) -> None:
    out_dir = Path(args.out_dir)
    metrics_path = out_dir / "clean_metrics.json"
    if args.resume and metrics_path.is_file():
        print(metrics_path.read_text(encoding="utf-8"))
        return
    rows = pd.read_csv(args.manifest).reset_index(drop=True)
    generated = out_dir / "generated_csv/clean.csv"
    _write_dataset_csv(rows, generated, "path")
    dataset = dataloader.VideoAudioEvalDataset(str(generated), _audio_config(), num_frames=num_frames)
    scores, logits = _score_dataset(model, dataset, device, args.batch_size, args.num_workers)
    labels = pd.to_numeric(rows["label"]).to_numpy(dtype=int)
    predictions = (np.asarray(scores) >= args.fake_threshold).astype(int)
    result = rows.copy()
    result["detector"] = "avff_published_direct"
    result["original_score"] = scores
    result["original_logit"] = logits
    result["pred"] = predictions
    result["correct"] = (predictions == labels).astype(int)
    result["originally_correct_fake"] = ((labels == 1) & (predictions == 1)).astype(int)
    result["status"] = "ok"
    result["error"] = ""
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "clean_scores.csv", index=False)
    score_array = np.asarray(scores, dtype=float)
    logit_array = np.asarray(logits, dtype=float)
    metrics = {
        "detector": "avff_published_direct",
        "manifest": str(Path(args.manifest).resolve()),
        "n_total": int(len(rows)),
        "n_ok": int(len(rows)),
        "n_error": 0,
        "n_fake": int((labels == 1).sum()),
        "n_real": int((labels == 0).sum()),
        "auc": _rank_auc(labels, logit_array),
        "ap": _average_precision(labels, logit_array),
        "eer": _eer(labels, logit_array),
        "probability_auc": _rank_auc(labels, score_array),
        "probability_ap": _average_precision(labels, score_array),
        "probability_cross_class_tie_rate": _cross_class_tie_rate(
            labels,
            score_array,
        ),
        "probability_zero_rate": float((score_array == 0.0).mean()),
        "probability_one_rate": float((score_array == 1.0).mean()),
        "acc": float(np.mean(predictions == labels)),
        "n_originally_correct_fake": int(result["originally_correct_fake"].sum()),
        "threshold": args.fake_threshold,
        "threshold_logit": float(
            math.log(args.fake_threshold / (1.0 - args.fake_threshold))
        ),
        "checkpoint_loaded_keys": loaded,
        "checkpoint_model_keys": total,
        "checkpoint_coverage": loaded / max(1, total),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(out_dir / "clean_metrics.csv", index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))


def _views_eval(args: argparse.Namespace, dataloader, model, device, num_frames, loaded, total) -> None:
    out_dir = Path(args.out_dir)
    metrics_path = out_dir / "repair_metrics.json"
    if args.resume and metrics_path.is_file():
        print(metrics_path.read_text(encoding="utf-8"))
        return
    views = pd.read_csv(args.views_csv).reset_index(drop=True)
    outputs: Dict[str, Tuple[List[float], List[float]]] = {}
    for view in ("clean", "probe", "control"):
        generated = out_dir / f"generated_csv/{view}.csv"
        _write_dataset_csv(views, generated, f"{view}_path")
        dataset = dataloader.VideoAudioEvalDataset(str(generated), _audio_config(), num_frames=num_frames)
        outputs[view] = _score_dataset(model, dataset, device, args.batch_size, args.num_workers)
    rows = views[["source_clip_id", "source_id", "label", "target_probe", "control_probe", "tier"]].copy()
    for view in ("clean", "probe", "control"):
        scores, logits = outputs[view]
        rows[f"{view}_score"] = scores
        rows[f"{view}_logit"] = logits
        rows[f"{view}_pred"] = (np.asarray(scores) >= args.fake_threshold).astype(int)
    rows["originally_correct_fake"] = ((rows["label"] == 1) & (rows["clean_pred"] == 1)).astype(int)
    rows["probe_flip"] = ((rows["originally_correct_fake"] == 1) & (rows["probe_pred"] == 0)).astype(int)
    rows["control_flip"] = ((rows["originally_correct_fake"] == 1) & (rows["control_pred"] == 0)).astype(int)
    rows["probe_logit_delta"] = rows["probe_logit"] - rows["clean_logit"]
    rows["control_logit_delta"] = rows["control_logit"] - rows["clean_logit"]
    rows["status"] = "ok"
    rows["error"] = ""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "view_scores.csv", index=False)
    labels = pd.to_numeric(rows["label"]).to_numpy(dtype=int)
    clean_scores = pd.to_numeric(rows["clean_score"]).to_numpy(dtype=float)
    view_logits = {
        view: pd.to_numeric(rows[f"{view}_logit"]).to_numpy(dtype=float)
        for view in ("clean", "probe", "control")
    }
    view_aucs = {
        view: _rank_auc(labels, logits)
        for view, logits in view_logits.items()
    }
    correct = rows[rows["originally_correct_fake"] == 1]
    denominator = len(correct)
    probe_asr = float(correct["probe_flip"].mean()) if denominator else float("nan")
    control_asr = float(correct["control_flip"].mean()) if denominator else float("nan")
    metrics = {
        "detector": "avff_published_direct",
        "views_csv": str(Path(args.views_csv).resolve()),
        "target_probe": str(rows["target_probe"].iloc[0]),
        "control_probe": str(rows["control_probe"].iloc[0]),
        "tier": str(rows["tier"].iloc[0]),
        "threshold": args.fake_threshold,
        "n_total": int(len(rows)),
        "n_ok": int(len(rows)),
        "n_error": 0,
        "clean_auc": view_aucs["clean"],
        "probe_auc": view_aucs["probe"],
        "control_auc": view_aucs["control"],
        "worst_auc": min(view_aucs.values()),
        "clean_ap": _average_precision(labels, view_logits["clean"]),
        "clean_probability_auc": _rank_auc(labels, clean_scores),
        "clean_acc": float(np.mean(pd.to_numeric(rows["clean_pred"]).to_numpy(dtype=int) == labels)),
        "n_originally_correct_fake": int(denominator),
        "probe_asr": probe_asr,
        "control_asr": control_asr,
        "validated_asr": max(0.0, probe_asr - control_asr) if denominator else float("nan"),
        "control_gap": probe_asr - control_asr if denominator else float("nan"),
        "probe_logit_delta": float(correct["probe_logit_delta"].mean()) if denominator else float("nan"),
        "control_logit_delta": float(correct["control_logit_delta"].mean()) if denominator else float("nan"),
        "checkpoint_loaded_keys": loaded,
        "checkpoint_model_keys": total,
        "checkpoint_coverage": loaded / max(1, total),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(out_dir / "repair_metrics.csv", index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    dataloader, model, device, num_frames, loaded, total = _load_model(args)
    if args.manifest:
        _clean_eval(args, dataloader, model, device, num_frames, loaded, total)
    else:
        _views_eval(args, dataloader, model, device, num_frames, loaded, total)


if __name__ == "__main__":
    main()
