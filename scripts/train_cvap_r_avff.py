#!/usr/bin/env python3
"""Fine-tune OpenAVFF with aligned CVAP-R repair views."""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DEFAULT_REPO = Path("third_party/OpenAVFF")
DEFAULT_CKPT = DEFAULT_REPO / "checkpoints/stage-3.pth"
METHODS = ("clean_ft", "targeted_aug", "control_only", "cvap_r")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-views", required=True)
    parser.add_argument("--val-views", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--method", choices=METHODS, default="cvap_r")
    parser.add_argument("--repo-root", default=str(DEFAULT_REPO))
    parser.add_argument("--init-ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=5e-7)
    parser.add_argument("--lambda-probe", type=float, default=1.0)
    parser.add_argument("--lambda-control", type=float, default=0.5)
    parser.add_argument("--lambda-consistency", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--log-frequency", type=int, default=10)
    return parser.parse_args()


def _normalize_state(checkpoint: object) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a mapping, got {type(checkpoint).__name__}")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("Checkpoint model payload must be a mapping")
    return {
        (str(key)[7:] if str(key).startswith("module.") else str(key)): value
        for key, value in state.items()
    }


def _infer_num_frames(state: Dict[str, torch.Tensor]) -> int:
    value = state.get("a2v.mlp.linear.weight")
    if value is not None and int(value.shape[1]) % 32 == 0:
        return int(value.shape[1]) // 32
    return 16


def _rank_auc(labels: List[int], scores: List[float]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and scores[order[end]] == scores[order[cursor]]:
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        for offset in range(cursor, end):
            ranks[order[offset]] = average_rank
        cursor = end
    rank_sum = sum(ranks[index] for index, label in enumerate(labels) if label == 1)
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def _write_openavff_csv(views: pd.DataFrame, path: Path, view: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_name", "label"])
        for _, row in views.iterrows():
            writer.writerow([row[f"{view}_path"], int(row["label"])])


class AlignedViewsDataset(Dataset):
    def __init__(self, datasets: Dict[str, Dataset]) -> None:
        if not datasets:
            raise ValueError("At least one OpenAVFF view is required")
        self.datasets = datasets
        lengths = {len(dataset) for dataset in datasets.values()}
        if len(lengths) != 1:
            raise ValueError("Aligned OpenAVFF view datasets have different lengths")
        self.length = lengths.pop()

    def __len__(self) -> int:
        return self.length

    @staticmethod
    def _without_name(item):
        return item[0], item[1], item[2]

    def __getitem__(self, index: int):
        item: Dict[str, torch.Tensor] = {}
        label = None
        for view, dataset in self.datasets.items():
            audio, video, view_label = self._without_name(dataset[index])
            if label is None:
                label = view_label
            elif not torch.equal(label, view_label):
                raise RuntimeError(f"OpenAVFF {view} labels are misaligned")
            item[f"{view}_audio"] = audio
            item[f"{view}_video"] = video
        item["label"] = label
        return item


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


def _make_datasets(
    dataloader_module,
    views_path: str,
    work_dir: Path,
    num_frames: int,
    active_views: tuple[str, ...],
):
    views = pd.read_csv(views_path)
    config = _audio_config()
    datasets: Dict[str, Dataset] = {}
    for view in active_views:
        view_csv = work_dir / f"{Path(views_path).stem}_{view}.csv"
        _write_openavff_csv(views, view_csv, view)
        datasets[view] = dataloader_module.VideoAudioEvalDataset(
            str(view_csv),
            config,
            num_frames=num_frames,
        )
    return AlignedViewsDataset(datasets)


@torch.inference_mode()
def _evaluate(model, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    labels: List[int] = []
    scores: List[float] = []
    losses: List[float] = []
    for batch in loader:
        audio = batch["clean_audio"].to(device, non_blocking=True)
        video = batch["clean_video"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(audio, video)
            loss = F.binary_cross_entropy_with_logits(logits, target)
        labels.extend(target[:, 0].long().cpu().tolist())
        scores.extend(logits[:, 0].float().cpu().tolist())
        losses.append(float(loss.cpu()))
    predictions = [int(score >= 0.0) for score in scores]
    return {
        "loss": float(np.mean(losses)),
        "auc": _rank_auc(labels, scores),
        "acc": float(np.mean([pred == label for pred, label in zip(predictions, labels)])),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    repo = Path(args.repo_root).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    dataloader_module = importlib.import_module("src.dataloader")
    model_module = importlib.import_module("src.models.video_cav_mae")

    checkpoint = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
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
        raise RuntimeError(f"OpenAVFF checkpoint coverage too low: {len(compatible)}/{len(model_state)}")
    model.load_state_dict(compatible, strict=False)
    model = model.to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = out_dir / "generated_csv"
    method_views = {
        "clean_ft": ("clean",),
        "targeted_aug": ("probe",),
        "control_only": ("control",),
        "cvap_r": ("clean", "probe", "control"),
    }
    train_dataset = _make_datasets(
        dataloader_module,
        args.train_views,
        generated / "train",
        num_frames,
        method_views[args.method],
    )
    val_dataset = _make_datasets(
        dataloader_module,
        args.val_views,
        generated / "validation",
        num_frames,
        ("clean",),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history_path = out_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "val_auc", "val_acc"]).writeheader()
    best_auc = -math.inf

    for epoch in range(args.epochs):
        model.train()
        losses: List[float] = []
        for step, batch in enumerate(train_loader):
            label = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
                if args.method == "cvap_r":
                    audio = torch.cat([
                        batch["clean_audio"],
                        batch["probe_audio"],
                        batch["control_audio"],
                    ], dim=0).to(device, non_blocking=True)
                    video = torch.cat([
                        batch["clean_video"],
                        batch["probe_video"],
                        batch["control_video"],
                    ], dim=0).to(device, non_blocking=True)
                    logits = model(audio, video)
                    clean_logits, probe_logits, control_logits = torch.chunk(
                        logits,
                        3,
                        dim=0,
                    )
                    clean_loss = F.binary_cross_entropy_with_logits(
                        clean_logits,
                        label,
                    )
                    probe_loss = F.binary_cross_entropy_with_logits(
                        probe_logits,
                        label,
                    )
                    control_loss = F.binary_cross_entropy_with_logits(
                        control_logits,
                        label,
                    )
                    consistency = F.binary_cross_entropy_with_logits(
                        control_logits,
                        torch.sigmoid(clean_logits.detach()),
                    )
                    loss = (
                        clean_loss
                        + args.lambda_probe * probe_loss
                        + args.lambda_control * control_loss
                        + args.lambda_consistency * consistency
                    )
                else:
                    view = {
                        "clean_ft": "clean",
                        "targeted_aug": "probe",
                        "control_only": "control",
                    }[args.method]
                    audio = batch[f"{view}_audio"].to(device, non_blocking=True)
                    video = batch[f"{view}_video"].to(device, non_blocking=True)
                    logits = model(audio, video)
                    loss = F.binary_cross_entropy_with_logits(logits, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            if step == 0 or (step + 1) % args.log_frequency == 0 or step + 1 == len(train_loader):
                print(
                    f"train {args.method} e{epoch} "
                    f"{step + 1}/{len(train_loader)} "
                    f"loss={np.mean(losses):.4f}",
                    flush=True,
                )

        metrics = _evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": metrics["loss"],
            "val_auc": metrics["auc"],
            "val_acc": metrics["acc"],
        }
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=list(row)).writerow(row)
        print(row, flush=True)
        payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "args": vars(args),
            "checkpoint_coverage": coverage,
            "num_frames": num_frames,
            "experiment_role": "avff_equal_budget_repair_comparison",
        }
        torch.save(payload, out_dir / "latest.pt")
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            torch.save(payload, out_dir / "best.pt")


if __name__ == "__main__":
    main()
