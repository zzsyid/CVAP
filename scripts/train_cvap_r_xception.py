#!/usr/bin/env python3
"""Fine-tune the Xception baseline on aligned intervention views."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cvap_r_visual_utils import (
    Clip,
    fingerprint_suppression,
    gaussian_blur,
    jpeg,
    load_frames_from_dir,
    load_frames_from_video,
    random_gaussian_visual,
    random_perturbation,
    read_manifest,
)

DEFAULT_MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INIT_CKPT = Path('checkpoints/xception.pt')
METHODS = (
    'erm',
    'generic_aug',
    'targeted_aug',
    'control_only',
    'generic_aug_joint',
    'targeted_aug_joint',
    'control_only_joint',
    'cvap_r',
)


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Could not load {module_name} from {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def init_distributed() -> Tuple[bool, int, int, int]:
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = 'nccl'
        else:
            backend = 'gloo'
        dist.init_process_group(backend=backend)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def is_master(rank: int) -> bool:
    return rank == 0


def all_gather_list(values: List[Any]) -> List[Any]:
    if not dist.is_initialized():
        return values
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, values)
    out: List[Any] = []
    for chunk in gathered:
        out.extend(chunk)
    return out


def rank_auc(labels: List[int], scores: List[float]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    pos_rank_sum = sum(ranks[i] for i, y in enumerate(labels) if y == 1)
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def _clip_path(row: pd.Series) -> str:
    return str(row.get('path'))


def _read_frames(path: str, max_frames: int, frame_stride: int, image_size: Optional[int]) -> np.ndarray:
    if os.path.isdir(path):
        frames = load_frames_from_dir(path, max_frames=max_frames, stride=frame_stride, image_size=image_size)
    else:
        frames = load_frames_from_video(path, max_frames=max_frames, stride=frame_stride, image_size=image_size)
    if frames is None or len(frames) == 0:
        raise RuntimeError(f'Could not read frames from {path}')
    return frames


class CvapRXceptionDataset(Dataset):
    def __init__(
        self,
        manifest: str,
        preprocessor: Any,
        method: str,
        max_frames: int,
        frame_stride: int,
        image_size: Optional[int],
        seed: int,
        train: bool,
        fp_medium_cutoff: float,
        fp_medium_attenuation: float,
        fp_high_cutoff: float,
        fp_high_attenuation: float,
        control_noise_std: float,
        generic_jpeg_quality: int,
        generic_blur_sigma: float,
        generic_noise_std: float,
    ) -> None:
        self.df = read_manifest(manifest).reset_index(drop=True)
        self.preprocessor = preprocessor
        self.method = method
        self.max_frames = max_frames
        self.frame_stride = frame_stride
        self.image_size = image_size
        self.seed = seed
        self.train = train
        self.fp_medium = {'cutoff_ratio': fp_medium_cutoff, 'attenuation': fp_medium_attenuation}
        self.fp_high = {'cutoff_ratio': fp_high_cutoff, 'attenuation': fp_high_attenuation}
        self.control_noise_std = control_noise_std
        self.generic_jpeg_quality = generic_jpeg_quality
        self.generic_blur_sigma = generic_blur_sigma
        self.generic_noise_std = generic_noise_std

    def __len__(self) -> int:
        return len(self.df)

    def _to_tensor(self, frames: np.ndarray) -> torch.Tensor:
        video = torch.from_numpy(frames)
        if video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError(f'Expected THWC uint8 frames, got {tuple(video.shape)}')
        video = video.permute(0, 3, 1, 2).contiguous()
        return self.preprocessor.process_video(video)

    def _base_clip(self, row: pd.Series, frames: np.ndarray) -> Clip:
        return Clip(
            clip_id=str(row.get('clip_id', row.name)),
            frames=frames,
            audio=None,
            sample_rate=None,
            label=int(row.get('label')),
            meta={'path': _clip_path(row), 'sample_id': str(row.get('sample_id', _clip_path(row)))},
        )

    def _generic_aug(self, clip: Clip, rng: random.Random) -> Clip:
        choice = rng.choice(['clean', 'jpeg', 'blur', 'noise'])
        if choice == 'jpeg':
            return jpeg(clip, quality=self.generic_jpeg_quality)
        if choice == 'blur':
            return gaussian_blur(clip, sigma=self.generic_blur_sigma)
        if choice == 'noise':
            return random_perturbation(
                clip,
                visual_std_uint8=self.generic_noise_std,
                audio_std=0.0,
                modality='V',
                seed=self.seed + rng.randint(0, 10_000_000),
            )
        return clip

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        label = torch.tensor(float(row.get('label')), dtype=torch.float32)
        frames = _read_frames(_clip_path(row), self.max_frames, self.frame_stride, self.image_size)
        clip = self._base_clip(row, frames)
        rng = random.Random(self.seed + idx + (0 if self.train else 100_000_000))

        if not self.train or self.method == 'erm':
            return {'video': self._to_tensor(frames), 'label': label}

        if self.method == 'generic_aug':
            aug = self._generic_aug(clip, rng)
            return {'video': self._to_tensor(aug.frames), 'label': label}

        if self.method == 'generic_aug_joint':
            aug = self._generic_aug(clip, rng)
            return {
                'clean': self._to_tensor(frames),
                'augmented': self._to_tensor(aug.frames),
                'label': label,
            }

        if self.method == 'targeted_aug':
            use_high = rng.random() < 0.25
            aug = fingerprint_suppression(clip, **(self.fp_high if use_high else self.fp_medium))
            return {'video': self._to_tensor(aug.frames), 'label': label}

        if self.method == 'targeted_aug_joint':
            probe = fingerprint_suppression(clip, **self.fp_medium)
            probe_high = fingerprint_suppression(clip, **self.fp_high)
            return {
                'clean': self._to_tensor(frames),
                'probe': self._to_tensor(probe.frames),
                'probe_high': self._to_tensor(probe_high.frames),
                'label': label,
            }

        if self.method == 'control_only':
            aug = random_gaussian_visual(
                clip,
                noise_std=self.control_noise_std,
                seed=self.seed + idx,
            )
            return {'video': self._to_tensor(aug.frames), 'label': label}

        if self.method == 'control_only_joint':
            control = random_gaussian_visual(
                clip,
                noise_std=self.control_noise_std,
                seed=self.seed + idx,
            )
            return {
                'clean': self._to_tensor(frames),
                'control': self._to_tensor(control.frames),
                'label': label,
            }

        if self.method == 'cvap_r':
            probe = fingerprint_suppression(clip, **self.fp_medium)
            probe_high = fingerprint_suppression(clip, **self.fp_high)
            control = random_gaussian_visual(
                clip,
                noise_std=self.control_noise_std,
                seed=self.seed + idx,
            )
            return {
                'clean': self._to_tensor(frames),
                'probe': self._to_tensor(probe.frames),
                'probe_high': self._to_tensor(probe_high.frames),
                'control': self._to_tensor(control.frames),
                'label': label,
            }

        raise ValueError(f'Unknown method: {self.method}')


def _forward_model(model: torch.nn.Module, video: torch.Tensor) -> torch.Tensor:
    return model(video)


def _label_aware_margin_loss(
    clean_logits: torch.Tensor,
    view_logits: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Penalize intervention views that move confidence away from the label."""
    direction = labels.mul(2.0).sub(1.0)
    signed_delta = direction * (view_logits - clean_logits.detach())
    return F.relu(float(margin) - signed_delta).mean()


def _train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    method: str,
    use_amp: bool,
    args: argparse.Namespace,
    epoch: int,
    rank: int,
    world_size: int,
) -> Dict[str, float]:
    model.train(True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    losses: List[float] = []
    labels: List[int] = []
    scores: List[float] = []
    start = time.time()

    for step, batch in enumerate(loader):
        label = batch['label'].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            if method == 'generic_aug_joint':
                clean = batch['clean'].to(device, non_blocking=True)
                augmented = batch['augmented'].to(device, non_blocking=True)
                clean_logits, augmented_logits = torch.chunk(
                    _forward_model(model, torch.cat([clean, augmented], dim=0)),
                    2,
                    dim=0,
                )
                loss = (
                    F.binary_cross_entropy_with_logits(clean_logits, label)
                    + F.binary_cross_entropy_with_logits(augmented_logits, label)
                )
                logits_for_metrics = clean_logits
            elif method == 'targeted_aug_joint':
                clean = batch['clean'].to(device, non_blocking=True)
                probe = batch['probe'].to(device, non_blocking=True)
                probe_high = batch['probe_high'].to(device, non_blocking=True)
                clean_logits, probe_logits, probe_high_logits = torch.chunk(
                    _forward_model(
                        model,
                        torch.cat([clean, probe, probe_high], dim=0),
                    ),
                    3,
                    dim=0,
                )
                loss = (
                    F.binary_cross_entropy_with_logits(clean_logits, label)
                    + args.lambda_probe
                    * F.binary_cross_entropy_with_logits(probe_logits, label)
                    + args.lambda_high
                    * F.binary_cross_entropy_with_logits(probe_high_logits, label)
                )
                logits_for_metrics = clean_logits
            elif method == 'control_only_joint':
                clean = batch['clean'].to(device, non_blocking=True)
                control = batch['control'].to(device, non_blocking=True)
                clean_logits, control_logits = torch.chunk(
                    _forward_model(model, torch.cat([clean, control], dim=0)),
                    2,
                    dim=0,
                )
                loss = (
                    F.binary_cross_entropy_with_logits(clean_logits, label)
                    + args.lambda_control
                    * F.binary_cross_entropy_with_logits(control_logits, label)
                )
                logits_for_metrics = clean_logits
            elif method == 'cvap_r':
                clean = batch['clean'].to(device, non_blocking=True)
                probe = batch['probe'].to(device, non_blocking=True)
                probe_high = batch['probe_high'].to(device, non_blocking=True)
                control = batch['control'].to(device, non_blocking=True)
                # BatchNorm updates running stats in-place during train mode. A
                # single concatenated forward avoids version-counter errors from
                # multiple forwards before one backward pass.
                stacked = torch.cat([clean, probe, probe_high, control], dim=0)
                stacked_logits = _forward_model(model, stacked)
                clean_logits, probe_logits, probe_high_logits, control_logits = torch.chunk(stacked_logits, 4, dim=0)
                clean_loss = F.binary_cross_entropy_with_logits(clean_logits, label)
                probe_loss = F.binary_cross_entropy_with_logits(probe_logits, label)
                high_loss = F.binary_cross_entropy_with_logits(probe_high_logits, label)
                control_loss = F.binary_cross_entropy_with_logits(control_logits, label)
                clean_prob = torch.sigmoid(clean_logits.detach())
                consistency_loss = F.binary_cross_entropy_with_logits(control_logits, clean_prob)
                probe_consistency_loss = (
                    F.binary_cross_entropy_with_logits(probe_logits, clean_prob)
                    + args.lambda_high
                    * F.binary_cross_entropy_with_logits(
                        probe_high_logits,
                        clean_prob,
                    )
                )
                pair_margin_loss = (
                    _label_aware_margin_loss(
                        clean_logits,
                        probe_logits,
                        label,
                        args.pair_margin,
                    )
                    + args.lambda_high
                    * _label_aware_margin_loss(
                        clean_logits,
                        probe_high_logits,
                        label,
                        args.pair_margin,
                    )
                )
                loss = (
                    clean_loss
                    + args.lambda_probe * probe_loss
                    + args.lambda_high * high_loss
                    + args.lambda_control * control_loss
                    + args.lambda_consistency * consistency_loss
                    + args.lambda_probe_consistency * probe_consistency_loss
                    + args.lambda_pair_margin * pair_margin_loss
                )
                logits_for_metrics = clean_logits
            else:
                video = batch['video'].to(device, non_blocking=True)
                logits = _forward_model(model, video)
                loss = F.binary_cross_entropy_with_logits(logits, label)
                logits_for_metrics = logits
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        labels.extend(label.detach().cpu().long().tolist())
        scores.extend(logits_for_metrics.detach().float().cpu().tolist())

        if is_master(rank) and (step == 0 or (step + 1) % args.log_frequency == 0 or (step + 1) == len(loader)):
            seen = min(len(loader.dataset), (step + 1) * int(label.shape[0]) * world_size)
            dt = time.time() - start
            print(f'train {method} e{epoch} [{seen}/{len(loader.dataset)}] loss={sum(losses)/len(losses):.4f} elapsed={dt:.1f}s')

    labels = [int(x) for x in all_gather_list(labels)]
    scores = [float(x) for x in all_gather_list(scores)]
    auc = rank_auc(labels, scores)
    pred = [int(s >= 0.0) for s in scores]
    acc = float(np.mean([p == y for p, y in zip(pred, labels)])) if labels else float('nan')
    return {'loss': float(np.mean(losses)) if losses else float('nan'), 'auc': auc, 'acc': acc}


@torch.inference_mode()
def _eval_clean(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    rank: int,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    labels: List[int] = []
    scores: List[float] = []
    for batch in loader:
        video = batch['video'].to(device, non_blocking=True)
        label = batch['label'].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = _forward_model(model, video)
            loss = F.binary_cross_entropy_with_logits(logits, label)
        losses.append(float(loss.detach().cpu()))
        labels.extend(label.detach().cpu().long().tolist())
        scores.extend(logits.detach().float().cpu().tolist())
    labels = [int(x) for x in all_gather_list(labels)]
    scores = [float(x) for x in all_gather_list(scores)]
    auc = rank_auc(labels, scores)
    pred = [int(s >= 0.0) for s in scores]
    acc = float(np.mean([p == y for p, y in zip(pred, labels)])) if labels else float('nan')
    metrics = {'loss': float(np.mean(losses)) if losses else float('nan'), 'auc': auc, 'acc': acc}
    if is_master(rank):
        print(f'valid clean e{epoch} loss={metrics["loss"]:.4f} auc={metrics["auc"]:.4f} acc={metrics["acc"]:.4f}')
    return metrics


def _save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, metrics: Dict[str, float], args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_to_save = model.module if hasattr(model, 'module') else model
    saved_args = vars(args).copy()
    # Keep plugin-compatible keys prominent.
    saved_args.update({
        'num_frames': args.num_frames,
        'image_size': args.model_image_size,
        'clip_len_sec': args.clip_len_sec,
        'model_name': args.model_name,
        'drop_rate': args.drop_rate,
        'freeze_backbone': args.freeze_backbone,
        'cvap_r_method': args.method,
    })
    torch.save({
        'model': model_to_save.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'metrics': metrics,
        'args': saved_args,
    }, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--train-manifest', required=True)
    p.add_argument('--val-manifest', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--model-root', default=str(DEFAULT_MODEL_ROOT))
    p.add_argument('--init-ckpt', default=str(DEFAULT_INIT_CKPT))
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=6)
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--num-frames', type=int, default=12)
    p.add_argument('--max-frames', type=int, default=32)
    p.add_argument('--frame-stride', type=int, default=1)
    p.add_argument('--read-image-size', type=int, default=None)
    p.add_argument('--model-image-size', type=int, default=299)
    p.add_argument('--clip-len-sec', type=float, default=4.0)
    p.add_argument('--model-name', default='legacy_xception')
    p.add_argument('--drop-rate', type=float, default=0.2)
    p.add_argument('--freeze-backbone', action='store_true')
    p.add_argument('--no-init-ckpt', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--log-frequency', type=int, default=20)
    p.add_argument('--lambda-probe', type=float, default=1.0)
    p.add_argument('--lambda-control', type=float, default=0.5)
    p.add_argument('--lambda-consistency', type=float, default=0.5)
    p.add_argument('--lambda-probe-consistency', type=float, default=0.25)
    p.add_argument('--lambda-pair-margin', type=float, default=0.125)
    p.add_argument('--pair-margin', type=float, default=0.0)
    p.add_argument('--lambda-high', type=float, default=0.25)
    p.add_argument('--fp-medium-cutoff', type=float, default=0.34)
    p.add_argument('--fp-medium-attenuation', type=float, default=0.06)
    p.add_argument('--fp-high-cutoff', type=float, default=0.42)
    p.add_argument('--fp-high-attenuation', type=float, default=0.03)
    p.add_argument('--control-noise-std', type=float, default=1.0)
    p.add_argument('--generic-jpeg-quality', type=int, default=60)
    p.add_argument('--generic-blur-sigma', type=float, default=1.0)
    p.add_argument('--generic-noise-std', type=float, default=6.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    is_distributed, rank, world_size, local_rank = init_distributed()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    xception_mod = _load_module(
        'cvap_r_xception_module',
        Path(args.model_root) / 'scripts/xception_model.py',
    )
    preprocessor = xception_mod.VideoPreprocessor(
        num_frames=args.num_frames,
        image_size=args.model_image_size,
        clip_len_sec=args.clip_len_sec,
    )

    train_ds = CvapRXceptionDataset(
        args.train_manifest,
        preprocessor,
        args.method,
        args.max_frames,
        args.frame_stride,
        args.read_image_size,
        args.seed,
        True,
        args.fp_medium_cutoff,
        args.fp_medium_attenuation,
        args.fp_high_cutoff,
        args.fp_high_attenuation,
        args.control_noise_std,
        args.generic_jpeg_quality,
        args.generic_blur_sigma,
        args.generic_noise_std,
    )
    val_ds = CvapRXceptionDataset(
        args.val_manifest,
        preprocessor,
        'erm',
        args.max_frames,
        args.frame_stride,
        args.read_image_size,
        args.seed,
        False,
        args.fp_medium_cutoff,
        args.fp_medium_attenuation,
        args.fp_high_cutoff,
        args.fp_high_attenuation,
        args.control_noise_std,
        args.generic_jpeg_quality,
        args.generic_blur_sigma,
        args.generic_noise_std,
    )

    train_sampler = DistributedSampler(train_ds, shuffle=True) if is_distributed else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if is_distributed else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if torch.cuda.is_available():
        device = torch.device(f'cuda:{local_rank}' if is_distributed else args.device)
    else:
        device = torch.device('cpu')

    model = xception_mod.XceptionVideoBaseline(
        model_name=args.model_name,
        pretrained=False,
        drop_rate=args.drop_rate,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    if not args.no_init_ckpt and args.init_ckpt:
        ckpt_path = Path(args.init_ckpt)
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            state = ckpt.get('model', ckpt)
            missing, unexpected = model.load_state_dict(state, strict=False)
            if is_master(rank):
                print({'loaded_init_ckpt': str(ckpt_path), 'missing': missing, 'unexpected': unexpected})
        else:
            raise FileNotFoundError(f"Missing initialization checkpoint: {ckpt_path}")

    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == 'cuda' else None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = device.type == 'cuda'
    out_dir = Path(args.out_dir)
    if is_master(rank):
        out_dir.mkdir(parents=True, exist_ok=True)
        print({
            'method': args.method,
            'world_size': world_size,
            'train_samples': len(train_ds),
            'val_samples': len(val_ds),
            'batch_size_per_gpu': args.batch_size,
            'global_batch_size': args.batch_size * world_size,
            'device': str(device),
        })
    if is_distributed:
        dist.barrier()

    history_path = out_dir / 'history.csv'
    best_auc = -math.inf
    if is_master(rank):
        with history_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_auc', 'train_acc', 'val_loss', 'val_auc', 'val_acc'])
            writer.writeheader()

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = _train_epoch(model, train_loader, optimizer, device, args.method, use_amp, args, epoch, rank, world_size)
        val_metrics = _eval_clean(model, val_loader, device, use_amp, epoch, rank)
        if is_master(rank):
            row = {
                'epoch': epoch,
                'train_loss': train_metrics['loss'],
                'train_auc': train_metrics['auc'],
                'train_acc': train_metrics['acc'],
                'val_loss': val_metrics['loss'],
                'val_auc': val_metrics['auc'],
                'val_acc': val_metrics['acc'],
            }
            with history_path.open('a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writerow(row)
            print(row)
            _save_checkpoint(out_dir / 'latest.pt', model, optimizer, epoch, val_metrics, args)
            if val_metrics['auc'] > best_auc:
                best_auc = val_metrics['auc']
                _save_checkpoint(out_dir / 'best.pt', model, optimizer, epoch, val_metrics, args)
        if is_distributed:
            dist.barrier()

    if is_distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
