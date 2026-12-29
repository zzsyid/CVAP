#!/usr/bin/env python3
"""Runtime helper for OpenAVFF single-clip inference.

This helper runs inside the OpenAVFF-compatible conda environment so the main
profiling plugin can stay lightweight and avoid modifying the external repo.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import tempfile
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--repo-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-frames", type=int, default=0)
    p.add_argument("--out-json", required=True)
    return p.parse_args()


def _infer_num_frames(ckpt: dict) -> int:
    for key in ("module.a2v.mlp.linear.weight", "a2v.mlp.linear.weight"):
        tensor = ckpt.get(key)
        if tensor is not None:
            audio_dim = int(tensor.shape[1])
            if audio_dim % 32 == 0:
                return audio_dim // 32
    return 16


def _resolve_runtime_device(device_arg: str) -> str:
    device_arg = str(device_arg)
    if not device_arg.startswith("cuda"):
        return device_arg
    if not torch.cuda.is_available():
        return "cpu"
    visible = torch.cuda.device_count()
    if visible <= 0:
        return "cpu"
    if ":" not in device_arg:
        return "cuda"
    try:
        idx = int(device_arg.split(":", 1)[1])
    except Exception:
        return "cuda:0"
    if idx < visible:
        return device_arg
    return "cuda:0"


def _normalize_checkpoint_state(checkpoint: object) -> dict:
    if not isinstance(checkpoint, dict):
        raise TypeError(f"OpenAVFF checkpoint must be a mapping, got {type(checkpoint).__name__}")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("OpenAVFF checkpoint model payload must be a mapping")
    normalized = {}
    for key, value in state.items():
        clean_key = key[7:] if str(key).startswith("module.") else str(key)
        normalized[clean_key] = value
    return normalized


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()

    import sys
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    dataloader = importlib.import_module("src.dataloader")
    video_cav_mae = importlib.import_module("src.models.video_cav_mae")

    ckpt = torch.load(str(Path(args.checkpoint).resolve()), map_location="cpu", weights_only=False)
    checkpoint_state = _normalize_checkpoint_state(ckpt)
    num_frames = args.num_frames if args.num_frames > 0 else _infer_num_frames(checkpoint_state)

    runtime_device = _resolve_runtime_device(args.device)
    device = torch.device(runtime_device)

    with tempfile.TemporaryDirectory(prefix="openavff_runtime_") as td:
        csv_path = Path(td) / "single.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_name", "label"])
            writer.writerow([str(Path(args.video).resolve()), 1])

        dataset_mean = -5.081
        dataset_std = 4.4849
        target_length = 1024
        audio_conf = {
            "num_mel_bins": 128,
            "target_length": target_length,
            "freqm": 0,
            "timem": 0,
            "mixup": 0,
            "mode": "eval",
            "mean": dataset_mean,
            "std": dataset_std,
            "noise": False,
            "im_res": 224,
        }
        dataset = dataloader.VideoAudioEvalDataset(
            csv_file=str(csv_path),
            audio_conf=audio_conf,
            num_frames=num_frames,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

        model = video_cav_mae.VideoCAVMAEFT(n_frames=num_frames)
        model_state = model.state_dict()
        filtered = {}
        for key, value in checkpoint_state.items():
            if key in model_state and tuple(model_state[key].shape) == tuple(value.shape):
                filtered[key] = value
        coverage = len(filtered) / max(1, len(model_state))
        if coverage < 0.95:
            raise RuntimeError(
                f"OpenAVFF checkpoint coverage is too low: {len(filtered)}/{len(model_state)} "
                f"({coverage:.1%})"
            )
        model.load_state_dict(filtered, strict=False)
        model = model.to(device).eval()

        with torch.inference_mode():
            batch = next(iter(loader))
            a_input, v_input, labels, video_names = batch
            a_input = a_input.to(device)
            v_input = v_input.to(device)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    output = model(a_input, v_input)
            else:
                output = model(a_input, v_input)

            output_vec = output.detach().cpu().reshape(-1)
            prob_vec = torch.sigmoid(output.detach()).cpu().reshape(-1)
            if output_vec.numel() == 0:
                raise RuntimeError("OpenAVFF returned an empty output tensor.")

            # Match the official OpenAVFF eval.py behavior, which stores
            # sigmoid(audio_output)[0] as the prediction value.
            logit = float(output_vec[0].item())
            score = float(prob_vec[0].item())
            branches = {
                "fusion": score,
                "fusion_logit": logit,
            }
            if output_vec.numel() > 1:
                for idx in range(output_vec.numel()):
                    branches[f"fusion_logit_c{idx}"] = float(output_vec[idx].item())
                    branches[f"fusion_prob_c{idx}"] = float(prob_vec[idx].item())

        payload = {
            "score": score,
            "logit": logit,
            "branches": branches,
            "num_frames": int(num_frames),
            "video_name": str(Path(args.video).resolve()),
            "checkpoint_loaded_keys": int(len(filtered)),
            "checkpoint_model_keys": int(len(model_state)),
            "checkpoint_coverage": float(coverage),
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
