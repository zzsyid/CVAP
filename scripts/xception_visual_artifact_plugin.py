"""Score clips with the visual Xception checkpoint."""

from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch



_DEFAULT_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_CKPT = Path("checkpoints/xception.pt")


class Detector:
    name = "xception_visual_artifact_heavy"

    def __init__(self):
        self.repo_root = Path(
            os.environ.get("ARTIFACT_DETECTOR_REPO", str(_DEFAULT_REPO))
        ).expanduser()
        self.checkpoint_path = Path(
            os.environ.get("ARTIFACT_DETECTOR_CKPT", str(_DEFAULT_CKPT))
        ).expanduser()
        self.device = _resolve_device(
            os.environ.get("ARTIFACT_DETECTOR_DEVICE", "cuda:0")
        )
        self.use_amp = _env_flag(
            "ARTIFACT_DETECTOR_USE_AMP", default=False
        )

        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f"Artifact detector repo not found: {self.repo_root}"
            )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Artifact detector checkpoint not found: {self.checkpoint_path}"
            )

        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))

        self.xception_mod = _load_module(
            "xception_visual_baseline_module",
            self.repo_root / "scripts/xception_model.py",
        )

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.ckpt_args = dict(ckpt.get("args", {}))
        self.model = self._load_model(ckpt)
        self.preprocessor = self.xception_mod.VideoPreprocessor(
            num_frames=int(self.ckpt_args.get("num_frames", 12)),
            image_size=int(self.ckpt_args.get("image_size", 299)),
            clip_len_sec=float(self.ckpt_args.get("clip_len_sec", 4.0)),
        )

    def predict_clip(self, clip) -> float:
        inputs = self._prepare_inputs(clip)
        score = float(self._predict_impl(inputs)["score"])
        if not np.isfinite(score):
            raise ValueError(f"Detector returned non-finite score: {score}")
        if score < 0.0 or score > 1.0:
            raise ValueError(f"Detector score must be in [0, 1], got {score}")
        return score

    def predict_clip_logit(self, clip) -> float:
        inputs = self._prepare_inputs(clip)
        logit = float(self._predict_impl(inputs)["logit"])
        if not np.isfinite(logit):
            raise ValueError(f"Detector returned non-finite logit: {logit}")
        return logit

    def branch_scores(self, clip) -> Optional[Dict[str, float]]:
        inputs = self._prepare_inputs(clip)
        score = float(self._artifact_branch_impl(inputs))
        return {"artifact": score}

    def _prepare_inputs(self, clip) -> Dict[str, object]:
        if clip.frames is None:
            raise ValueError("Xception artifact-heavy detector requires frames.")
        return {
            "clip_id": clip.clip_id,
            "frames": clip.frames,
            "audio": clip.audio,
            "sample_rate": clip.sample_rate,
            "label": clip.label,
            "meta": dict(clip.meta),
        }

    def _load_model(self, ckpt):
        model = self.xception_mod.XceptionVideoBaseline(
            model_name=str(self.ckpt_args.get("model_name", "legacy_xception")),
            pretrained=False,
            drop_rate=float(self.ckpt_args.get("drop_rate", 0.2)),
            freeze_backbone=bool(self.ckpt_args.get("freeze_backbone", False)),
        ).to(self.device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        return model

    def _predict_impl(self, inputs: Dict[str, object]) -> Dict[str, float]:
        video = self._clip_frames_to_model_input(inputs["frames"])
        with torch.inference_mode():
            with _autocast_context(
                self.device,
                enabled=self.use_amp and self.device.type == "cuda",
            ):
                logit = self.model(video)[0]
            # Keep AMP for the model, but avoid FP16 sigmoid saturation.
            score = torch.sigmoid(logit.float()).item()
        return {
            "score": float(score),
            "logit": float(logit.item()),
        }

    def _artifact_branch_impl(self, inputs: Dict[str, object]) -> float:
        return float(self._predict_impl(inputs)["score"])

    def _clip_frames_to_model_input(self, frames: np.ndarray) -> torch.Tensor:
        video = torch.from_numpy(frames)
        if video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError(
                f"Expected frames with shape [T, H, W, 3], got {tuple(video.shape)}"
            )
        video = video.permute(0, 3, 1, 2).contiguous()
        processed = self.preprocessor.process_video(video)
        return processed.unsqueeze(0).to(self.device, non_blocking=True)


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_device(value: str) -> torch.device:
    requested = str(value or "cpu").strip()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)
