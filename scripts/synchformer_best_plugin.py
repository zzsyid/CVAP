"""Adapter for the dual-evidence Synchformer variant with identity and phoneme features."""

from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from profiling_mvp.metrics_extras import _write_video_temp


_DEFAULT_REPO = Path("third_party/Synchformer")
_DEFAULT_CKPT = Path("checkpoints/synchformer.pt")
_DEFAULT_IDENTITY_CACHE = Path("checkpoints/identity_cache.pt")
_DEFAULT_PHONEME_CACHE = Path("checkpoints/phoneme_cache.pt")
_DEFAULT_AVHUBERT_ROOT = _DEFAULT_REPO / "AVH-Align/av_hubert"
_DEFAULT_AVHUBERT_CKPT = _DEFAULT_AVHUBERT_ROOT / "avhubert/self_large_vox_433h.pt"


class Detector:
    name = "synchformer_best_alignv3_identity_phoneme"

    def __init__(self):
        self.repo_root = Path(
            os.environ.get("SYNCHFORMER_REPO", str(_DEFAULT_REPO))
        ).expanduser()
        self.ckpt_path = Path(
            os.environ.get("SYNCHFORMER_CKPT", str(_DEFAULT_CKPT))
        ).expanduser()
        self.identity_cache_path = _optional_path_env(
            "SYNCHFORMER_IDENTITY_CACHE",
            _DEFAULT_IDENTITY_CACHE,
        )
        self.phoneme_cache_path = _optional_path_env(
            "SYNCHFORMER_PHONEME_CACHE",
            _DEFAULT_PHONEME_CACHE,
        )
        self.device = _resolve_device(os.environ.get("SYNCHFORMER_DEVICE", "cuda:0"))
        self.use_amp = _env_flag(
            "SYNCHFORMER_USE_AMP", default=self.device.type == "cuda"
        )
        self.fps = float(os.environ.get("SYNCHFORMER_VIDEO_FPS", "25.0"))
        self.recompute_phoneme = _env_flag(
            "SYNCHFORMER_RECOMPUTE_PHONEME", default=True
        )
        self.avhubert_root = Path(
            os.environ.get("SYNCHFORMER_AVHUBERT_ROOT", str(_DEFAULT_AVHUBERT_ROOT))
        ).expanduser()
        self.avhubert_ckpt = Path(
            os.environ.get("SYNCHFORMER_AVHUBERT_CKPT", str(_DEFAULT_AVHUBERT_CKPT))
        ).expanduser()
        self.avhubert_device = _resolve_device(
            os.environ.get("SYNCHFORMER_AVHUBERT_DEVICE", str(self.device))
        )

        if not self.repo_root.is_dir():
            raise FileNotFoundError(f"Synchformer repo not found: {self.repo_root}")
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Synchformer checkpoint not found: {self.ckpt_path}")

        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))

        self.dual = _load_module(
            module_name="synchformer_best_dual_evidence_module",
            path=self.repo_root / "scripts/dual_evidence.py",
        )
        self.phoneme_precompute = _load_module(
            module_name="synchformer_best_precompute_phoneme_module",
            path=self.repo_root / "scripts/precompute_phoneme_sync_cache.py",
        )

        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.ckpt_args = dict(ckpt.get("args", {}))
        self.model_variant = str(
            self.ckpt_args.get("model_variant", "alignment_v3_identity_phoneme")
        ).strip().lower()

        self.model, self.preprocessor = self._build_model_and_preprocessor(ckpt)
        self.use_identity = bool(getattr(self.model, "uses_identity_sync", False))
        self.use_phoneme = bool(getattr(self.model, "uses_phoneme_sync", False))
        self.identity_lookup = self.dual.load_identity_embedding_cache(
            self.identity_cache_path
        )
        self.phoneme_lookup = self.dual.load_phoneme_sync_cache(
            self.phoneme_cache_path
        )
        self.phoneme_feat_dim = self._resolve_phoneme_feat_dim()
        self.avhubert_model = None
        self.avhubert_transform = None
        self._phoneme_runtime_lookup: Dict[Tuple[object, ...], Dict[str, object]] = {}
        if self.use_phoneme and self.recompute_phoneme:
            self._init_phoneme_extractor()

        self._last_signature: Optional[Tuple[object, ...]] = None
        self._last_outputs: Optional[Dict[str, float]] = None

    def predict_clip(self, clip) -> float:
        return float(self._infer_scalars(clip)["p_final"])

    def predict_clip_logit(self, clip) -> float:
        outputs = self._infer_scalars(clip)
        logit = outputs.get("p_final_logit")
        if logit is None:
            raise ValueError("Synchformer must expose the pre-sigmoid logit")
        return float(logit)

    def branch_scores(self, clip):
        outputs = self._infer_scalars(clip)
        branch_keys = [
            "p_art",
            "p_inc",
            "p_identity",
            "p_seg",
            "p_pho",
            "p_inc_local",
            "p_inc_global",
            "p_art_weighted",
            "p_inc_weighted",
            "p_identity_weighted",
            "scale_gate_w_seg",
            "scale_gate_w_pho",
        ]
        return {
            key: outputs[key]
            for key in branch_keys
            if key in outputs and outputs[key] is not None
        }

    def _build_model_and_preprocessor(self, ckpt):
        model = self.dual.build_dual_evidence_model(
            model_variant=self.model_variant,
            imagenet=bool(self.ckpt_args.get("imagenet", False)),
            freeze_visual=bool(self.ckpt_args.get("freeze_visual", False)),
            audio_dim=int(self.ckpt_args.get("audio_dim", 128)),
            proj_dim=int(self.ckpt_args.get("proj_dim", 256)),
            branch_hidden_dim=int(self.ckpt_args.get("branch_hidden_dim", 256)),
            inconsistency_topk_ratio=float(
                self.ckpt_args.get("inconsistency_topk_ratio", 0.5)
            ),
            inconsistency_min_topk=int(
                self.ckpt_args.get("inconsistency_min_topk", 1)
            ),
            use_global_inconsistency_head=bool(
                self.ckpt_args.get("use_global_inconsistency_head", False)
            ),
            alignment_temperature=float(
                self.ckpt_args.get("alignment_temperature", 0.07)
            ),
        ).to(self.device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        video_view_mode = str(self.ckpt_args.get("video_view_mode", "auto")).strip().lower()
        if video_view_mode == "auto":
            video_view_mode = self.dual.default_video_view_mode_for_variant(
                self.model_variant
            )
        preprocessor = self.dual.VideoAudioPreprocessor(
            num_frames=int(self.ckpt_args.get("num_frames", 8)),
            image_size=int(self.ckpt_args.get("image_size", 224)),
            clip_len_sec=float(self.ckpt_args.get("clip_len_sec", 6.0)),
            video_view_mode=video_view_mode,
            face_proxy_scale=float(self.ckpt_args.get("face_proxy_scale", 0.72)),
            face_proxy_center_x=float(self.ckpt_args.get("face_proxy_center_x", 0.50)),
            face_proxy_center_y=float(self.ckpt_args.get("face_proxy_center_y", 0.46)),
            face_proxy_ema=float(self.ckpt_args.get("face_proxy_ema", 0.80)),
            face_proxy_work_scale=float(
                self.ckpt_args.get("face_proxy_work_scale", 1.35)
            ),
        )
        return model, preprocessor

    def _infer_scalars(self, clip) -> Dict[str, float]:
        signature = self._clip_signature(clip)
        if signature == self._last_signature and self._last_outputs is not None:
            return self._last_outputs

        if clip.frames is None or clip.audio is None or clip.sample_rate is None:
            raise ValueError(
                "Synchformer detector requires both frames and audio."
            )

        temp_video = _write_video_temp(clip, fps=self.fps)
        if temp_video is None:
            raise RuntimeError("Failed to serialize clip into a temporary mp4.")

        try:
            video, audio = self.preprocessor.read_and_process(temp_video, train=False)
            video = video.unsqueeze(0).to(self.device)
            audio = audio.unsqueeze(0).to(self.device)
            model_kwargs = self._build_branch_kwargs(
                clip,
                temp_video=temp_video,
                signature=signature,
            )
            with torch.inference_mode():
                with _autocast_context(
                    self.device,
                    enabled=self.use_amp and self.device.type == "cuda",
                ):
                    outputs = self.model(video, audio, **model_kwargs)
            scalars = self._extract_scalars(outputs)
        finally:
            _safe_unlink(temp_video)

        self._last_signature = signature
        self._last_outputs = scalars
        return scalars

    def _build_branch_kwargs(
        self,
        clip,
        temp_video: str,
        signature: Tuple[object, ...],
    ) -> Dict[str, torch.Tensor]:
        kwargs: Dict[str, torch.Tensor] = {}
        cache_key = self._cache_key_for_clip(clip)

        if self.use_identity:
            entry = self.identity_lookup.get(cache_key, {}) if cache_key else {}
            audio_emb = entry.get("audio_emb", torch.zeros(192)).float()
            face_emb = entry.get("face_emb", torch.zeros(512)).float()
            valid = 1.0 if entry.get("audio_ok") and entry.get("face_ok") else 0.0
            kwargs.update(
                {
                    "identity_audio_emb": audio_emb.unsqueeze(0).to(self.device),
                    "identity_face_emb": face_emb.unsqueeze(0).to(self.device),
                    "identity_valid_mask": torch.tensor([valid], device=self.device),
                }
            )

        if self.use_phoneme:
            entry = self._phoneme_entry_for_clip(
                temp_video=temp_video,
                signature=signature,
                cache_key=cache_key,
            )
            feat = entry.get("feat", torch.zeros(self.phoneme_feat_dim)).float()
            valid = 1.0 if entry.get("valid") else 0.0
            kwargs.update(
                {
                    "avhubert_feat": feat.unsqueeze(0).to(self.device),
                    "avhubert_valid_mask": torch.tensor([valid], device=self.device),
                }
            )

        return kwargs

    def _resolve_phoneme_feat_dim(self) -> int:
        phoneme_head = getattr(self.model, "phoneme_head", None)
        in_dim = getattr(phoneme_head, "in_dim", None)
        if in_dim is not None:
            return int(in_dim)
        for entry in self.phoneme_lookup.values():
            feat = entry.get("feat") if isinstance(entry, dict) else None
            if torch.is_tensor(feat) and feat.numel() > 0:
                return int(feat.numel())
        return 1024

    def _init_phoneme_extractor(self) -> None:
        if not self.avhubert_root.is_dir():
            raise FileNotFoundError(
                f"AV-HuBERT root not found: {self.avhubert_root}"
            )
        if not self.avhubert_ckpt.is_file():
            raise FileNotFoundError(
                f"AV-HuBERT checkpoint not found: {self.avhubert_ckpt}"
            )
        _patch_numpy_legacy_aliases()
        model, task = self.phoneme_precompute._load_model(
            str(self.avhubert_ckpt),
            str(self.avhubert_root),
            self.avhubert_device,
        )
        self.avhubert_model = model
        self.avhubert_transform = self.phoneme_precompute._build_transform(task)

    def _phoneme_entry_for_clip(
        self,
        temp_video: str,
        signature: Tuple[object, ...],
        cache_key: str,
    ) -> Dict[str, object]:
        if self.recompute_phoneme:
            entry = self._phoneme_runtime_lookup.get(signature)
            if entry is None:
                entry = self._extract_phoneme_entry(temp_video)
                self._phoneme_runtime_lookup[signature] = entry
            return entry
        if cache_key:
            return self.phoneme_lookup.get(cache_key, {})
        return self.dual._phoneme_sync_cache_entry(
            None,
            feat_dim=self.phoneme_feat_dim,
        )

    def _extract_phoneme_entry(self, video_path: str) -> Dict[str, object]:
        if self.avhubert_model is None or self.avhubert_transform is None:
            return self.dual._phoneme_sync_cache_entry(
                None,
                feat_dim=self.phoneme_feat_dim,
            )
        wav_path = self.phoneme_precompute._extract_audio_to_wav(video_path)
        try:
            frames = self.phoneme_precompute._load_video_frames(video_path)
            frames = self.avhubert_transform(frames)
            video = (
                torch.as_tensor(frames, dtype=torch.float32)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(self.avhubert_device)
            )
            audio = self.phoneme_precompute._load_audio_tensor(wav_path).to(
                self.avhubert_device
            )
            min_len = min(int(video.shape[2]), int(audio.shape[-1]))
            if min_len <= 0:
                raise RuntimeError(f"No aligned AV-HuBERT frames for {video_path}")
            video = video[:, :, :min_len]
            audio = audio[:, :, :min_len]
            with torch.inference_mode():
                feat, _ = self.avhubert_model.extract_finetune(
                    {"video": video, "audio": audio},
                    None,
                    None,
                )
            feat = feat.squeeze(0).float().mean(dim=0).cpu()
            return self.dual._phoneme_sync_cache_entry(
                feat,
                feat_dim=self.phoneme_feat_dim,
            )
        except Exception as exc:
            print(
                f"[synchformer_best_plugin] phoneme recompute failed for {video_path}: {exc}",
                flush=True,
            )
            return self.dual._phoneme_sync_cache_entry(
                None,
                feat_dim=self.phoneme_feat_dim,
            )
        finally:
            _safe_unlink(wav_path)

    @staticmethod
    def _extract_scalars(outputs: Dict[str, torch.Tensor]) -> Dict[str, float]:
        p_final = _maybe_scalar(outputs, "p_final")
        p_final_logit = _maybe_scalar_any(
            outputs,
            [
                "p_final_logit",
                "final_logit",
                "fusion_logit",
                "fake_logit",
                "logit",
            ],
        )
        return {
            "p_art": _maybe_scalar(outputs, "artifact_prob"),
            "p_inc": _maybe_scalar(outputs, "inconsistency_prob"),
            "p_identity": _maybe_scalar(outputs, "identity_prob"),
            "p_seg": _maybe_scalar(outputs, "inconsistency_segment_prob"),
            "p_pho": _maybe_scalar(outputs, "inconsistency_phoneme_prob"),
            "p_inc_local": _maybe_scalar(outputs, "inconsistency_local_prob"),
            "p_inc_global": _maybe_scalar(outputs, "inconsistency_global_prob"),
            "p_art_weighted": _maybe_scalar(outputs, "p_art_weighted"),
            "p_inc_weighted": _maybe_scalar(outputs, "p_inc_weighted"),
            "p_identity_weighted": _maybe_scalar(outputs, "p_identity_weighted"),
            "scale_gate_w_seg": _maybe_matrix_scalar(
                outputs, "inconsistency_scale_gate_weights", 0
            ),
            "scale_gate_w_pho": _maybe_matrix_scalar(
                outputs, "inconsistency_scale_gate_weights", 1
            ),
            "p_final": p_final,
            "p_final_logit": p_final_logit,
        }

    @staticmethod
    def _clip_signature(clip) -> Tuple[object, ...]:
        frame_shape = tuple(clip.frames.shape) if clip.frames is not None else None
        audio_shape = tuple(clip.audio.shape) if clip.audio is not None else None
        path_value = ""
        if getattr(clip, "meta", None):
            path_value = str(clip.meta.get("path", ""))
        return (id(clip), clip.clip_id, frame_shape, audio_shape, path_value)

    @staticmethod
    def _cache_key_for_clip(clip) -> str:
        meta = getattr(clip, "meta", {}) or {}
        for key in ("path", "source_path", "original_path"):
            value = str(meta.get(key, "")).strip()
            if value:
                return value
        return ""


def _load_module(module_name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_device(device_text: str) -> torch.device:
    if str(device_text).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_text)


def _optional_path_env(name: str, default: Optional[Path]) -> Optional[Path]:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    if not value:
        return None
    return Path(value).expanduser()


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _maybe_scalar(outputs: Dict[str, torch.Tensor], key: str) -> Optional[float]:
    value = outputs.get(key)
    if value is None or not torch.is_tensor(value) or value.numel() == 0:
        return None
    return float(value.reshape(-1)[0].detach().cpu())


def _maybe_scalar_any(outputs: Dict[str, torch.Tensor], keys) -> Optional[float]:
    for key in keys:
        value = _maybe_scalar(outputs, key)
        if value is not None:
            return value
    return None


def _maybe_matrix_scalar(
    outputs: Dict[str, torch.Tensor], key: str, col: int
) -> Optional[float]:
    value = outputs.get(key)
    if value is None or not torch.is_tensor(value):
        return None
    if value.ndim < 2 or value.shape[1] <= col:
        return None
    return float(value[0, col].detach().cpu())


def _safe_unlink(path: str) -> None:
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _patch_numpy_legacy_aliases() -> None:
    alias_map = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
    }
    for name, value in alias_map.items():
        if not hasattr(np, name):
            setattr(np, name, value)


def _autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    try:
        return torch.amp.autocast(device_type="cuda", enabled=True)
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=True)
