#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--repo-root', required=True)
    p.add_argument('--fusion-ckpt', required=True)
    p.add_argument('--avhubert-ckpt', required=True)
    p.add_argument('--ffmpeg', required=True)
    p.add_argument('--ffprobe', default='')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out-json', required=True)
    return p.parse_args()


def _quiet_logs() -> None:
    warnings.filterwarnings('ignore', category=FutureWarning)
    logging.basicConfig(level=logging.ERROR)
    for name in ['numba', 'fairseq', 'hubert_pretraining', 'hubert', 'skvideo']:
        logging.getLogger(name).setLevel(logging.ERROR)
    os.environ.setdefault('NUMBA_LOG_LEVEL', 'WARNING')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-float(x))))


def _patch_numpy() -> None:
    np.float = np.float64  # type: ignore[attr-defined]
    np.int = np.int_  # type: ignore[attr-defined]


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / 'av_hubert' / 'fairseq'))
    sys.path.insert(0, str(repo_root / 'av_hubert'))
    sys.path.insert(0, str(repo_root / 'av_hubert' / 'avhubert'))


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_preprocess(dp, am, repo_root: Path, ffmpeg_path: str, ffprobe_path: str) -> None:
    dp.FACE_PREDICTOR_PATH = str(repo_root / 'content' / 'data' / 'misc' / 'shape_predictor_68_face_landmarks.dat')
    dp.MEAN_FACE_PATH = str(repo_root / 'content' / 'data' / 'misc' / '20words_mean_face.npy')

    orig_run = dp.subprocess.run

    def patched_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd:
            cmd = list(cmd)
            if cmd[0] == '/usr/bin/ffmpeg':
                cmd[0] = ffmpeg_path
            elif cmd[0] == '/usr/bin/ffprobe' and ffprobe_path:
                cmd[0] = ffprobe_path
        return orig_run(cmd, *args, **kwargs)

    dp.subprocess.run = patched_run
    orig_write = am.write_video_ffmpeg
    dp.write_video_ffmpeg = lambda rois, roi_path, _ignored: orig_write(rois, roi_path, ffmpeg_path)


def _normalize_feat(x: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(x).float().cuda()
    denom = torch.linalg.norm(t, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)
    return t / denom


def _score_logit(fusion_model, visual: np.ndarray, audio: np.ndarray) -> float:
    vt = _normalize_feat(visual)
    at = _normalize_feat(audio)
    with torch.inference_mode():
        out = fusion_model(vt, at)
        score = torch.logsumexp(-out, dim=0).detach().cpu().squeeze().item()
    return float(score)


def _sync_fake_score(visual: np.ndarray, audio: np.ndarray) -> float:
    v = torch.from_numpy(visual).float()
    a = torch.from_numpy(audio).float()
    v = v / torch.linalg.norm(v, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)
    a = a / torch.linalg.norm(a, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)
    min_len = min(v.shape[0], a.shape[0])
    cos = torch.sum(v[:min_len] * a[:min_len], dim=-1).mean().item()
    aligned = max(-1.0, min(1.0, float(cos)))
    return float(1.0 - ((aligned + 1.0) * 0.5))


def _alignment_cos(visual: np.ndarray, audio: np.ndarray) -> float:
    v = torch.from_numpy(visual).float()
    a = torch.from_numpy(audio).float()
    v = v / torch.linalg.norm(v, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)
    a = a / torch.linalg.norm(a, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)
    min_len = min(v.shape[0], a.shape[0])
    if min_len <= 0:
        return 0.0
    return float(torch.sum(v[:min_len] * a[:min_len], dim=-1).mean().item())


def main() -> None:
    args = parse_args()
    _quiet_logs()
    _patch_numpy()
    repo_root = Path(args.repo_root).resolve()
    _setup_imports(repo_root)

    from avhubert import deepfake_preprocess as dp
    from avhubert import deepfake_feature_extraction as dfe
    import preparation.align_mouth as am
    model_mod = _load_module('avh_runtime_model', repo_root / 'model.py')
    FusionModel = model_mod.FusionModel

    _patch_preprocess(dp, am, repo_root, args.ffmpeg, args.ffprobe)

    with tempfile.TemporaryDirectory(prefix='avh_runtime_') as td:
        base = os.path.join(td, 'clip')
        ok = dp.preprocess_video(args.video, base, dp.FACE_PREDICTOR_PATH, dp.MEAN_FACE_PATH)
        if not ok:
            raise RuntimeError(f'AVH preprocess failed for {args.video}')

        model, task = dfe.load_model(str(Path(args.avhubert_ckpt).resolve()))
        transform = dfe.load_transforms(task)
        feat_audio, feat_visual, feat_mm = dfe.extract_features(
            model,
            base + '_roi.mp4',
            base + '.wav',
            transform,
            trimmed=False,
        )

        fusion = FusionModel().cuda().eval()
        ckpt = torch.load(str(Path(args.fusion_ckpt).resolve()), map_location='cpu', weights_only=False)
        fusion.load_state_dict(ckpt['state_dict'])

        zeros_audio = np.zeros_like(feat_audio)
        zeros_visual = np.zeros_like(feat_visual)

        fusion_logit = _score_logit(fusion, feat_visual, feat_audio)
        visual_logit = _score_logit(fusion, feat_visual, zeros_audio)
        audio_logit = _score_logit(fusion, zeros_visual, feat_audio)
        sync_fake = _sync_fake_score(feat_visual, feat_audio)
        alignment_cos = _alignment_cos(feat_visual, feat_audio)

        payload = {
            'score': _sigmoid(fusion_logit),
            'logit': fusion_logit,
            'branches': {
                'fusion': _sigmoid(fusion_logit),
                'visual': _sigmoid(visual_logit),
                'audio': _sigmoid(audio_logit),
                'sync': sync_fake,
                'fusion_logit': fusion_logit,
                'visual_logit': visual_logit,
                'audio_logit': audio_logit,
                'alignment_cos': alignment_cos,
                'sync_fake_prob': sync_fake,
            },
            'feature_shapes': {
                'audio': list(feat_audio.shape),
                'visual': list(feat_visual.shape),
                'multimodal': list(feat_mm.shape),
            },
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding='utf-8')


if __name__ == '__main__':
    main()
