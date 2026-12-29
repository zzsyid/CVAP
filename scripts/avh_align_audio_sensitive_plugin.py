"""Runtime-wrapped AVH-Align / AV-HuBERT-style audio-sensitive detector.

This plugin avoids modifying the external AVH-Align repo by:
  1. serializing the profiling clip to a temporary mp4
  2. invoking a helper script inside the working `AVH` conda environment
  3. reading back score/logit/branch scalars as JSON

It is slower than the Synchformer and Xception plugins because AVH-Align does
mouth cropping + AV-HuBERT feature extraction per clip.

The runtime helper can optionally expose intermediate branch-style readings,
which lets runner_v2 produce `erint_delta_*` columns without modifying the
external AVH repo. These are not guaranteed to match the original paper's exact
internal heads, but they are useful for debugging whether a probe hit:
  - audio-only evidence
  - visual-only evidence
  - cross-modal alignment
"""

from __future__ import annotations

import json
import shutil
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from profiling_mvp.metrics_extras import _write_video_temp

_DEFAULT_REPO = Path('third_party/AVH-Align')
_DEFAULT_CKPT = _DEFAULT_REPO / 'checkpoints/AVH-Align_AV1M.pt'
_DEFAULT_AVHUBERT_CKPT = _DEFAULT_REPO / 'av_hubert/avhubert/self_large_vox_433h.pt'
_DEFAULT_RUNTIME_ENV = 'AVH'
_DEFAULT_FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
_DEFAULT_FFPROBE = shutil.which("ffprobe") or "ffprobe"
_DEFAULT_HELPER = Path(__file__).resolve().parent / 'avh_align_runtime_infer.py'


class Detector:
    name = 'avh_align_audio_sensitive'

    def __init__(self):
        self.repo_root = Path(os.environ.get('AVH_DETECTOR_REPO', str(_DEFAULT_REPO))).expanduser().resolve()
        self.checkpoint_path = Path(os.environ.get('AVH_DETECTOR_CKPT', str(_DEFAULT_CKPT))).expanduser().resolve()
        self.avhubert_ckpt = Path(os.environ.get('AVH_AVHUBERT_CKPT', str(_DEFAULT_AVHUBERT_CKPT))).expanduser().resolve()
        self.runtime_env = os.environ.get('AVH_RUNTIME_ENV', _DEFAULT_RUNTIME_ENV)
        self.device = os.environ.get('AVH_DETECTOR_DEVICE', 'cuda:0')
        self.enable_branches = os.environ.get('AVH_ENABLE_BRANCHES', '1') != '0'
        self.helper_path = Path(os.environ.get('AVH_RUNTIME_HELPER', str(_DEFAULT_HELPER))).expanduser().resolve()
        self.ffmpeg_path = os.environ.get('AVH_FFMPEG_PATH', _DEFAULT_FFMPEG)
        self.ffprobe_path = os.environ.get('AVH_FFPROBE_PATH', _DEFAULT_FFPROBE)
        self.timeout_sec = int(os.environ.get('AVH_RUNTIME_TIMEOUT_SEC', '1800'))
        self._last_signature: Optional[tuple] = None
        self._last_outputs: Optional[Dict[str, object]] = None

        if not self.repo_root.is_dir():
            raise FileNotFoundError(f'AVH repo not found: {self.repo_root}')
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'AVH checkpoint not found: {self.checkpoint_path}')
        if not self.avhubert_ckpt.is_file():
            raise FileNotFoundError(f'AVH AV-HuBERT checkpoint not found: {self.avhubert_ckpt}')
        if not self.helper_path.is_file():
            raise FileNotFoundError(f'AVH runtime helper not found: {self.helper_path}')
        if not Path(self.ffmpeg_path).is_file():
            raise FileNotFoundError(f'AVH ffmpeg not found: {self.ffmpeg_path}')

    def predict_clip(self, clip) -> float:
        outputs = self._infer_outputs(clip)
        score = float(outputs['score'])
        if not np.isfinite(score):
            raise ValueError(f'Detector returned a non-finite score: {score}')
        if score < 0.0 or score > 1.0:
            raise ValueError(f'Detector score must be in [0, 1], got {score}')
        return score

    def predict_clip_logit(self, clip) -> float:
        outputs = self._infer_outputs(clip)
        logit = outputs.get('logit')
        if logit is None:
            raise ValueError("AVH-Align did not return a pre-sigmoid logit")
        logit = float(logit)
        if not np.isfinite(logit):
            raise ValueError(f'Detector returned a non-finite logit: {logit}')
        return logit

    def branch_scores(self, clip) -> Optional[Dict[str, float]]:
        if not self.enable_branches:
            return None
        outputs = self._infer_outputs(clip)
        scores = outputs.get('branches') or {}
        return {str(k): float(v) for k, v in scores.items()}

    def _infer_outputs(self, clip) -> Dict[str, object]:
        signature = self._clip_signature(clip)
        if signature == self._last_signature and self._last_outputs is not None:
            return self._last_outputs

        if clip.frames is None or clip.audio is None or clip.sample_rate is None:
            raise ValueError('AVH-style audio-sensitive detector requires both frames and audio.')

        temp_video = _write_video_temp(clip)
        if temp_video is None:
            raise RuntimeError('Failed to serialize clip into a temporary mp4.')

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp_json:
            out_json = tmp_json.name

        try:
            env = dict(os.environ)
            runtime_device = _bind_runtime_device(env, self.device)
            cmd = [
                'conda', 'run', '-n', self.runtime_env,
                'python', str(self.helper_path),
                '--video', temp_video,
                '--repo-root', str(self.repo_root),
                '--fusion-ckpt', str(self.checkpoint_path),
                '--avhubert-ckpt', str(self.avhubert_ckpt),
                '--ffmpeg', self.ffmpeg_path,
                '--ffprobe', self.ffprobe_path,
                '--device', runtime_device,
                '--out-json', out_json,
            ]
            proc = subprocess.run(
                cmd,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.timeout_sec,
                env=env,
            )
            if proc.returncode != 0:
                log_text = proc.stderr or proc.stdout or ''
                tail = '\n'.join(log_text.splitlines()[-40:])
                raise RuntimeError(
                    f'AVH runtime inference failed (code={proc.returncode})\n{tail}'
                )
            outputs = json.loads(Path(out_json).read_text(encoding='utf-8'))
        finally:
            try:
                os.remove(temp_video)
            except OSError:
                pass
            try:
                os.remove(out_json)
            except OSError:
                pass

        self._last_signature = signature
        self._last_outputs = outputs
        return outputs

    def _clip_signature(self, clip) -> tuple:
        frames = clip.frames
        audio = clip.audio
        audio_prefix = None
        if audio is not None:
            arr = np.asarray(audio[: min(len(audio), 2048)], dtype=np.float32)
            audio_prefix = float(arr.sum())
        return (
            clip.clip_id,
            getattr(frames, 'shape', None),
            None if frames is None else int(frames.sum(dtype=np.int64) % 1000000007),
            getattr(audio, 'shape', None),
            audio_prefix,
            clip.sample_rate,
            clip.label,
            str((getattr(clip, 'meta', {}) or {}).get('path', '')),
        )


def _bind_runtime_device(env: Dict[str, str], device: str) -> str:
    """Keep an outer GPU mask and return the helper's logical device."""
    requested = str(device or 'cpu').strip()
    if not requested.startswith('cuda:'):
        return requested
    try:
        index = int(requested.split(':', 1)[1])
    except Exception:
        return requested

    visible = env.get('CUDA_VISIBLE_DEVICES', '').strip()
    if visible:
        logical_devices = [item.strip() for item in visible.split(',') if item.strip()]
        return f'cuda:{index}' if index < len(logical_devices) else 'cuda:0'

    env['CUDA_VISIBLE_DEVICES'] = str(index)
    return 'cuda:0'
