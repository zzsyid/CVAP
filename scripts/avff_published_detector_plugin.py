"""Published AVFF detector plugin backed by OpenAVFF runtime inference.

This plugin avoids modifying the external OpenAVFF repo by:
  1. serializing the profiling clip to a temporary mp4
  2. invoking `avff_runtime_infer.py` inside a compatible conda environment
  3. reading back score/logit/branch scalars as JSON

"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from profiling_mvp.metrics_extras import _write_video_temp

_DEFAULT_REPO = Path('third_party/OpenAVFF')
_DEFAULT_CKPT = _DEFAULT_REPO / 'checkpoints/stage-3.pth'
_DEFAULT_RUNTIME_ENV = 'openavff'
_DEFAULT_HELPER = Path(__file__).resolve().parent / 'avff_runtime_infer.py'


class Detector:
    name = 'avff_published'

    def __init__(self):
        self.repo_root = Path(os.environ.get('AVFF_DETECTOR_REPO', str(_DEFAULT_REPO))).expanduser().resolve()
        self.checkpoint_path = Path(os.environ.get('AVFF_DETECTOR_CKPT', str(_DEFAULT_CKPT))).expanduser().resolve()
        self.runtime_env = os.environ.get('AVFF_RUNTIME_ENV', _DEFAULT_RUNTIME_ENV).strip() or _DEFAULT_RUNTIME_ENV
        self.device = os.environ.get('AVFF_DETECTOR_DEVICE', 'cuda:0')
        self.helper_path = Path(os.environ.get('AVFF_RUNTIME_HELPER', str(_DEFAULT_HELPER))).expanduser().resolve()
        self.timeout_sec = int(os.environ.get('AVFF_RUNTIME_TIMEOUT_SEC', '1800'))
        self.num_frames = int(os.environ.get('AVFF_NUM_FRAMES', '0'))
        self.enable_branches = os.environ.get('AVFF_ENABLE_BRANCHES', '1') != '0'
        self._last_signature: Optional[tuple] = None
        self._last_outputs: Optional[Dict[str, object]] = None

        if not self.repo_root.is_dir():
            raise FileNotFoundError(f'AVFF repo not found: {self.repo_root}')
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'AVFF checkpoint not found: {self.checkpoint_path}')
        if not self.helper_path.is_file():
            raise FileNotFoundError(f'AVFF runtime helper not found: {self.helper_path}')

        self.model = self._load_model()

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
            raise ValueError("AVFF did not return a pre-sigmoid logit")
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

    def _load_model(self):
        return {
            'repo_root': str(self.repo_root),
            'checkpoint_path': str(self.checkpoint_path),
            'runtime_env': self.runtime_env,
            'device': self.device,
        }

    def _predict_impl(self, inputs: Dict[str, object]) -> Dict[str, object]:
        return self._infer_outputs_from_inputs(inputs)

    def _infer_outputs(self, clip) -> Dict[str, object]:
        signature = self._clip_signature(clip)
        if signature == self._last_signature and self._last_outputs is not None:
            return self._last_outputs
        inputs = self._prepare_inputs(clip)
        outputs = self._infer_outputs_from_inputs(inputs)
        self._last_signature = signature
        self._last_outputs = outputs
        return outputs

    def _infer_outputs_from_inputs(self, inputs: Dict[str, object]) -> Dict[str, object]:
        frames = inputs['frames']
        audio = inputs['audio']
        sample_rate = inputs['sample_rate']
        if frames is None or audio is None or sample_rate is None:
            raise ValueError('AVFF detector requires both frames and audio.')

        clip_stub = _ClipStub(inputs)
        temp_video = _write_video_temp(clip_stub)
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
                '--checkpoint', str(self.checkpoint_path),
                '--device', runtime_device,
                '--num-frames', str(self.num_frames),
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
                tail = '\n'.join(log_text.splitlines()[-60:])
                raise RuntimeError(
                    f'OpenAVFF runtime inference failed (code={proc.returncode})\n{tail}'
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

        if not isinstance(outputs, dict) or 'score' not in outputs:
            raise RuntimeError('OpenAVFF helper returned an invalid payload.')
        return outputs

    def _prepare_inputs(self, clip) -> Dict[str, object]:
        return {
            'clip_id': clip.clip_id,
            'frames': clip.frames,
            'audio': clip.audio,
            'sample_rate': clip.sample_rate,
            'label': clip.label,
            'meta': dict(clip.meta),
        }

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


class _ClipStub:
    def __init__(self, inputs: Dict[str, object]):
        self.clip_id = str(inputs.get('clip_id', 'avff_clip'))
        self.frames = inputs['frames']
        self.audio = inputs['audio']
        self.sample_rate = inputs['sample_rate']
        self.label = int(inputs.get('label', 0) or 0)
        self.meta = dict(inputs.get('meta', {}))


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
