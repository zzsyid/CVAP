"""Three-way audio-visual sync convergence proxies.

Used for two purposes:
  1. Diagnose whether an attack DISRUPTED sync vs only added TOOL ARTIFACTS.
     If all three independent proxies agree (e.g. all decrease ≥ threshold)
     after attack → strong evidence of true sync disruption.
  2. Measure sync-mediation in Q1 control experiments (Wav2Lip artifact
     vs sync shortcut elimination).

Proxies (independent by design):
  - SignalCorrProxy  : model-free. Pearson corr between lip-region pixel
                       variance and audio RMS energy. Robust because no
                       trained model is involved.
  - SyncNetProxy     : SyncNet from joonson/syncnet_python. Classical.
  - AVHuBERTProxy    : AV-HuBERT cross-modal token alignment cosine.
                       Modern, learned. Sensitive to phoneme-lip match.

All proxies expose:
  s = proxy(clip)          # returns a single float (higher = better synced)
                           # or None on failure

Convergence:
  ConvergenceReport(orig_scores, pert_scores)
  → per-proxy delta, sign-agreement score, mediation flag
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .clip import Clip


_DEFAULT_SYNCNET_REPO = (Path(__file__).resolve().parent.parent / 'third_party' / 'syncnet_python').resolve()
_DEFAULT_SYNCNET_CKPT = (_DEFAULT_SYNCNET_REPO / 'data' / 'syncnet_v2.model').resolve()


def _expand_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    out = os.path.expanduser(os.path.expandvars(str(value).strip()))
    return out or None


def _resolve_syncnet_paths(repo: Optional[str], ckpt: Optional[str]) -> tuple[str, str]:
    repo_expanded = _expand_path(repo)
    ckpt_expanded = _expand_path(ckpt)

    repo_invalid = (
        repo_expanded is None
        or '${' in repo_expanded
        or not Path(repo_expanded).is_dir()
    )
    if repo_invalid:
        repo_expanded = str(_DEFAULT_SYNCNET_REPO)

    ckpt_invalid = (
        ckpt_expanded is None
        or '${' in ckpt_expanded
        or not Path(ckpt_expanded).is_file()
    )
    if ckpt_invalid:
        ckpt_expanded = str(_DEFAULT_SYNCNET_CKPT)

    return repo_expanded, ckpt_expanded


def _clip_audio_at_sr(clip: Clip, target_sr: int = 16000) -> Optional[np.ndarray]:
    if clip.audio is None or clip.sample_rate is None:
        return None
    wav = np.asarray(clip.audio, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    sr = int(clip.sample_rate)
    if sr != target_sr:
        try:
            import torchaudio, torch
            wav = torchaudio.functional.resample(
                torch.from_numpy(wav), sr, target_sr).numpy()
        except Exception:
            return None
    return wav


class SignalCorrProxy:
    """Pearson correlation between per-frame lip-region variance and per-frame
    audio RMS energy. No trained model involved.
    """

    name = "signal_corr"

    def __init__(self, lip_box: tuple = (0.55, 0.30, 0.90, 0.70)):
        self.lip_box = lip_box
        self._last_error: Optional[str] = None

    def __call__(self, clip: Clip) -> Optional[float]:
        self._last_error = None
        if clip.frames is None or clip.audio is None:
            self._last_error = 'missing_frames_or_audio'
            return None
        frames = clip.frames
        T = frames.shape[0]
        if T < 5:
            self._last_error = 'too_few_frames'
            return None
        H, W = frames.shape[1:3]
        ymin = int(H * self.lip_box[0]); ymax = int(H * self.lip_box[2])
        xmin = int(W * self.lip_box[1]); xmax = int(W * self.lip_box[3])
        lip_var = np.array([
            float(frames[t, ymin:ymax, xmin:xmax].mean(axis=2).var())
            for t in range(T)
        ])
        lip_motion = np.abs(np.diff(lip_var, prepend=lip_var[0]))

        wav = _clip_audio_at_sr(clip, 16000)
        if wav is None or wav.size < 1600:
            self._last_error = 'audio_resample_failed_or_too_short'
            return None
        win = max(1, int(wav.size / T))
        rms = np.array([
            float(np.sqrt(np.mean(wav[i*win:(i+1)*win] ** 2)))
            for i in range(T)
        ])
        if lip_motion.std() < 1e-6 or rms.std() < 1e-6:
            return 0.0
        return float(np.corrcoef(lip_motion, rms)[0, 1])


class SyncNetProxy:
    """SyncNet confidence score."""

    name = "syncnet_conf"

    def __init__(self, repo: str = "third_party/syncnet_python",
                 ckpt: str = "third_party/syncnet_python/data/syncnet_v2.model",
                 device: str = "cuda:0"):
        self._available = False
        self._last_error: Optional[str] = None
        self._init_error: Optional[str] = None
        self.repo, self.ckpt = _resolve_syncnet_paths(repo, ckpt)
        try:
            repo_real = str(Path(self.repo).resolve())
            if repo_real not in sys.path:
                sys.path.insert(0, repo_real)
            from SyncNetInstance import SyncNetInstance  # type: ignore
            self._model = SyncNetInstance()
            self._model.loadParameters(self.ckpt)
            self._available = True
        except Exception as exc:
            self._init_error = f"{exc.__class__.__name__}: {exc}"
            print(f"[sync_proxies] SyncNet unavailable: {self._init_error}")

    def __call__(self, clip: Clip) -> Optional[float]:
        self._last_error = None
        if not self._available or clip.frames is None or clip.audio is None:
            self._last_error = self._init_error or 'unavailable_or_missing_frames_audio'
            return None
        try:
            from .metrics_extras import _write_video_temp
            vpath = _write_video_temp(clip, fps=25.0)
            if vpath is None:
                self._last_error = 'video_serialization_failed'
                return None

            with tempfile.TemporaryDirectory(prefix='syncnet_proxy_') as tmp_dir:
                reference = 'clip'

                class _Opt:
                    def __init__(self, vp):
                        self.tmp_dir = tmp_dir
                        self.reference = reference
                        self.videofile = vp
                        self.batch_size = 20
                        self.vshift = 15

                opt = _Opt(vpath)
                offset, conf, _ = self._model.evaluate(opt, videofile=vpath)

            try:
                os.remove(vpath)
            except OSError:
                pass
            self._last_error = None
            return float(conf)
        except Exception as exc:
            self._last_error = f"{exc.__class__.__name__}: {exc}"
            return None


class AVHuBERTProxy:
    """AV-HuBERT cross-modal alignment cosine."""

    name = "avhubert_cos"

    def __init__(self, model_id_or_path: str = "facebook/av_hubert_base_lrs3_iter5",
                 device: str = "cuda:0"):
        self._available = False
        self.device = device
        self._last_error: Optional[str] = None
        self._init_error: Optional[str] = None
        try:
            import torch
            self._torch = torch
            from transformers import AutoModel
            self._model = AutoModel.from_pretrained(
                model_id_or_path, trust_remote_code=True
            ).to(device).eval()
            self._available = True
        except Exception as exc:
            self._init_error = f"{exc.__class__.__name__}: {exc}"
            print(f"[sync_proxies] AV-HuBERT unavailable: {exc.__class__.__name__}")

    def __call__(self, clip: Clip) -> Optional[float]:
        self._last_error = None
        if not self._available or clip.frames is None or clip.audio is None:
            self._last_error = self._init_error or 'unavailable_or_missing_frames_audio'
            return None
        torch = self._torch
        try:
            from torchvision.transforms.functional import resize, rgb_to_grayscale
            frames = torch.from_numpy(
                clip.frames.astype(np.float32) / 255.0
            ).permute(0, 3, 1, 2)
            T, C, H, W = frames.shape
            frames = frames[:, :, int(H*0.5):int(H*0.95), int(W*0.25):int(W*0.75)]
            frames = resize(frames, [88, 88], antialias=True)
            frames = rgb_to_grayscale(frames, num_output_channels=1).to(self.device)

            wav = _clip_audio_at_sr(clip, 16000)
            if wav is None:
                self._last_error = 'audio_resample_failed'
                return None
            audio = torch.from_numpy(wav).to(self.device)

            with torch.inference_mode():
                try:
                    out = self._model.extract_finetune(
                        {"video": frames.squeeze(1), "audio": audio}
                    )
                    audio_feat, video_feat = out[0], out[1]
                except Exception:
                    out = self._model(video=frames.unsqueeze(0), audio=audio.unsqueeze(0))
                    audio_feat = getattr(out, 'audio_features', None)
                    video_feat = getattr(out, 'video_features', None)
                    if audio_feat is None or video_feat is None:
                        self._last_error = 'model_missing_audio_or_video_features'
                        return None

            a = torch.nn.functional.normalize(audio_feat.squeeze(0), dim=-1)
            v = torch.nn.functional.normalize(video_feat.squeeze(0), dim=-1)
            n = min(a.shape[0], v.shape[0])
            self._last_error = None
            return float((a[:n] * v[:n]).sum(dim=-1).mean().item())
        except Exception as exc:
            self._last_error = f"{exc.__class__.__name__}: {exc}"
            return None


PROXY_REGISTRY = {
    'signal_corr': SignalCorrProxy,
    'syncnet': SyncNetProxy,
    'avhubert': AVHuBERTProxy,
}


def init_proxies(names: List[str], device: str = 'cuda:0',
                 syncnet_repo: Optional[str] = None,
                 syncnet_ckpt: Optional[str] = None,
                 avhubert_model: Optional[str] = None) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for name in names:
        if name not in PROXY_REGISTRY:
            raise KeyError(f"Unknown proxy: {name}. Available: {sorted(PROXY_REGISTRY)}")
        cls = PROXY_REGISTRY[name]
        kwargs: Dict[str, object] = {}
        sig = cls.__init__.__code__.co_varnames
        if 'device' in sig:
            kwargs['device'] = device
        if name == 'syncnet':
            if syncnet_repo is not None:
                kwargs['repo'] = syncnet_repo
            if syncnet_ckpt is not None:
                kwargs['ckpt'] = syncnet_ckpt
        if name == 'avhubert' and avhubert_model is not None:
            kwargs['model_id_or_path'] = avhubert_model
        out[name] = cls(**kwargs)
    return out


@dataclass
class ConvergenceReport:
    deltas: Dict[str, Optional[float]]
    original_scores: Dict[str, Optional[float]]
    attacked_scores: Dict[str, Optional[float]]
    statuses: Dict[str, str]
    errors: Dict[str, str]
    agreement: float
    sync_disrupted: bool

    def as_dict(self) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for k, v in self.deltas.items():
            out[f'{k}_delta'] = v
        for k, v in self.original_scores.items():
            out[f'{k}_orig'] = v
        for k, v in self.attacked_scores.items():
            out[f'{k}_attacked'] = v
        for k, v in self.statuses.items():
            out[f'{k}_status'] = v
        for k, v in self.errors.items():
            out[f'{k}_error'] = v
        out['sync_agreement'] = self.agreement
        out['sync_disrupted'] = float(self.sync_disrupted)
        return out


def convergence_analysis(original: Clip, attacked: Clip, proxies: Dict[str, object],
                         decrease_threshold: float = 0.0) -> ConvergenceReport:
    deltas: Dict[str, Optional[float]] = {}
    original_scores: Dict[str, Optional[float]] = {}
    attacked_scores: Dict[str, Optional[float]] = {}
    statuses: Dict[str, str] = {}
    errors: Dict[str, str] = {}
    for name, proxy in proxies.items():
        try:
            s_o = proxy(original)
            err_o = getattr(proxy, '_last_error', None)
            s_p = proxy(attacked)
            err_p = getattr(proxy, '_last_error', None)
            original_scores[name] = None if s_o is None else float(s_o)
            attacked_scores[name] = None if s_p is None else float(s_p)
            err_parts = [e for e in (err_o, err_p) if e]
            errors[name] = ' | '.join(err_parts)
            if s_o is None or s_p is None:
                deltas[name] = None
                if err_parts:
                    statuses[name] = 'error'
                elif s_o is None and s_p is None:
                    statuses[name] = 'missing_both'
                elif s_o is None:
                    statuses[name] = 'missing_orig'
                else:
                    statuses[name] = 'missing_attacked'
            else:
                deltas[name] = float(s_p - s_o)
                statuses[name] = 'ok'
        except Exception as exc:
            deltas[name] = None
            original_scores[name] = None
            attacked_scores[name] = None
            statuses[name] = 'exception'
            errors[name] = f"{exc.__class__.__name__}: {exc}"
    valid = [v for v in deltas.values() if v is not None]
    if not valid:
        return ConvergenceReport(deltas, original_scores, attacked_scores, statuses, errors,
                                 agreement=0.0, sync_disrupted=False)
    signs = [-1 if v < -decrease_threshold else (1 if v > decrease_threshold else 0)
             for v in valid]
    if not signs:
        return ConvergenceReport(deltas, original_scores, attacked_scores, statuses, errors,
                                 agreement=0.0, sync_disrupted=False)
    majority = max(set(signs), key=signs.count)
    agreement = signs.count(majority) / len(signs)
    disrupted = majority == -1 and agreement >= 0.5
    return ConvergenceReport(deltas, original_scores, attacked_scores, statuses, errors,
                             agreement=agreement, sync_disrupted=disrupted)
