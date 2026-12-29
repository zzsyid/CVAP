"""Heavy content-preservation metrics (lazy-loaded, optional deps).

These extend the lightweight metrics in metrics.py with the perception-grade
measures that TIFS reviewers will expect:

Visual:
  - arcface_id_cos:    face identity preservation (frame-averaged)
  - lpips_vgg:         LPIPS-VGG perceptual distance

Audio:
  - ecapa_speaker_cos: speaker identity preservation
  - pesq_wb:           PESQ wideband speech quality
  - stoi:              short-time objective intelligibility
  - whisper_wer:       transcript preservation via Whisper

All metrics:
  - take (original: Clip, attacked: Clip) and return a Dict[str, Optional[float]]
  - return None for the corresponding key on failure (no exception bubble up)
  - lazy-import heavy deps so the rest of the MVP still runs without them

Each metric class follows the same lifecycle:
  m = ArcFaceIdentity(device="cuda:0")   # load once
  out = m(orig_clip, pert_clip)           # called per pair
  out -> {"arcface_id_cos": 0.93}
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Dict, List, Optional

import numpy as np

from .clip import Clip


_REPORTED_IMPORT_ERRORS = set()


def _report_unavailable_once(tag: str, exc: Exception) -> None:
    key = (tag, exc.__class__.__name__, str(exc))
    if key in _REPORTED_IMPORT_ERRORS:
        return
    _REPORTED_IMPORT_ERRORS.add(key)
    print(f"[metrics_extras] {tag} unavailable: {exc.__class__.__name__}")


def _patch_hf_hub_download_compat() -> None:
    try:
        import huggingface_hub
    except Exception:
        return
    fn = getattr(huggingface_hub, 'hf_hub_download', None)
    if fn is None or getattr(fn, '_cvap_use_auth_token_compat', False):
        return

    def _wrapped_hf_hub_download(*args, **kwargs):
        if 'use_auth_token' in kwargs and 'token' not in kwargs:
            kwargs['token'] = kwargs.pop('use_auth_token')
        else:
            kwargs.pop('use_auth_token', None)
        return fn(*args, **kwargs)

    _wrapped_hf_hub_download._cvap_use_auth_token_compat = True
    huggingface_hub.hf_hub_download = _wrapped_hf_hub_download


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────


def _write_audio_temp(clip: Clip) -> Optional[str]:
    """Save clip.audio to a temp wav. Returns path or None."""
    if clip.audio is None or clip.sample_rate is None:
        return None
    try:
        import soundfile as sf
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(path, clip.audio, int(clip.sample_rate))
        return path
    except Exception:
        return None


def _frames_uint8(clip: Clip) -> Optional[np.ndarray]:
    if clip.frames is None or clip.frames.size == 0:
        return None
    f = clip.frames
    if f.dtype != np.uint8:
        f = np.clip(f, 0, 255).astype(np.uint8)
    return f


def _write_video_temp(clip: Clip, fps: float = 25.0) -> Optional[str]:
    """Save clip frames+audio to a temp mp4 (needed for Whisper / SyncNet etc.)."""
    frames = _frames_uint8(clip)
    if frames is None:
        return None
    try:
        import imageio.v2 as imageio
        fd_v, vpath = tempfile.mkstemp(suffix=".mp4")
        os.close(fd_v)
        writer = imageio.get_writer(vpath, fps=fps, codec="libx264",
                                    quality=8, macro_block_size=None)
        for f in frames:
            writer.append_data(f)
        writer.close()
        # mux audio if present
        if clip.audio is not None and clip.sample_rate is not None:
            apath = _write_audio_temp(clip)
            if apath is not None:
                fd_o, opath = tempfile.mkstemp(suffix=".mp4")
                os.close(fd_o)
                subprocess.run(
                    ["ffmpeg", "-y", "-i", vpath, "-i", apath,
                     "-c:v", "copy", "-c:a", "aac", "-shortest", opath],
                    check=True, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.remove(vpath)
                os.remove(apath)
                return opath
        return vpath
    except Exception:
        return None


def _cleanup(*paths) -> None:
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


# ──────────────────────────────────────────────────────────────────────────────
# 1. Visual identity: ArcFace via insightface
# ──────────────────────────────────────────────────────────────────────────────


class ArcFaceIdentity:
    """ArcFace (buffalo_l) frame-averaged identity cosine.

    Returns:  arcface_id_cos in [-1, 1]; typically [0.4, 1.0] for same identity.
    None if no face detected in either video.
    """

    name = "arcface_id_cos"

    def __init__(self, device: str = "cuda:0", n_frames: int = 8,
                 det_size: int = 640):
        self._available = False
        self._app = None
        self.n_frames = n_frames
        try:
            from insightface.app import FaceAnalysis
            ctx_id = 0 if device.startswith("cuda") else -1
            self._app = FaceAnalysis(
                name="buffalo_l",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self._app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
            self._available = True
        except Exception as exc:
            _report_unavailable_once("ArcFace", exc)

    def _embed_frames(self, frames: np.ndarray) -> Optional[np.ndarray]:
        if not self._available or frames is None:
            return None
        T = frames.shape[0]
        idx = np.linspace(0, T - 1, min(self.n_frames, T), dtype=int)
        embs: List[np.ndarray] = []
        for i in idx:
            faces = self._app.get(frames[i][..., ::-1])     # RGB→BGR for insightface
            if not faces:
                continue
            f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            embs.append(f.normed_embedding)
        if not embs:
            return None
        m = np.mean(np.stack(embs, 0), axis=0)
        return m / (np.linalg.norm(m) + 1e-8)

    def __call__(self, original: Clip, attacked: Clip
                 ) -> Dict[str, Optional[float]]:
        if not self._available:
            return {self.name: None}
        e1 = self._embed_frames(_frames_uint8(original))
        e2 = self._embed_frames(_frames_uint8(attacked))
        if e1 is None or e2 is None:
            return {self.name: None}
        return {self.name: float(np.dot(e1, e2))}


# ──────────────────────────────────────────────────────────────────────────────
# 2. Audio identity: ECAPA-TDNN via speechbrain
# ──────────────────────────────────────────────────────────────────────────────


class ECAPASpeakerIdentity:
    """ECAPA-TDNN speaker identity cosine.

    Returns: ecapa_speaker_cos in [-1, 1]; typically > 0.7 for same speaker.
    """

    name = "ecapa_speaker_cos"

    def __init__(self, device: str = "cuda:0"):
        self._available = False
        self._model = None
        self.device = device
        try:
            import torch
            try:
                from speechbrain.inference.speaker import EncoderClassifier  # >=1.0
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier         # 0.5.x
            _patch_hf_hub_download_compat()
            self._model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=os.path.expanduser("~/.cache/cvap/ecapa"),
                run_opts={"device": str(device)},
            )
            self._torch = torch
            self._available = True
        except Exception as exc:
            _report_unavailable_once("ECAPA", exc)

    def _embed(self, clip: Clip) -> Optional[np.ndarray]:
        if not self._available or clip.audio is None or clip.sample_rate is None:
            return None
        torch = self._torch
        wav = np.asarray(clip.audio, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        # ECAPA expects 16kHz
        if int(clip.sample_rate) != 16000:
            try:
                import torchaudio
                wav = torchaudio.functional.resample(
                    torch.from_numpy(wav), int(clip.sample_rate), 16000).numpy()
            except Exception:
                return None
        if wav.size < 16000:
            return None
        wav_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            emb = self._model.encode_batch(wav_t).squeeze().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-8)

    def __call__(self, original: Clip, attacked: Clip
                 ) -> Dict[str, Optional[float]]:
        e1 = self._embed(original)
        e2 = self._embed(attacked)
        if e1 is None or e2 is None:
            return {self.name: None}
        return {self.name: float(np.dot(e1, e2))}


# ──────────────────────────────────────────────────────────────────────────────
# 3. LPIPS perceptual distance
# ──────────────────────────────────────────────────────────────────────────────


class LPIPSDistance:
    """LPIPS-VGG perceptual distance averaged across matched frames.
    Lower = more similar. 0 = pixel-identical.
    """

    name = "lpips_vgg"

    def __init__(self, device: str = "cuda:0", n_frames: int = 16,
                 image_size: int = 256):
        self._available = False
        self.device = device
        self.n_frames = n_frames
        self.image_size = image_size
        try:
            import torch
            import lpips
            self._torch = torch
            self._net = lpips.LPIPS(net="vgg", spatial=False).to(device).eval()
            self._available = True
        except Exception as exc:
            _report_unavailable_once("LPIPS", exc)

    def _to_tensor(self, frames: np.ndarray):
        torch = self._torch
        T = frames.shape[0]
        idx = np.linspace(0, T - 1, min(self.n_frames, T), dtype=int)
        sel = frames[idx].astype(np.float32) / 127.5 - 1.0   # [-1, 1]
        # to NCHW
        t = torch.from_numpy(sel).permute(0, 3, 1, 2)
        from torchvision.transforms.functional import resize
        t = resize(t, [self.image_size, self.image_size], antialias=True)
        return t.to(self.device)

    def __call__(self, original: Clip, attacked: Clip
                 ) -> Dict[str, Optional[float]]:
        if not self._available:
            return {self.name: None}
        f1 = _frames_uint8(original)
        f2 = _frames_uint8(attacked)
        if f1 is None or f2 is None:
            return {self.name: None}
        torch = self._torch
        n = min(f1.shape[0], f2.shape[0])
        if n == 0:
            return {self.name: None}
        t1 = self._to_tensor(f1[:n])
        t2 = self._to_tensor(f2[:n])
        with torch.inference_mode():
            d = self._net(t1, t2)
        return {self.name: float(d.mean().item())}


# ──────────────────────────────────────────────────────────────────────────────
# 4. PESQ wideband
# ──────────────────────────────────────────────────────────────────────────────


class PESQQuality:
    """PESQ-wideband speech quality score in [1.0, 4.5]. Higher = better."""

    name = "pesq_wb"

    def __init__(self):
        try:
            from pesq import pesq  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
            print("[metrics_extras] PESQ unavailable (pip install pesq)")

    def _resample(self, wav: np.ndarray, sr: int, target_sr: int = 16000):
        if sr == target_sr:
            return wav, target_sr
        try:
            import torchaudio
            import torch
            t = torch.from_numpy(wav.astype(np.float32))
            r = torchaudio.functional.resample(t, sr, target_sr).numpy()
            return r, target_sr
        except Exception:
            return None, None

    def __call__(self, original: Clip, attacked: Clip
                 ) -> Dict[str, Optional[float]]:
        if not self._available:
            return {self.name: None}
        if original.audio is None or attacked.audio is None:
            return {self.name: None}
        a = np.asarray(original.audio, dtype=np.float32)
        b = np.asarray(attacked.audio, dtype=np.float32)
        if a.ndim == 2: a = a.mean(axis=1)
        if b.ndim == 2: b = b.mean(axis=1)
        sr_a = int(original.sample_rate or 16000)
        sr_b = int(attacked.sample_rate or 16000)
        a, sr_a = self._resample(a, sr_a, 16000)
        b, sr_b = self._resample(b, sr_b, 16000)
        if a is None or b is None:
            return {self.name: None}
        n = min(len(a), len(b))
        if n < 16000:
            return {self.name: None}
        try:
            from pesq import pesq
            return {self.name: float(pesq(16000, a[:n], b[:n], 'wb'))}
        except Exception:
            return {self.name: None}


# ──────────────────────────────────────────────────────────────────────────────
# 5. STOI intelligibility
# ──────────────────────────────────────────────────────────────────────────────


class STOIIntelligibility:
    """Short-time objective intelligibility in [0, 1]. Higher = better."""

    name = "stoi"

    def __init__(self):
        try:
            from pystoi import stoi  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
            print("[metrics_extras] STOI unavailable (pip install pystoi)")

    def __call__(self, original: Clip, attacked: Clip
                 ) -> Dict[str, Optional[float]]:
        if not self._available:
            return {self.name: None}
        if original.audio is None or attacked.audio is None:
            return {self.name: None}
        a = np.asarray(original.audio, dtype=np.float32)
        b = np.asarray(attacked.audio, dtype=np.float32)
        if a.ndim == 2: a = a.mean(axis=1)
        if b.ndim == 2: b = b.mean(axis=1)
        sr = int(original.sample_rate or attacked.sample_rate or 16000)
        n = min(len(a), len(b))
        if n < 16000:
            return {self.name: None}
        try:
            from pystoi import stoi
            return {self.name: float(stoi(a[:n], b[:n], sr, extended=False))}
        except Exception:
            return {self.name: None}


# ──────────────────────────────────────────────────────────────────────────────
# 6. Whisper transcript WER
# ──────────────────────────────────────────────────────────────────────────────


class WhisperWER:
    """Word-Error-Rate between Whisper transcripts of orig and attacked audio.
    Lower = transcript preserved. Returns None if either transcript is empty.
    """

    name = "whisper_wer"

    def __init__(self, device: str = "cuda:0", model_size: str = "small.en"):
        self._available = False
        try:
            import whisper
            import jiwer  # noqa: F401
            self._whisper = whisper.load_model(
                model_size,
                device="cuda" if device.startswith("cuda") else "cpu",
            )
            self._available = True
        except Exception as exc:
            print(f"[metrics_extras] Whisper unavailable: {exc.__class__.__name__}")

    def _transcribe(self, clip: Clip) -> Optional[str]:
        if not self._available:
            return None
        # whisper accepts numpy waveform at 16kHz
        if clip.audio is None or clip.sample_rate is None:
            return None
        wav = np.asarray(clip.audio, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if int(clip.sample_rate) != 16000:
            try:
                import torchaudio
                import torch
                wav = torchaudio.functional.resample(
                    torch.from_numpy(wav), int(clip.sample_rate), 16000
                ).numpy()
            except Exception:
                return None
        if wav.size < 16000:
            return None
        try:
            out = self._whisper.transcribe(wav, fp16=False, language='en')
            return str(out.get("text", "")).strip()
        except Exception:
            return None

    def __call__(self, original: Clip, attacked: Clip
                 ) -> Dict[str, Optional[float]]:
        r1 = self._transcribe(original)
        r2 = self._transcribe(attacked)
        if not r1 or not r2:
            return {self.name: None}
        try:
            import jiwer
            return {self.name: float(jiwer.wer(r1, r2))}
        except Exception:
            return {self.name: None}


# ──────────────────────────────────────────────────────────────────────────────
# Registry + orchestrator
# ──────────────────────────────────────────────────────────────────────────────


EXTRA_METRIC_REGISTRY = {
    "arcface_id":      ArcFaceIdentity,
    "ecapa_speaker":   ECAPASpeakerIdentity,
    "lpips":           LPIPSDistance,
    "pesq":            PESQQuality,
    "stoi":            STOIIntelligibility,
    "whisper_wer":     WhisperWER,
}


def init_extras(names: List[str], device: str = "cuda:0") -> Dict[str, object]:
    """Lazy-init the requested extra metrics. Returns a dict name → instance."""
    out: Dict[str, object] = {}
    for name in names:
        if name not in EXTRA_METRIC_REGISTRY:
            raise KeyError(
                f"Unknown extra metric: {name}. "
                f"Available: {sorted(EXTRA_METRIC_REGISTRY)}")
        cls = EXTRA_METRIC_REGISTRY[name]
        sig = cls.__init__.__code__.co_varnames
        kwargs = {"device": device} if "device" in sig else {}
        out[name] = cls(**kwargs)
    return out


def extras_profile(original: Clip, attacked: Clip,
                   extras: Dict[str, object]) -> Dict[str, Optional[float]]:
    """Call every initialised extra metric and merge their outputs into one dict."""
    out: Dict[str, Optional[float]] = {}
    for _name, metric in extras.items():
        try:
            res = metric(original, attacked)
            if isinstance(res, dict):
                out.update(res)
        except Exception as exc:
            out.setdefault(getattr(metric, "name", _name), None)
            print(f"[extras_profile] {_name} failed: {exc}")
    return out
