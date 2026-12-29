"""Additional stress tests beyond the basic 7 in stress.py.

Adds the two MAIN paper attacks plus three required baselines:

Paper main attacks:
  - sync_normalization     : mouth-region constrained lip-sync 'repair' via
                             Wav2Lip-style tool. Targets sync-evidence shortcut.
  - stat_fingerprint_attack : statistical-trace-suppression attack inspired by
                             StatAttack (CVPR 2023). Compares against
                             fingerprint_suppression to test whether our
                             attack adds anything beyond StatAttack.

Required baselines:
  - pgd_attack             : standard PGD on detector output (white-box).
                             Requires a detector with .grad() interface.
  - modality_occlusion     : zero out one full modality (V or A).
                             Profiling-style baseline.
  - random_perturbation    : matched-budget random noise. Sanity baseline.

Notes:
  - sync_normalization optionally shells out to a user-provided Wav2Lip
    inference command. If not configured, falls back to a lighter
    'temporal_lip_smoothing' approximation that mimics the effect.
  - PGD requires gradient access; works only with the GradientDetector
    interface defined in detectors.py extensions.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .clip import Clip
from .stress import _require_audio, _require_frames


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _write_clip_video(clip: Clip, fps: float = 25.0) -> Optional[str]:
    """Save clip to a temp .mp4 with audio if available. Returns path or None."""
    from .metrics_extras import _write_video_temp
    return _write_video_temp(clip, fps=fps)


def _read_mp4_to_clip(path: str, ref: Clip) -> Optional[Clip]:
    """Read an .mp4 back into a Clip (frames + audio)."""
    try:
        import cv2
        import soundfile as sf
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.uint8))
        cap.release()
        if not frames:
            return None
        frames_arr = np.stack(frames, axis=0)
        # extract audio
        fd, apath = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", "16000",
             "-vn", apath],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        audio, sr = sf.read(apath, always_2d=False)
        audio = np.asarray(audio, dtype=np.float32)
        os.remove(apath)
        new = ref.copy(suffix="_reread")
        new.frames = frames_arr
        new.audio = audio
        new.sample_rate = int(sr)
        return new
    except Exception:
        return None


def _make_mouth_mask(h: int, w: int,
                     y_min: float = 0.55, y_max: float = 0.95,
                     x_min: float = 0.25, x_max: float = 0.75
                     ) -> np.ndarray:
    """Soft elliptical mask for mouth region. Shape [H, W], values in [0, 1]."""
    yy, xx = np.ogrid[:h, :w]
    cy = (y_min + y_max) / 2 * h
    cx = (x_min + x_max) / 2 * w
    ry = (y_max - y_min) / 2 * h
    rx = (x_max - x_min) / 2 * w
    dist = ((yy - cy) / max(ry, 1)) ** 2 + ((xx - cx) / max(rx, 1)) ** 2
    mask = np.clip(1.0 - dist, 0.0, 1.0)
    return mask.astype(np.float32)


def _sanitize_shell_cmd_template(cmd: str) -> str:
    """Normalize a command template before formatting/running it.

    This primarily guards against accidentally double-quoted path fragments like
    ""/path/to/file"", which can happen when WAV2LIP_CMD is copied through
    multiple shell layers.
    """
    cmd = os.path.expanduser(os.path.expandvars(cmd))
    while '""' in cmd:
        cmd = cmd.replace('""', '"')
    return cmd.strip()


def _resolve_wav2lip_cmd(wav2lip_cmd: Optional[str]) -> Optional[str]:
    """Use the explicit command first, then the process environment fallback."""
    if wav2lip_cmd and str(wav2lip_cmd).strip():
        return wav2lip_cmd
    env_cmd = os.environ.get("WAV2LIP_CMD", "").strip()
    return env_cmd or None


# ──────────────────────────────────────────────────────────────────────────────
# 1. Sync Normalization (mouth-region constrained)
# ──────────────────────────────────────────────────────────────────────────────


def sync_normalization(
    clip: Clip,
    wav2lip_cmd: Optional[str] = None,
    mouth_mask: tuple = (0.55, 0.95, 0.25, 0.75),
    fps: float = 25.0,
    allow_fallback: bool = False,
    fallback_smoothing: int = 3,
) -> Clip:
    """Re-synchronise lip motion to match audio (mouth-mask constrained).

    Mode 1 (PREFERRED — true AV sync intervention):
        wav2lip_cmd: a shell-command template using {video_in}, {audio_in},
                     {video_out}. Example:
          'python third_party/Wav2Lip/inference.py --checkpoint_path ckpts/wav2lip.pth
           --face {video_in} --audio {audio_in} --outfile {video_out}'

    Mode 2 (FALLBACK — visual-only, not a true AV intervention):
        Only used when allow_fallback=True AND wav2lip_cmd is unavailable
        or fails. Returns a clip suffixed `_syncnorm_visualfallback` to make
        the degenerate semantics obvious in downstream logs. **You must NOT
        report fallback-mode results as `sync_normalization` in the paper.**

    Default behaviour: if wav2lip_cmd is None and allow_fallback=False, this
    function RAISES so silent reporting drift cannot happen.
    """
    frames = _require_frames(clip, "sync_normalization")
    if clip.audio is None or clip.sample_rate is None:
        raise ValueError("sync_normalization requires audio.")
    wav2lip_cmd = _resolve_wav2lip_cmd(wav2lip_cmd)

    h, w = frames.shape[1:3]
    mask = _make_mouth_mask(h, w, *mouth_mask)[:, :, None]  # H,W,1

    # ── Mode 1: real Wav2Lip-style sync intervention ──────────────────────────
    if wav2lip_cmd:
        out = clip.copy(suffix="_syncnorm")
        vpath = _write_clip_video(clip, fps=fps)
        if vpath is None:
            raise RuntimeError("Could not serialize clip for sync_normalization")
        from .metrics_extras import _write_audio_temp
        apath = _write_audio_temp(clip)
        fd_o, opath = tempfile.mkstemp(suffix=".mp4")
        os.close(fd_o)
        cmd_template = _sanitize_shell_cmd_template(wav2lip_cmd)
        cmd = cmd_template.format(video_in=vpath, audio_in=apath, video_out=opath)
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            new_clip = _read_mp4_to_clip(opath, clip)
        except subprocess.CalledProcessError as exc:
            for p in (vpath, apath, opath):
                if p and os.path.exists(p): os.remove(p)
            stderr_tail = ""
            if exc.stderr:
                stderr_tail = exc.stderr.strip()[-1200:]
            stdout_tail = ""
            if exc.stdout:
                stdout_tail = exc.stdout.strip()[-600:]
            if not allow_fallback:
                raise RuntimeError(
                    f"wav2lip_cmd failed and allow_fallback=False. "
                    f"Cmd: {cmd!r}  Error: {exc}"
                    + (f"  STDERR: {stderr_tail}" if stderr_tail else "")
                    + (f"  STDOUT: {stdout_tail}" if stdout_tail else "")
                )
            new_clip = None
        else:
            for p in (vpath, apath, opath):
                if p and os.path.exists(p): os.remove(p)

        if new_clip is not None and new_clip.frames is not None:
            T = min(frames.shape[0], new_clip.frames.shape[0])
            composed = frames[:T].astype(np.float32).copy()
            synced = new_clip.frames[:T].astype(np.float32)
            composed = composed * (1 - mask) + synced * mask
            out.frames = np.clip(composed, 0, 255).astype(np.uint8)
            out.audio = clip.audio.copy()
            out.sample_rate = clip.sample_rate
            out.meta["sync_normalization_mode"] = "wav2lip"
            return out

    # ── Mode 2: visual-only fallback ──────────────────────────────────────────
    if not allow_fallback:
        raise RuntimeError(
            "sync_normalization requires `wav2lip_cmd` to perform a real "
            "audio-conditioned lip-sync intervention. Set allow_fallback=True "
            "explicitly if you understand the fallback is a VISUAL-ONLY "
            "approximation that does NOT use the audio signal and must NOT be "
            "reported as a sync attack."
        )

    out = clip.copy(suffix="_syncnorm_visualfallback")
    T = frames.shape[0]
    pad = max(1, int(fallback_smoothing))
    padded = np.pad(frames.astype(np.float32),
                    ((pad, pad), (0, 0), (0, 0), (0, 0)), mode="edge")
    kernel = np.ones(2 * pad + 1, dtype=np.float32) / (2 * pad + 1)
    smoothed = np.zeros_like(frames, dtype=np.float32)
    for i, kw in enumerate(kernel):
        smoothed += kw * padded[i:i + T]
    composed = frames.astype(np.float32) * (1 - mask) + smoothed * mask
    out.frames = np.clip(composed, 0, 255).astype(np.uint8)
    out.audio = clip.audio.copy()
    out.sample_rate = clip.sample_rate
    out.meta["sync_normalization_mode"] = "visualfallback"
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 1b. Artifact-matched non-sync control
# ──────────────────────────────────────────────────────────────────────────────


def sync_artifact_matched_control(
    clip: Clip,
    wav2lip_cmd: Optional[str] = None,
    mouth_mask: tuple = (0.55, 0.95, 0.25, 0.75),
    fps: float = 25.0,
    allow_fallback: bool = False,
    fallback_smoothing: int = 3,
) -> Clip:
    """Run the same Wav2Lip/tool chain but restore the original mouth region.

    This keeps tool-chain artefacts and non-mouth edits while removing the
    actual mouth repair, making it a conservative non-sync confound control.
    """
    # Keep signature-compatible with sync_normalization so inherited
    # config keys pass through harmlessly.
    _ = allow_fallback, fallback_smoothing

    frames = _require_frames(clip, "sync_artifact_matched_control")
    if clip.audio is None or clip.sample_rate is None:
        raise ValueError("sync_artifact_matched_control requires audio.")
    wav2lip_cmd = _resolve_wav2lip_cmd(wav2lip_cmd)
    if not wav2lip_cmd:
        raise RuntimeError(
            "sync_artifact_matched_control requires `wav2lip_cmd` because it is "
            "defined as a tool-chain-matched control."
        )

    h, w = frames.shape[1:3]
    mask = _make_mouth_mask(h, w, *mouth_mask)[:, :, None]

    vpath = _write_clip_video(clip, fps=fps)
    if vpath is None:
        raise RuntimeError("Could not serialize clip for sync_artifact_matched_control")
    from .metrics_extras import _write_audio_temp
    apath = _write_audio_temp(clip)
    fd_o, opath = tempfile.mkstemp(suffix=".mp4")
    os.close(fd_o)
    cmd_template = _sanitize_shell_cmd_template(wav2lip_cmd)
    cmd = cmd_template.format(video_in=vpath, audio_in=apath, video_out=opath)
    try:
        exc = None
        try:
            subprocess.run(
                cmd, shell=True, check=True, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
            )
            new_clip = _read_mp4_to_clip(opath, clip)
        except subprocess.CalledProcessError as err:
            exc = err
            new_clip = None
        if exc is not None:
            stderr_tail = exc.stderr.strip()[-1200:] if exc.stderr else ""
            stdout_tail = exc.stdout.strip()[-600:] if exc.stdout else ""
            raise RuntimeError(
                f"sync_artifact_matched_control tool chain failed. Cmd: {cmd!r} Error: {exc}"
                + (f" STDERR: {stderr_tail}" if stderr_tail else "")
                + (f" STDOUT: {stdout_tail}" if stdout_tail else "")
            )
    finally:
        for p in (vpath, apath, opath):
            if p and os.path.exists(p):
                os.remove(p)

    if new_clip is None or new_clip.frames is None:
        raise RuntimeError("sync_artifact_matched_control could not read tool output")

    out = clip.copy(suffix="_syncartifactctrl")
    T = min(frames.shape[0], new_clip.frames.shape[0])
    original = frames[:T].astype(np.float32)
    processed = new_clip.frames[:T].astype(np.float32)
    composed = processed * (1 - mask) + original * mask
    out.frames = np.clip(composed, 0, 255).astype(np.uint8)
    out.audio = clip.audio.copy()
    out.sample_rate = clip.sample_rate
    out.meta["sync_normalization_mode"] = "wav2lip_artifact_matched_control"
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 2. Statistical Trace Suppression (StatAttack-inspired baseline)
# ──────────────────────────────────────────────────────────────────────────────


def stat_fingerprint_attack(
    clip: Clip,
    exposure_shift: float = 0.05,
    blur_sigma: float = 0.4,
    noise_std: float = 1.5,
    quality: int = 92,
) -> Clip:
    """StatAttack-style natural-degradation attack on visual statistics.

    Combines four sub-perturbations meant to bring fake statistics closer
    to natural-image statistics:
      1. exposure shift
      2. very mild Gaussian blur
      3. additive low-amplitude noise
      4. high-quality JPEG round-trip

    Each of these is individually a "common post-processing", but combined
    they target the statistical separability that frequency-based detectors
    rely on. Used as a baseline against fingerprint_suppression.
    """
    out = clip.copy(suffix="_statfp")
    frames = _require_frames(clip, "stat_fingerprint_attack").astype(np.float32)
    rng = np.random.default_rng(7)

    # exposure shift
    frames = np.clip(frames + 255.0 * exposure_shift, 0, 255)
    # Gaussian blur
    try:
        from PIL import Image, ImageFilter
        blurred = []
        for f in frames.astype(np.uint8):
            img = Image.fromarray(f).filter(ImageFilter.GaussianBlur(radius=blur_sigma))
            blurred.append(np.asarray(img, dtype=np.float32))
        frames = np.stack(blurred, 0)
    except Exception:
        pass
    # additive noise
    frames = frames + rng.normal(0, noise_std, size=frames.shape)
    frames = np.clip(frames, 0, 255).astype(np.uint8)
    # JPEG round-trip
    try:
        from io import BytesIO
        from PIL import Image
        encoded = []
        for f in frames:
            buf = BytesIO()
            Image.fromarray(f).save(buf, format="JPEG", quality=int(quality))
            buf.seek(0)
            encoded.append(np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8))
        frames = np.stack(encoded, 0)
    except Exception:
        pass
    out.frames = frames
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 3. PGD (white-box, needs gradient detector)
# ──────────────────────────────────────────────────────────────────────────────


def pgd_attack(
    clip: Clip,
    detector_with_grad: Callable[[Clip], object],
    epsilon_v: float = 4.0 / 255.0,
    step_size: float = 1.0 / 255.0,
    n_steps: int = 10,
    target_label: int = 0,
    modality: str = "V",
) -> Clip:
    """White-box PGD attack on visual or audio modality.

    detector_with_grad: callable receiving a Clip and returning a torch tensor
                       fake-probability that supports backward(). Provided via
                       the GradientDetector interface (see detectors.py extension).

    NOTE: This is a reference implementation; for production attacks we recommend
    using torchattacks / foolbox plug-ins. Here we keep it dependency-light.
    """
    import torch
    out = clip.copy(suffix="_pgd")

    if modality == "V":
        if clip.frames is None:
            raise ValueError("PGD-V needs frames")
        x = torch.from_numpy(clip.frames.astype(np.float32) / 255.0
                              ).requires_grad_(True)
        orig = x.detach().clone()
        for _ in range(n_steps):
            tmp_clip = clip.copy()
            tmp_clip.frames = (x.detach().clamp(0, 1).numpy() * 255).astype(np.uint8)
            prob = detector_with_grad(tmp_clip)
            target = torch.tensor([float(target_label)])
            loss = torch.nn.functional.binary_cross_entropy(
                prob.unsqueeze(0), target)
            grad = torch.autograd.grad(loss, x)[0]
            with torch.no_grad():
                x = x - step_size * grad.sign()
                x = orig + (x - orig).clamp(-epsilon_v, epsilon_v)
                x = x.clamp(0, 1)
                x.requires_grad_(True)
        out.frames = (x.detach().clamp(0, 1).numpy() * 255).astype(np.uint8)
        out.audio = clip.audio if clip.audio is None else clip.audio.copy()
        out.sample_rate = clip.sample_rate
        return out

    elif modality == "A":
        if clip.audio is None:
            raise ValueError("PGD-A needs audio")
        x = torch.from_numpy(clip.audio.astype(np.float32)
                              ).requires_grad_(True)
        orig = x.detach().clone()
        for _ in range(n_steps):
            tmp_clip = clip.copy()
            tmp_clip.audio = x.detach().clamp(-1, 1).numpy()
            prob = detector_with_grad(tmp_clip)
            target = torch.tensor([float(target_label)])
            loss = torch.nn.functional.binary_cross_entropy(
                prob.unsqueeze(0), target)
            grad = torch.autograd.grad(loss, x)[0]
            with torch.no_grad():
                x = x - step_size * grad.sign()
                x = orig + (x - orig).clamp(-epsilon_v, epsilon_v)
                x = x.clamp(-1, 1)
                x.requires_grad_(True)
        out.frames = clip.frames if clip.frames is None else clip.frames.copy()
        out.audio = x.detach().clamp(-1, 1).numpy()
        out.sample_rate = clip.sample_rate
        return out

    raise ValueError(f"Unknown modality: {modality}")


# ──────────────────────────────────────────────────────────────────────────────
# 4. Modality occlusion (profiling baseline)
# ──────────────────────────────────────────────────────────────────────────────


def modality_occlusion(clip: Clip, modality: str = "V") -> Clip:
    """Zero out one full modality.
    Used as a profiling baseline: 'what if this modality were missing'?
    """
    out = clip.copy(suffix=f"_occ{modality}")
    if modality.upper() == "V":
        if clip.frames is None:
            raise ValueError("modality_occlusion(V) needs frames")
        out.frames = np.zeros_like(clip.frames)
        out.audio = None if clip.audio is None else clip.audio.copy()
    elif modality.upper() == "A":
        if clip.audio is None:
            raise ValueError("modality_occlusion(A) needs audio")
        out.audio = np.zeros_like(clip.audio)
        out.frames = None if clip.frames is None else clip.frames.copy()
    elif modality.upper() == "AV":
        out.frames = None if clip.frames is None else np.zeros_like(clip.frames)
        out.audio = None if clip.audio is None else np.zeros_like(clip.audio)
    else:
        raise ValueError(f"Unknown modality: {modality}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 5. Random perturbation (sanity baseline at matched budget)
# ──────────────────────────────────────────────────────────────────────────────


def random_perturbation(
    clip: Clip,
    visual_std_uint8: float = 4.0,
    audio_std: float = 0.01,
    modality: str = "AV",
    seed: int = 7,
) -> Clip:
    """Matched-budget random Gaussian perturbation.

    Used to demonstrate that shortcut-aware attacks do MORE than random noise
    of comparable perceptual cost.
    """
    rng = np.random.default_rng(seed)
    out = clip.copy(suffix="_rand")
    if "V" in modality.upper() and clip.frames is not None:
        noise = rng.normal(0, visual_std_uint8, size=clip.frames.shape)
        f = clip.frames.astype(np.float32) + noise
        out.frames = np.clip(f, 0, 255).astype(np.uint8)
    if "A" in modality.upper() and clip.audio is not None:
        noise = rng.normal(0, audio_std, size=clip.audio.shape).astype(np.float32)
        out.audio = np.clip(clip.audio + noise, -1, 1).astype(np.float32)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 6. Matched confound controls for Paper 6
# ──────────────────────────────────────────────────────────────────────────────


def random_gaussian_visual(
    clip: Clip,
    noise_std: float = 4.0,
    seed: int = 7,
    target_lpips: Optional[float] = None,
) -> Clip:
    """Visual-only Gaussian corruption used as a matched control.

    Unlike fingerprint_suppression, this control is not designed to suppress a
    specific spectral cue family. It is intentionally generic, while operating
    in the same broad visual-degradation space.
    """
    _ = target_lpips
    frames = _require_frames(clip, "random_gaussian_visual")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(noise_std), size=frames.shape)
    out = clip.copy(suffix="_randgaussv")
    out.frames = np.clip(frames.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if clip.audio is not None:
        out.audio = clip.audio.copy()
        out.sample_rate = clip.sample_rate
    return out


def random_gaussian_audio(
    clip: Clip,
    noise_std: float = 0.01,
    seed: int = 7,
    target_audio_snr: Optional[float] = None,
) -> Clip:
    """Audio-only Gaussian corruption used as a matched control.

    Unlike audio_lowpass, this control degrades the waveform without pushing it
    specifically along the low-pass / bandwidth-reduction axis.
    """
    _ = target_audio_snr
    audio, _sr = _require_audio(clip, "random_gaussian_audio")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(noise_std), size=audio.shape).astype(np.float32)
    out = clip.copy(suffix="_randgaussa")
    out.audio = np.clip(audio.astype(np.float32) + noise, -1, 1).astype(np.float32)
    if clip.frames is not None:
        out.frames = clip.frames.copy()
    out.sample_rate = clip.sample_rate
    return out



def visual_gaussian_blur_matched(
    clip: Clip,
    sigma: float = 1.0,
) -> Clip:
    """Explicit visual-only counterfactual probe for audio reliance claims.

    This wraps the generic Gaussian blur operator but gives it a distinct stress
    name so downstream attribution tables can distinguish main probes from
    counterfactual probes cleanly.
    """
    from .stress import gaussian_blur as _gaussian_blur

    return _gaussian_blur(clip, sigma=float(sigma))


def audio_lowpass_matched(
    clip: Clip,
    cutoff_hz: float = 3500,
) -> Clip:
    """Explicit audio-only counterfactual probe for visual reliance claims.

    This wraps the existing FFT low-pass operator under a distinct stress name
    so attribution tables can treat it as a counterfactual rather than as the
    main probe family.
    """
    from .stress import audio_lowpass as _audio_lowpass

    return _audio_lowpass(clip, cutoff_hz=float(cutoff_hz))


# ──────────────────────────────────────────────────────────────────────────────
# Registry: extend (don't replace) STRESS_REGISTRY in stress.py
# ──────────────────────────────────────────────────────────────────────────────


EXTRA_STRESS_REGISTRY = {
    "sync_normalization":     sync_normalization,
    "sync_artifact_matched_control": sync_artifact_matched_control,
    "stat_fingerprint_attack": stat_fingerprint_attack,
    "pgd_attack":             pgd_attack,
    "modality_occlusion":     modality_occlusion,
    "random_perturbation":    random_perturbation,
    "random_gaussian_visual": random_gaussian_visual,
    "random_gaussian_audio":  random_gaussian_audio,
    "visual_gaussian_blur_matched": visual_gaussian_blur_matched,
    "audio_lowpass_matched":  audio_lowpass_matched,
}


# Stress tests that require a callable returning a torch tensor probability
# (for white-box gradient attacks). The runner injects this as
# `detector_with_grad` kwarg.
STRESS_REQUIRES_GRAD_DETECTOR = {"pgd_attack"}


def register_extra_stress_tests() -> None:
    """Idempotent: add the new stress tests to the existing STRESS_REGISTRY."""
    from . import stress as _stress
    for name, fn in EXTRA_STRESS_REGISTRY.items():
        _stress.STRESS_REGISTRY.setdefault(name, fn)


def apply_stress_with_context(
    clip: Clip, stress_name: str, params: Dict,
    detector: Optional[object] = None,
) -> Clip:
    """Apply a stress test, injecting context-dependent args when needed.

    Currently injects `detector_with_grad` for PGD-style stress tests if the
    detector exposes a `predict_clip_torch` method that returns a torch
    tensor supporting backward(). Otherwise raises a clear error so PGD
    cannot silently no-op.
    """
    from . import stress as _stress
    if stress_name in STRESS_REQUIRES_GRAD_DETECTOR:
        if detector is None or not hasattr(detector, "predict_clip_torch"):
            raise RuntimeError(
                f"Stress '{stress_name}' requires a detector exposing "
                f"`predict_clip_torch(clip) -> torch.Tensor` to provide "
                f"gradients. The plugged detector does not. Skip this "
                f"stress test or implement GradientDetector."
            )
            # See profiling_mvp/detectors.py docstring for GradientDetector contract.
        fn = _stress.STRESS_REGISTRY[stress_name]
        kw = dict(params)
        kw["detector_with_grad"] = detector.predict_clip_torch
        return fn(clip, **kw)
    return _stress.apply_stress(clip, stress_name, params)
