from io import BytesIO
from typing import Dict, Iterable, List

import numpy as np
from PIL import Image, ImageFilter

from .clip import Clip


def _require_frames(clip: Clip, name: str) -> np.ndarray:
    if clip.frames is None:
        raise ValueError("%s requires video frames, but clip has none." % name)
    return clip.frames


def _require_audio(clip: Clip, name: str) -> (np.ndarray, int):
    if clip.audio is None or clip.sample_rate is None:
        raise ValueError("%s requires audio, but clip has none." % name)
    return clip.audio, int(clip.sample_rate)


def fingerprint_suppression(clip: Clip, cutoff_ratio: float, attenuation: float) -> Clip:
    """Suppress high-frequency visual energy with a radial FFT mask."""

    out = clip.copy(suffix="_fingerprint")
    frames = _require_frames(clip, "fingerprint_suppression").astype(np.float32) / 255.0
    t, h, w, c = frames.shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = np.sqrt(cy**2 + cx**2)
    cutoff = (1.0 - float(cutoff_ratio)) * max_radius
    mask = np.ones((h, w), dtype=np.float32)
    mask[radius >= cutoff] = float(attenuation)

    filtered = np.empty_like(frames)
    for i in range(t):
        for ch in range(c):
            spectrum = np.fft.fftshift(np.fft.fft2(frames[i, :, :, ch]))
            spectrum = spectrum * mask
            filtered[i, :, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum)))
    out.frames = np.clip(filtered * 255.0, 0, 255).astype(np.uint8)
    return out


def cross_frame_smoothing(clip: Clip, kernel: Iterable[float]) -> Clip:
    """Apply temporal low-pass filtering over frames."""

    out = clip.copy(suffix="_temporal")
    frames = _require_frames(clip, "cross_frame_smoothing").astype(np.float32)
    kernel_arr = np.asarray(list(kernel), dtype=np.float32)
    kernel_arr = kernel_arr / np.maximum(kernel_arr.sum(), 1e-8)
    pad = len(kernel_arr) // 2
    padded = np.pad(frames, ((pad, pad), (0, 0), (0, 0), (0, 0)), mode="edge")
    smoothed = np.zeros_like(frames)
    for i, weight in enumerate(kernel_arr):
        smoothed += float(weight) * padded[i : i + frames.shape[0]]
    out.frames = np.clip(smoothed, 0, 255).astype(np.uint8)
    return out


def jpeg(clip: Clip, quality: int) -> Clip:
    out = clip.copy(suffix="_jpeg")
    frames = _require_frames(clip, "jpeg")
    encoded = []
    for frame in frames:
        buf = BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        encoded.append(np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8))
    out.frames = np.stack(encoded, axis=0)
    return out


def gaussian_blur(clip: Clip, sigma: float) -> Clip:
    out = clip.copy(suffix="_blur")
    frames = _require_frames(clip, "gaussian_blur")
    blurred = []
    for frame in frames:
        img = Image.fromarray(frame).filter(ImageFilter.GaussianBlur(radius=float(sigma)))
        blurred.append(np.asarray(img, dtype=np.uint8))
    out.frames = np.stack(blurred, axis=0)
    return out


def video_compression(clip: Clip, quality: int = 45) -> Clip:
    """Video compression proxy for benchmark-style robustness baselines.

    The Clip abstraction is in-memory, so we use a deterministic per-frame JPEG
    round-trip as a codec/compression anchor without touching external files.
    """

    out = jpeg(clip, quality=int(quality))
    out.clip_id = f"{clip.clip_id}_video_compression"
    return out


def audio_lowpass(clip: Clip, cutoff_hz: float) -> Clip:
    out = clip.copy(suffix="_lowpass")
    audio, sr = _require_audio(clip, "audio_lowpass")
    cutoff = min(float(cutoff_hz), 0.48 * sr)
    out.audio = fft_lowpass(audio, sr, cutoff).astype(np.float32)
    return out


def fft_lowpass(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Dependency-light FFT low-pass filter for pilot stress testing."""

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        spec = np.fft.rfft(arr)
        freqs = np.fft.rfftfreq(arr.shape[0], d=1.0 / float(sr))
        spec[freqs > cutoff_hz] = 0
        return np.fft.irfft(spec, n=arr.shape[0])
    channels = []
    for ch in range(arr.shape[1]):
        spec = np.fft.rfft(arr[:, ch])
        freqs = np.fft.rfftfreq(arr.shape[0], d=1.0 / float(sr))
        spec[freqs > cutoff_hz] = 0
        channels.append(np.fft.irfft(spec, n=arr.shape[0]))
    return np.stack(channels, axis=1)


def audio_noise(clip: Clip, snr_db: float) -> Clip:
    out = clip.copy(suffix="_noise")
    audio, _ = _require_audio(clip, "audio_noise")
    rng = np.random.default_rng(7)
    power = np.mean(audio.astype(np.float32) ** 2)
    noise_power = power / (10.0 ** (float(snr_db) / 10.0) + 1e-8)
    noise = rng.normal(0.0, np.sqrt(noise_power + 1e-12), size=audio.shape)
    out.audio = np.clip(audio + noise, -1.0, 1.0).astype(np.float32)
    return out


def audio_quantize(clip: Clip, bits: int) -> Clip:
    out = clip.copy(suffix="_quantize")
    audio, _ = _require_audio(clip, "audio_quantize")
    levels = float(2 ** int(bits) - 1)
    out.audio = np.round((np.clip(audio, -1, 1) + 1.0) * levels / 2.0) * 2.0 / levels - 1.0
    out.audio = out.audio.astype(np.float32)
    return out


def codec_compression(clip: Clip, bits: int = 8) -> Clip:
    """Audio codec-style compression proxy for horizontal robustness baselines.

    This intentionally stays dependency-light by using uniform quantization as a
    repeatable audio compression anchor.
    """

    out = audio_quantize(clip, bits=int(bits))
    out.clip_id = f"{clip.clip_id}_codec_compression"
    return out


STRESS_REGISTRY = {
    "fingerprint_suppression": fingerprint_suppression,
    "cross_frame_smoothing": cross_frame_smoothing,
    "jpeg": jpeg,
    "gaussian_blur": gaussian_blur,
    "video_compression": video_compression,
    "audio_lowpass": audio_lowpass,
    "audio_noise": audio_noise,
    "audio_quantize": audio_quantize,
    "codec_compression": codec_compression,
}


def apply_stress(clip: Clip, stress_name: str, params: Dict) -> Clip:
    if stress_name not in STRESS_REGISTRY:
        raise KeyError("Unknown stress test: %s" % stress_name)
    return STRESS_REGISTRY[stress_name](clip, **params)


def apply_composed_stress(clip: Clip, names: List[str], tier_params: Dict) -> Clip:
    out = clip
    for name in names:
        out = apply_stress(out, name, tier_params.get(name, {}))
    return out
