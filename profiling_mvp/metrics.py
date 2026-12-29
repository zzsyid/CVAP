from typing import Dict, Optional

import numpy as np
from skimage.metrics import structural_similarity

from .clip import Clip


def visual_metrics(original: Clip, attacked: Clip) -> Dict[str, Optional[float]]:
    if original.frames is None or attacked.frames is None:
        return {"ssim": None, "psnr": None, "hf_ratio_delta": None, "temporal_delta": None}

    a = original.frames.astype(np.float32)
    b = attacked.frames.astype(np.float32)
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]

    ssim_vals = []
    psnr_vals = []
    for fa, fb in zip(a, b):
        h, w = fa.shape[:2]
        win_size = min(7, h, w)
        if win_size % 2 == 0:
            win_size -= 1
        if win_size < 3:
            ssim_vals.append(np.nan)
        else:
            ssim_vals.append(
                _ssim_rgb(fa.astype(np.uint8), fb.astype(np.uint8), win_size)
            )
        psnr_vals.append(_psnr_no_warning(fa, fb, data_range=255.0))

    return {
        "ssim": _nanmean(ssim_vals),
        "psnr": _nanmean(psnr_vals),
        "hf_ratio_delta": high_frequency_ratio(b) - high_frequency_ratio(a),
        "temporal_delta": temporal_difference(b) - temporal_difference(a),
    }


def audio_metrics(original: Clip, attacked: Clip) -> Dict[str, Optional[float]]:
    if original.audio is None or attacked.audio is None:
        return {"audio_snr": None, "spectral_centroid_delta": None, "duration_delta": None}

    a = np.asarray(original.audio, dtype=np.float32)
    b = np.asarray(attacked.audio, dtype=np.float32)
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    noise = b - a
    snr = 10.0 * np.log10((np.mean(a**2) + 1e-12) / (np.mean(noise**2) + 1e-12))
    centroid_a = spectral_centroid(a, original.sample_rate)
    centroid_b = spectral_centroid(b, attacked.sample_rate)
    duration_a = len(a) / float(original.sample_rate or 1)
    duration_b = len(b) / float(attacked.sample_rate or 1)
    return {
        "audio_snr": float(snr),
        "spectral_centroid_delta": centroid_b - centroid_a,
        "duration_delta": duration_b - duration_a,
    }


def profile_metrics(original: Clip, attacked: Clip) -> Dict[str, Optional[float]]:
    out = {}
    out.update(visual_metrics(original, attacked))
    out.update(audio_metrics(original, attacked))
    return out


def high_frequency_ratio(frames: np.ndarray) -> float:
    frames = frames.astype(np.float32) / 255.0
    vals = []
    for frame in frames:
        gray = frame.mean(axis=2)
        h, w = gray.shape
        spectrum = np.fft.fftshift(np.fft.fft2(gray))
        power = np.abs(spectrum) ** 2
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h // 2, w // 2
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        mask = radius > 0.65 * radius.max()
        vals.append(float(power[mask].sum() / (power.sum() + 1e-12)))
    return float(np.mean(vals)) if vals else 0.0


def temporal_difference(frames: np.ndarray) -> float:
    if frames.shape[0] < 2:
        return 0.0
    diff = np.abs(np.diff(frames.astype(np.float32), axis=0))
    return float(np.mean(diff) / 255.0)


def spectral_centroid(audio: np.ndarray, sr: Optional[int]) -> float:
    """Return the clip-level magnitude-weighted spectral centroid.

    A clip-level spectrum avoids giving silent and active frames equal weight.
    Equal frame averaging is numerically unstable after FFT filtering because
    round-off energy in silent frames can dominate their individual centroids.
    """
    if sr is None:
        return float("nan")
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    mono = np.asarray(mono, dtype=np.float64)
    if mono.size < 8:
        return float("nan")
    magnitude = np.abs(np.fft.rfft(mono))
    total = float(magnitude.sum())
    if total <= 1e-12:
        return 0.0
    frequencies = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    return float(np.sum(frequencies * magnitude) / total)


def external_evidence_state(clip: Clip) -> Dict[str, Optional[float]]:
    out = {
        "q_freq": None,
        "q_temporal": None,
        "q_audio_centroid": None,
    }
    if clip.frames is not None:
        out["q_freq"] = high_frequency_ratio(clip.frames)
        out["q_temporal"] = temporal_difference(clip.frames)
    if clip.audio is not None:
        out["q_audio_centroid"] = spectral_centroid(clip.audio, clip.sample_rate)
    return out


def evidence_state_delta(original: Clip, attacked: Clip) -> Dict[str, Optional[float]]:
    before = external_evidence_state(original)
    after = external_evidence_state(attacked)
    out = {}
    for key in before:
        if before[key] is None or after[key] is None:
            out["delta_" + key] = None
        else:
            out["delta_" + key] = float(after[key] - before[key])
    return out


def _nanmean(vals) -> Optional[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return None
    return float(np.nanmean(arr))


def _ssim_rgb(a: np.ndarray, b: np.ndarray, win_size: int) -> float:
    try:
        return float(
            structural_similarity(
                a,
                b,
                channel_axis=2,
                data_range=255,
                win_size=win_size,
            )
        )
    except (TypeError, ValueError):
        return float(
            structural_similarity(
                a,
                b,
                multichannel=True,
                data_range=255,
                win_size=win_size,
            )
        )


def _psnr_no_warning(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """PSNR without noisy divide-by-zero warnings for identical inputs."""

    err = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if err <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / err))
