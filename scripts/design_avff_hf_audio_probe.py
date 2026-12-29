"""Metrics for mono, 16 kHz signals."""

import numpy as np


def pesq_score(reference: np.ndarray, attacked: np.ndarray) -> float:
    from pesq import pesq

    n = min(len(reference), len(attacked))
    return float(pesq(16000, reference[:n], attacked[:n], "wb"))


def stoi_score(reference: np.ndarray, attacked: np.ndarray) -> float:
    from pystoi import stoi

    n = min(len(reference), len(attacked))
    return float(stoi(reference[:n], attacked[:n], 16000, extended=False))


def high_band_ratio(waveform: np.ndarray, sample_rate: int, boundary_hz: float) -> float:
    spectrum = np.fft.rfft(np.asarray(waveform, dtype=np.float64))
    frequencies = np.fft.rfftfreq(len(waveform), d=1.0 / sample_rate)
    power = np.abs(spectrum) ** 2
    return float(power[frequencies >= boundary_hz].sum() / (power.sum() + 1e-12))


def snr_db(reference: np.ndarray, attacked: np.ndarray) -> float:
    noise = attacked - reference
    return float(
        10.0
        * np.log10(
            (np.mean(reference.astype(np.float64) ** 2) + 1e-12)
            / (np.mean(noise.astype(np.float64) ** 2) + 1e-12)
        )
    )
