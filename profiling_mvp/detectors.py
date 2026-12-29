import importlib.util
import os
from typing import Dict, Optional

import numpy as np

from .clip import Clip
from .metrics import high_frequency_ratio, spectral_centroid, temporal_difference


class BaseDetector:
    name = "base"

    def predict_clip(self, clip: Clip) -> float:
        """Return probability that the clip is fake."""
        raise NotImplementedError

    def predict_clip_logit(self, clip: Clip) -> float:
        """Return a native logit; saturated probabilities cannot recover the order."""
        raise NotImplementedError("A score audit requires a native logit")

    def branch_scores(self, clip: Clip) -> Optional[Dict[str, float]]:
        return None


class GradientDetector(BaseDetector):
    """Optional protocol for detectors that support gradient attacks (PGD, C&W).

    Implementations must additionally provide:

        predict_clip_torch(clip: Clip) -> torch.Tensor
            Returns a SCALAR torch tensor that supports .backward().
            The clip's frames/audio must be reconstructible as torch tensors
            inside predict_clip_torch, with gradient tracking enabled on
            whichever modality is being attacked.

    The v2 runner detects this via hasattr(detector, "predict_clip_torch")
    and injects it into pgd_attack as `detector_with_grad`.
    """

    def predict_clip_torch(self, clip: Clip):
        raise NotImplementedError(
            "GradientDetector subclasses must implement predict_clip_torch."
        )


class HeuristicDetector(BaseDetector):
    """A tiny detector for pipeline testing only.

    It intentionally reacts to the same evidence-state quantities that the MVP
    measures. Do not use this as a scientific baseline.
    """

    name = "heuristic"

    def predict_clip(self, clip: Clip) -> float:
        visual = 0.0
        temporal = 0.0
        audio = 0.0
        if clip.frames is not None:
            visual = high_frequency_ratio(clip.frames)
            temporal = temporal_difference(clip.frames)
        if clip.audio is not None:
            centroid = spectral_centroid(clip.audio, clip.sample_rate)
            audio = 0.0 if np.isnan(centroid) else centroid / 8000.0
        logit = 8.0 * visual + 2.0 * temporal + 0.7 * audio - 1.2
        return float(1.0 / (1.0 + np.exp(-logit)))

    def predict_clip_logit(self, clip: Clip) -> float:
        visual = 0.0
        temporal = 0.0
        audio = 0.0
        if clip.frames is not None:
            visual = high_frequency_ratio(clip.frames)
            temporal = temporal_difference(clip.frames)
        if clip.audio is not None:
            centroid = spectral_centroid(clip.audio, clip.sample_rate)
            audio = 0.0 if np.isnan(centroid) else centroid / 8000.0
        return float(8.0 * visual + 2.0 * temporal + 0.7 * audio - 1.2)

    def branch_scores(self, clip: Clip) -> Dict[str, float]:
        scores = {
            "visual": 0.0,
            "temporal": 0.0,
            "audio": 0.0,
        }
        if clip.frames is not None:
            scores["visual"] = float(high_frequency_ratio(clip.frames))
            scores["temporal"] = float(temporal_difference(clip.frames))
        if clip.audio is not None:
            centroid = spectral_centroid(clip.audio, clip.sample_rate)
            scores["audio"] = 0.0 if np.isnan(centroid) else float(centroid / 8000.0)
        return scores


def load_detector(name: str = "heuristic", plugin_path: Optional[str] = None) -> BaseDetector:
    if plugin_path:
        return load_plugin_detector(plugin_path)
    if name == "heuristic":
        return HeuristicDetector()
    raise ValueError("Unknown detector '%s'. Use --detector-plugin for custom models." % name)


def load_plugin_detector(path: str) -> BaseDetector:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("profiling_detector_plugin", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import detector plugin: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "Detector"):
        raise AttributeError("Detector plugin must define a Detector class.")
    detector = module.Detector()
    if not hasattr(detector, "predict_clip"):
        raise AttributeError("Detector must implement predict_clip(self, clip).")
    if not hasattr(detector, "name"):
        detector.name = os.path.splitext(os.path.basename(path))[0]
    return detector
