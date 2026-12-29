"""profiling_mvp — AV deepfake adversarial robustness profiling framework.

Public API:
  legacy MVP:  load_clip, profile_metrics, apply_stress, run_profile
  v2 extended: run_profile_v2, init_extras, init_proxies, PerceptualTierSystem
"""

__version__ = "0.2.0"

# Legacy MVP (kept exported for back-compat)
from .clip import Clip
from .io import load_clip, read_manifest, save_clip_frames
from .metrics import (
    audio_metrics, evidence_state_delta, external_evidence_state,
    profile_metrics, visual_metrics,
)
from .stress import (
    STRESS_REGISTRY, apply_composed_stress, apply_stress,
)
from .detectors import BaseDetector, HeuristicDetector, load_detector
from .runner import run_profile

# v2 extensions (opt-in; safe to import even if heavy deps missing)
try:
    from .metrics_extras import (
        EXTRA_METRIC_REGISTRY, extras_profile, init_extras,
    )
except ImportError:
    EXTRA_METRIC_REGISTRY = {}
    extras_profile = None
    init_extras = None

try:
    from .sync_proxies import (
        PROXY_REGISTRY, ConvergenceReport, convergence_analysis, init_proxies,
    )
except ImportError:
    PROXY_REGISTRY = {}
    ConvergenceReport = None
    convergence_analysis = None
    init_proxies = None

try:
    from .tiers import (
        Constraint, PerceptualTier, PerceptualTierSystem,
        calibrate_from_benchmark, calibrate_from_distribution,
        load_tier_system, save_tier_system,
    )
except ImportError:
    PerceptualTierSystem = None

try:
    from .stress_extras import (
        EXTRA_STRESS_REGISTRY, register_extra_stress_tests,
    )
except ImportError:
    EXTRA_STRESS_REGISTRY = {}
    register_extra_stress_tests = lambda: None

try:
    from .runner_v2 import run_profile_v2
except ImportError:
    run_profile_v2 = None


__all__ = [
    # legacy MVP
    "Clip", "load_clip", "read_manifest", "save_clip_frames",
    "profile_metrics", "visual_metrics", "audio_metrics",
    "external_evidence_state", "evidence_state_delta",
    "apply_stress", "apply_composed_stress", "STRESS_REGISTRY",
    "BaseDetector", "HeuristicDetector", "load_detector",
    "run_profile",
    # v2 extensions
    "EXTRA_METRIC_REGISTRY", "init_extras", "extras_profile",
    "PROXY_REGISTRY", "init_proxies", "convergence_analysis", "ConvergenceReport",
    "PerceptualTierSystem", "PerceptualTier", "Constraint",
    "calibrate_from_distribution", "calibrate_from_benchmark",
    "load_tier_system", "save_tier_system",
    "EXTRA_STRESS_REGISTRY", "register_extra_stress_tests",
    "run_profile_v2",
]
