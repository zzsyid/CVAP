"""Perceptual tier system — the architectural fix for the parameter-vs-perception drift.

The old YAML defined tiers as STRESS-TEST PARAMETER SETS:
    low.fingerprint_suppression.cutoff_ratio = 0.12
    low.audio_lowpass.cutoff_hz = 7000

That conflates "how much we changed the input" with "what tier the change is".
TIFS reviewers will ask: why is cutoff_ratio=0.12 the same tier as 7000 Hz?

This module defines tiers as PERCEPTUAL CONSTRAINTS:
    Tier(name="low", constraints=[
        Constraint(metric="lpips", op="<=", value=0.05),       # visual
        Constraint(metric="ssim", op=">=", value=0.95),
        Constraint(metric="arcface_id_cos", op=">=", value=0.92),
        Constraint(metric="pesq_wb",  op=">=", value=3.5),     # audio
        Constraint(metric="stoi",     op=">=", value=0.92),
        Constraint(metric="ecapa_speaker_cos", op=">=", value=0.88),
    ])

Attacks are evaluated POST-HOC against tier membership: an attack belongs
to a tier iff all its constraints are satisfied.

The runner can then ask:
  - "ASR within tier Low for visual stress tests"
  - "ASR within tier Low for audio stress tests"
without assuming cross-modal parameter equivalence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


# ──────────────────────────────────────────────────────────────────────────────
# Constraint primitives
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Constraint:
    metric: str
    op: str           # one of "<=", ">=", "<", ">", "=="
    value: float

    def satisfied(self, observed: Optional[float]) -> Optional[bool]:
        """Return True/False, or None if observed is None / missing."""
        if observed is None or (isinstance(observed, float)
                                and (observed != observed)):  # NaN check
            return None
        if self.op == "<=": return observed <= self.value
        if self.op == ">=": return observed >= self.value
        if self.op == "<":  return observed <  self.value
        if self.op == ">":  return observed >  self.value
        if self.op == "==": return abs(observed - self.value) < 1e-9
        raise ValueError(f"Unknown op: {self.op}")


@dataclass
class PerceptualTier:
    """A perceptual tier defined by content-preservation constraints.

    missing_policy semantics:
      "strict"  (default, paper-safe):
          ALL constraints whose metric appears in `required_metrics` must
          evaluate to True. If any required metric is missing, the tier is
          NOT satisfied. Non-required constraints follow the skip rule.
      "fail":
          Any missing constraint makes the tier fail. Strictest mode.
      "skip":
          Missing constraints are ignored. CAUTION: this allows a clip with
          only one modality's metrics computed to pass a multi-modal tier.
          Provided for back-compat only; do not use for paper experiments.

    required_metrics:
      List of metric names that MUST be present and pass for the tier to be
      satisfied. If None, all constraint metrics are treated as required.
    """

    name: str
    constraints: List[Constraint] = field(default_factory=list)
    missing_policy: str = "strict"
    required_metrics: Optional[List[str]] = None

    def _required_set(self) -> set:
        if self.required_metrics is not None:
            return set(self.required_metrics)
        return {c.metric for c in self.constraints}

    def evaluate(self, metrics: Mapping[str, Optional[float]]
                 ) -> "TierEvaluation":
        details: Dict[str, Optional[bool]] = {}
        for c in self.constraints:
            obs = metrics.get(c.metric, None)
            details[c.metric] = c.satisfied(obs)
        required = self._required_set()
        missing_required = [m for m in required
                            if details.get(m, None) is None]

        if self.missing_policy == "fail":
            ok = (not missing_required) and all(v is True for v in details.values())
        elif self.missing_policy == "strict":
            # required metrics: all must be evaluated AND pass
            req_eval = [details.get(m) for m in required]
            req_ok = (not missing_required) and all(v is True for v in req_eval)
            # non-required metrics: pass if evaluated, ignore if missing
            non_req = [v for k, v in details.items() if k not in required]
            non_req_ok = all((v is True or v is None) for v in non_req)
            ok = req_ok and non_req_ok
        else:  # legacy "skip"
            evaluated = [v for v in details.values() if v is not None]
            ok = all(v is True for v in evaluated) if evaluated else False

        return TierEvaluation(
            tier=self.name, satisfied=ok, details=details,
            missing_required=missing_required,
        )


@dataclass
class TierEvaluation:
    tier: str
    satisfied: bool
    details: Dict[str, Optional[bool]]
    missing_required: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tier_eval__tier": self.tier,
            "tier_eval__satisfied": int(self.satisfied),
            "tier_eval__missing_required": ",".join(self.missing_required),
            **{f"tier_eval__{k}": (None if v is None else int(v))
               for k, v in self.details.items()},
        }


# ──────────────────────────────────────────────────────────────────────────────
# Tier registry + classification
# ──────────────────────────────────────────────────────────────────────────────


class PerceptualTierSystem:
    """Holds an ordered list of tiers from strictest (Low) to loosest (High).

    classify(metrics):
        returns the strictest tier whose constraints are satisfied.
        Returns 'unacceptable' if none satisfied.
    """

    def __init__(self, tiers: List[PerceptualTier],
                 unacceptable_label: str = "unacceptable"):
        # Convention: tiers ordered from strictest → loosest
        # (e.g. ["low", "medium", "high"]).
        self.tiers = tiers
        self.unacceptable_label = unacceptable_label

    def classify(self, metrics: Mapping[str, Optional[float]]) -> str:
        for tier in self.tiers:
            if tier.evaluate(metrics).satisfied:
                return tier.name
        return self.unacceptable_label

    def evaluate_all(self, metrics: Mapping[str, Optional[float]]
                     ) -> Dict[str, TierEvaluation]:
        return {t.name: t.evaluate(metrics) for t in self.tiers}

    @classmethod
    def from_yaml_dict(cls, data: Mapping[str, Any]) -> "PerceptualTierSystem":
        """Parse from a YAML dict shaped like:

        perceptual_tiers:
          missing_policy: strict      # strict | fail | skip
          required_metrics:           # global list (used unless tier overrides)
            - lpips_vgg
            - arcface_id_cos
            - pesq_wb
            - ecapa_speaker_cos
          order: [low, medium, high]
          definitions:
            low:
              - {metric: lpips_vgg,        op: "<=", value: 0.05}
              - {metric: arcface_id_cos,   op: ">=", value: 0.92}
              - {metric: pesq_wb,          op: ">=", value: 3.5}
              - {metric: ecapa_speaker_cos, op: ">=", value: 0.88}
              ...
        """
        missing_policy = data.get("missing_policy", "strict")
        order = data.get("order", [])
        definitions = data.get("definitions", {})
        global_required = data.get("required_metrics", None)
        per_tier_required = data.get("per_tier_required_metrics", {})

        tiers: List[PerceptualTier] = []
        for name in order:
            constraints_raw = definitions.get(name, [])
            constraints = [
                Constraint(metric=c["metric"], op=c["op"], value=float(c["value"]))
                for c in constraints_raw
            ]
            required = per_tier_required.get(name, global_required)
            tiers.append(PerceptualTier(
                name=name, constraints=constraints,
                missing_policy=missing_policy,
                required_metrics=list(required) if required is not None else None,
            ))
        return cls(tiers=tiers,
                   unacceptable_label=data.get("unacceptable_label", "unacceptable"))

    def to_yaml_dict(self) -> Dict[str, Any]:
        return {
            "missing_policy": self.tiers[0].missing_policy if self.tiers else "strict",
            "order": [t.name for t in self.tiers],
            "unacceptable_label": self.unacceptable_label,
            "per_tier_required_metrics": {
                t.name: list(t.required_metrics)
                for t in self.tiers if t.required_metrics is not None
            },
            "definitions": {
                t.name: [
                    {"metric": c.metric, "op": c.op, "value": c.value}
                    for c in t.constraints
                ]
                for t in self.tiers
            },
        }


# ──────────────────────────────────────────────────────────────────────────────
# Calibration: derive tier thresholds from pilot data
# ──────────────────────────────────────────────────────────────────────────────


# Higher value = MORE preserved (use lower-bound constraint with ">=")
PRESERVED_HIGH = {
    "ssim", "psnr", "arcface_id_cos", "ecapa_speaker_cos",
    "pesq_wb", "stoi", "audio_snr",
}
# Lower value = MORE preserved (use upper-bound constraint with "<=")
PRESERVED_LOW = {
    "lpips_vgg", "whisper_wer", "duration_delta",
    "hf_ratio_delta", "temporal_delta", "spectral_centroid_delta",
}


def calibrate_from_distribution(
    metric_values: Mapping[str, List[float]],
    quantiles: tuple = (0.25, 0.50, 0.75),
    tier_names: tuple = ("low", "medium", "high"),
) -> PerceptualTierSystem:
    """Build tier thresholds from observed metric distributions over pilot data.

    For PRESERVED_HIGH metrics:
      low_min  = quantile(1 - q[0])    # only top-quartile preserved → Low
      medium_min = quantile(1 - q[1])
      high_min = quantile(1 - q[2])
    For PRESERVED_LOW metrics, mirrored.
    """
    assert len(quantiles) == len(tier_names) == 3
    tier_constraints: Dict[str, List[Constraint]] = {n: [] for n in tier_names}

    def _q(vals: List[float], p: float) -> float:
        if not vals: return float("nan")
        s = sorted(vals)
        k = (len(s) - 1) * p
        lo = int(k); hi = min(lo + 1, len(s) - 1)
        return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)

    for metric, vals in metric_values.items():
        if not vals:
            continue
        if metric in PRESERVED_HIGH:
            thrs = [_q(vals, 1 - q) for q in quantiles]
            for name, thr in zip(tier_names, thrs):
                tier_constraints[name].append(
                    Constraint(metric=metric, op=">=", value=thr))
        elif metric in PRESERVED_LOW:
            thrs = [_q(vals, q) for q in quantiles]
            for name, thr in zip(tier_names, thrs):
                tier_constraints[name].append(
                    Constraint(metric=metric, op="<=", value=thr))
    tiers = [PerceptualTier(name=n, constraints=tier_constraints[n])
             for n in tier_names]
    return PerceptualTierSystem(tiers=tiers)


def calibrate_from_benchmark(
    rows: List[Mapping[str, Any]],
    benchmark_col: str = "perturbation_strength_level",
    levels: tuple = ("low", "medium", "high"),
) -> PerceptualTierSystem:
    """Build tier thresholds from controlled perturbations of known strength.

    rows: each is a dict containing benchmark_col and the metric columns.
    For each metric, compute the mean at each benchmark level. The threshold
    between two adjacent tiers is set to the midpoint of the two means.
    """
    # gather per-metric, per-level values
    per: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        lvl = str(r.get(benchmark_col, "")).lower()
        if lvl not in levels:
            continue
        for k, v in r.items():
            if k in (benchmark_col, "clip_id", "orig_path", "pert_path"):
                continue
            try:
                vv = float(v)
            except (ValueError, TypeError):
                continue
            per.setdefault(k, {}).setdefault(lvl, []).append(vv)

    tier_constraints: Dict[str, List[Constraint]] = {n: [] for n in levels}
    for metric, by_lvl in per.items():
        means = {l: (sum(v) / len(v)) for l, v in by_lvl.items() if v}
        if len(means) < 2:
            continue
        sorted_levels = [l for l in levels if l in means]
        # for each adjacent pair, midpoint is the dividing threshold
        for i, lvl in enumerate(sorted_levels):
            if i + 1 < len(sorted_levels):
                next_lvl = sorted_levels[i + 1]
                mid = (means[lvl] + means[next_lvl]) / 2.0
            else:
                mid = means[lvl]
            if metric in PRESERVED_HIGH:
                tier_constraints[lvl].append(
                    Constraint(metric=metric, op=">=", value=mid))
            elif metric in PRESERVED_LOW:
                tier_constraints[lvl].append(
                    Constraint(metric=metric, op="<=", value=mid))
    tiers = [PerceptualTier(name=n, constraints=tier_constraints[n])
             for n in levels]
    return PerceptualTierSystem(tiers=tiers)


# ──────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ──────────────────────────────────────────────────────────────────────────────


def save_tier_system(system: PerceptualTierSystem, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = system.to_yaml_dict()
    try:
        import yaml
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, indent=2)
    except ImportError:
        p = p.with_suffix(".json")
        with p.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def load_tier_system(path: str) -> PerceptualTierSystem:
    p = Path(path)
    if p.suffix.lower() in (".yml", ".yaml"):
        import yaml
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
    return PerceptualTierSystem.from_yaml_dict(data)
