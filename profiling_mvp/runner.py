import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml
from tqdm import tqdm

from .detectors import BaseDetector, load_detector
from .io import load_clip, read_manifest, save_clip_frames
from .metrics import evidence_state_delta, profile_metrics
from .stress import apply_composed_stress, apply_stress


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_profile(
    manifest_path: str,
    config_path: str,
    out_dir: str,
    detector_name: str = "heuristic",
    detector_plugin: Optional[str] = None,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config(config_path)
    detector = load_detector(detector_name, detector_plugin)
    max_clips = cfg.get("evaluation", {}).get("max_clips")
    io_cfg = cfg.get("io", {})
    df = read_manifest(
        manifest_path,
        max_clips=max_clips,
        path_map=io_cfg.get("path_map") or None,
    )

    threshold = float(cfg.get("evaluation", {}).get("fake_threshold", 0.5))
    fake_label = int(cfg.get("evaluation", {}).get("fake_label", 1))
    save_attacked = bool(io_cfg.get("save_attacked", False))

    rows: List[Dict[str, Any]] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Profiling clips"):
        try:
            clip = load_clip(
                dict(row),
                max_frames=io_cfg.get("max_frames", 32),
                frame_stride=io_cfg.get("frame_stride", 1),
                image_size=io_cfg.get("image_size"),
            )
            original_score = float(detector.predict_clip(clip))
            original_pred = int(original_score >= threshold)
            original_branches = safe_branch_scores(detector, clip)

            for tier_name, tier_params in cfg.get("tiers", {}).items():
                for stress_cfg in cfg.get("stress_tests", []):
                    stress_name = stress_cfg["name"]
                    compose = stress_cfg.get("compose")
                    start = time.perf_counter()
                    if compose:
                        attacked = apply_composed_stress(clip, compose, tier_params)
                    else:
                        attacked = apply_stress(
                            clip,
                            stress_name,
                            tier_params.get(stress_name, {}),
                        )
                    runtime = time.perf_counter() - start

                    attacked_score = float(detector.predict_clip(attacked))
                    attacked_pred = int(attacked_score >= threshold)
                    attacked_branches = safe_branch_scores(detector, attacked)

                    metrics = profile_metrics(clip, attacked)
                    es_delta = evidence_state_delta(clip, attacked)
                    er_delta = branch_score_delta(original_branches, attacked_branches)

                    is_fake = int(clip.label == fake_label)
                    originally_correct_fake = int(is_fake and original_pred == fake_label)
                    attack_success = int(
                        originally_correct_fake and attacked_pred != fake_label
                    )

                    out_row: Dict[str, Any] = {
                        "clip_id": clip.clip_id,
                        "label": clip.label,
                        "split": clip.meta.get("split"),
                        "fake_type": clip.meta.get("fake_type"),
                        "detector": detector.name,
                        "stress": stress_name,
                        "modality": stress_cfg.get("modality"),
                        "tier": tier_name,
                        "original_score": original_score,
                        "attacked_score": attacked_score,
                        "score_delta": attacked_score - original_score,
                        "original_pred": original_pred,
                        "attacked_pred": attacked_pred,
                        "originally_correct_fake": originally_correct_fake,
                        "attack_success": attack_success,
                        "runtime_sec": runtime,
                    }
                    out_row.update(metrics)
                    out_row.update(es_delta)
                    out_row.update(er_delta)
                    rows.append(out_row)

                    if save_attacked:
                        save_dir = os.path.join(
                            out_dir,
                            "attacked",
                            str(clip.clip_id),
                            str(tier_name),
                            stress_name.replace("+", "_"),
                        )
                        save_clip_frames(attacked, save_dir)
        except Exception as exc:
            rows.append(
                {
                    "clip_id": row.get("clip_id"),
                    "label": row.get("label"),
                    "detector": detector.name,
                    "stress": "__error__",
                    "tier": "__error__",
                    "error": str(exc),
                }
            )

    results = pd.DataFrame(rows)
    results_path = os.path.join(out_dir, "results.csv")
    results.to_csv(results_path, index=False)
    summary = summarize(results)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    return results


def safe_branch_scores(detector: BaseDetector, clip) -> Optional[Dict[str, float]]:
    try:
        scores = detector.branch_scores(clip)
    except Exception:
        scores = None
    return scores


def branch_score_delta(
    before: Optional[Dict[str, float]], after: Optional[Dict[str, float]]
) -> Dict[str, Optional[float]]:
    if not before or not after:
        return {}
    out: Dict[str, Optional[float]] = {}
    for key in sorted(set(before.keys()).union(after.keys())):
        if key in before and key in after:
            out["erint_delta_" + key] = float(after[key] - before[key])
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    ok = results[results["stress"] != "__error__"].copy()
    if ok.empty:
        return pd.DataFrame()
    group_cols = ["detector", "stress", "modality", "tier"]
    agg = {
        "attack_success": "mean",
        "originally_correct_fake": "sum",
        "score_delta": "mean",
        "runtime_sec": "mean",
    }
    for col in [
        "ssim",
        "psnr",
        "audio_snr",
        "hf_ratio_delta",
        "temporal_delta",
        "spectral_centroid_delta",
        "delta_q_freq",
        "delta_q_temporal",
        "delta_q_audio_centroid",
    ]:
        if col in ok.columns:
            agg[col] = "mean"
    summary = ok.groupby(group_cols, dropna=False).agg(agg).reset_index()
    summary = summary.rename(
        columns={
            "attack_success": "asr_on_originally_correct_fake",
            "originally_correct_fake": "n_originally_correct_fake",
        }
    )
    return summary
