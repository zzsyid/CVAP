"""Extended runner with: extras metrics + sync proxies + perceptual tiers + parallel + resume.

Why a new file (runner_v2.py) instead of modifying runner.py:
  - Keep the old MVP pipeline working unchanged (back-compat for any existing
    user scripts).
  - Make the new behaviour opt-in via a separate entrypoint.

Use cases:
  - Stage-1 pilot:    run_v2(... include_extras=False, include_proxies=False)
                      (cheap; gives ASR + basic metrics for sanity)
  - Stage-2 main:     run_v2(... include_extras=True, include_proxies=True,
                              perceptual_tier_path="...yaml")
                      (full content-preservation + 3-proxy sync + post-hoc tier)

Output:
  results.csv with one row per (clip, stress, tier) including:
    - original_score, attacked_score, score_delta, attack_success
    - basic metrics (ssim, psnr, ...) from metrics.py
    - extras (arcface_id_cos, lpips_vgg, pesq_wb, stoi, ...) if enabled
    - sync proxies (signal_corr_delta, syncnet_conf_delta, ...) if enabled
    - sync_agreement, sync_disrupted (if proxies enabled)
    - perceptual_tier_observed (if tier system provided)
    - tier_eval__satisfied (per declared tier)
    - er_int_delta_*  (detector branch deltas)
    - runtime_sec, status, error

  summary.csv aggregated by (detector, stress, modality, tier_declared)
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .clip import Clip
from .detectors import BaseDetector, load_detector
from .io import load_clip, read_manifest, save_clip_frames
from .metrics import evidence_state_delta, profile_metrics
from .metrics_extras import EXTRA_METRIC_REGISTRY, init_extras, extras_profile
from .stress import apply_composed_stress, apply_stress
from .stress_extras import (
    STRESS_REQUIRES_GRAD_DETECTOR,
    apply_stress_with_context,
    register_extra_stress_tests,
)
from .sync_proxies import (
    PROXY_REGISTRY, convergence_analysis, init_proxies,
)
from .tiers import PerceptualTierSystem, load_tier_system


# ──────────────────────────────────────────────────────────────────────────────
# CSV row helpers (for resume)
# ──────────────────────────────────────────────────────────────────────────────


def _row_key(clip_id: str, stress: str, tier: str) -> str:
    return f"{clip_id}|{stress}|{tier}"


def _sample_identity(row: Dict[str, Any]) -> str:
    for key in ("sample_id", "path", "clip_id"):
        value = row.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return ""

def _expand_config_value(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    if isinstance(value, dict):
        return {k: _expand_config_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_config_value(v) for v in value]
    return value



def _load_done_keys(out_path: Path) -> set:
    if not out_path.exists():
        return set()
    done = set()
    with out_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            identity = _sample_identity(r)
            if r.get("status", "ok") == "ok" and identity:
                done.add(_row_key(identity, r.get("stress", ""), r.get("tier", "")))
    return done


def _compact_results(results: pd.DataFrame) -> pd.DataFrame:
    """Drop stale legacy rows after reruns while preserving distinct samples.

    Historical runs used clip_id-only identity and could leave behind old
    path-less error rows after a later rerun wrote richer rows with sample_id/path.
    We preserve all distinct identifiable samples, and only drop a path-less
    legacy row when a richer row exists for the same (detector, clip_id, stress, tier).
    """
    if results.empty:
        return results

    df = results.copy().reset_index(drop=True)
    for col in ("sample_id", "path", "clip_id", "stress", "tier", "detector"):
        if col not in df.columns:
            df[col] = ""
    for col in ("sample_id", "path", "clip_id", "stress", "tier", "detector"):
        df[col] = df[col].fillna("").astype(str)

    sample_series = df["sample_id"].astype(str).str.strip()
    path_series = df["path"].astype(str).str.strip()
    df["__identity"] = sample_series.where(
        sample_series.ne("") & sample_series.ne("nan"),
        path_series.where(path_series.ne("") & path_series.ne("nan"), ""),
    )
    df["__has_rich_identity"] = df["__identity"].astype(str).str.len() > 0
    df["__has_path"] = path_series.ne("") & path_series.ne("nan")
    df["__legacy_group"] = (
        df["detector"] + "|" + df["clip_id"] + "|" + df["stress"] + "|" + df["tier"]
    )

    identifiable = df[df["__has_rich_identity"]].copy()
    identifiable = identifiable.drop_duplicates(
        subset=["detector", "stress", "tier", "__identity"], keep="last"
    )
    rich_legacy_groups = set(
        identifiable.loc[identifiable["__has_path"], "__legacy_group"].tolist()
    )

    legacy_only = df[~df["__has_rich_identity"]].copy()
    if rich_legacy_groups:
        legacy_only = legacy_only[
            ~legacy_only["__legacy_group"].isin(rich_legacy_groups)
        ].copy()
    legacy_only = legacy_only.drop_duplicates(
        subset=["detector", "stress", "tier", "clip_id"], keep="last"
    )

    compacted = pd.concat([identifiable, legacy_only], ignore_index=True, sort=False)
    compacted = compacted.sort_index()
    return compacted.drop(
        columns=["__identity", "__has_rich_identity", "__has_path", "__legacy_group"],
        errors="ignore",
    )


def _resolve_stress_params(
    tier_params: Dict[str, Any],
    stress_name: str,
    stress_defaults: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Merge global stress defaults with tier-local params for one stress."""
    merged: Dict[str, Any] = {}
    if stress_defaults and isinstance(stress_defaults.get(stress_name), dict):
        merged.update(deepcopy(stress_defaults[stress_name]))
    local = tier_params.get(stress_name, {})
    if isinstance(local, dict):
        merged.update(deepcopy(local))
    return _expand_config_value(merged)


def _append_rows(out_path: Path, rows: List[Dict[str, Any]]) -> None:
    """Append rows to a CSV, safely handling schema growth across runs.

    If new rows introduce columns not present in the existing header, the
    CSV is REWRITTEN with the unioned header (preserving all previous rows)
    so the file always parses cleanly.
    """
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    new_keys_in_rows: List[str] = []
    for r in rows:
        for k in r:
            if k not in new_keys_in_rows:
                new_keys_in_rows.append(k)

    if not out_path.exists():
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=new_keys_in_rows)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in new_keys_in_rows})
        return

    # File exists — load current header
    with out_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            existing_header = next(reader)
        except StopIteration:
            existing_header = []

    new_only = [k for k in new_keys_in_rows if k not in existing_header]
    if not new_only:
        # Schema unchanged → simple append
        with out_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=existing_header)
            for r in rows:
                w.writerow({k: r.get(k, "") for k in existing_header})
        return

    # Schema grew → safe rewrite preserving all old rows
    print(f"[runner_v2] schema grew by {len(new_only)} columns; "
          f"rewriting {out_path.name} with unioned header")
    union_header = list(existing_header) + new_only
    with out_path.open("r", newline="", encoding="utf-8") as f:
        old_rows = list(csv.DictReader(f))
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=union_header)
        w.writeheader()
        for r in old_rows:
            w.writerow({k: r.get(k, "") for k in union_header})
        for r in rows:
            w.writerow({k: r.get(k, "") for k in union_header})
    os.replace(tmp_path, out_path)


# ──────────────────────────────────────────────────────────────────────────────
# Per-clip worker
# ──────────────────────────────────────────────────────────────────────────────


_WORKER_STATE: Dict[str, Any] = {}


def _parse_worker_devices(default_device: str) -> List[str]:
    raw = os.environ.get("PROFILE_GPU_DEVICES", "").strip()
    if not raw:
        return [str(default_device)]
    devices = [x.strip() for x in raw.split(",") if x.strip()]
    return devices or [str(default_device)]


def _assign_worker_device(default_device: str) -> str:
    devices = _parse_worker_devices(default_device)
    if len(devices) == 1:
        return str(devices[0])
    ident = getattr(mp.current_process(), "_identity", ()) or ()
    worker_idx = (int(ident[0]) - 1) if ident else 0
    return str(devices[worker_idx % len(devices)])


def _bind_detector_envs(device: str) -> None:
    for name in (
        "SYNCHFORMER_DEVICE",
        "SYNCHFORMER_AVHUBERT_DEVICE",
        "ARTIFACT_DETECTOR_DEVICE",
        "AVH_DETECTOR_DEVICE",
        "AVFF_DETECTOR_DEVICE",
    ):
        os.environ[name] = str(device)


def _worker_init(detector_name: str,
                 detector_plugin: Optional[str],
                 extras_names: List[str],
                 proxies_names: List[str],
                 proxy_options: Optional[Dict[str, Any]],
                 perceptual_tier_path: Optional[str],
                 device: str) -> None:
    """One-time setup per worker process."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    register_extra_stress_tests()
    worker_device = _assign_worker_device(device)
    _bind_detector_envs(worker_device)
    state = _WORKER_STATE
    state["worker_device"] = worker_device
    state["detector"] = load_detector(detector_name, detector_plugin)
    state["extras"] = init_extras(extras_names, device=worker_device) if extras_names else {}
    state["proxies"] = (
        init_proxies(proxies_names, device=worker_device, **(proxy_options or {}))
        if proxies_names else {}
    )
    state["tier_system"] = (load_tier_system(perceptual_tier_path)
                            if perceptual_tier_path else None)


def _safe_branch_scores(detector: BaseDetector, clip: Clip
                        ) -> Optional[Dict[str, float]]:
    try:
        return detector.branch_scores(clip)
    except Exception:
        return None


def _safe_logit(detector: BaseDetector, clip: Clip) -> Optional[float]:
    logit = float(detector.predict_clip_logit(clip))
    if not np.isfinite(logit):
        raise ValueError("Expected a finite detector logit")
    return logit


def _branch_delta(before: Optional[Dict[str, float]],
                  after: Optional[Dict[str, float]]
                  ) -> Dict[str, Optional[float]]:
    if not before or not after:
        return {}
    return {f"erint_delta_{k}": float(after[k] - before[k])
            for k in sorted(set(before) & set(after))}


def _flatten_tier_evaluations(
    evaluations: Dict[str, Any],
) -> Dict[str, Any]:
    """Flatten TierEvaluation objects into CSV-friendly columns.

    We keep one set of columns per evaluated perceptual tier so downstream
    analysis can tell:
      - whether a tier was satisfied
      - which required metrics were missing
      - which individual constraints passed/failed
    """
    out: Dict[str, Any] = {}
    for tier_name_eval, ev in evaluations.items():
        out[f"tier_eval__{tier_name_eval}_satisfied"] = int(ev.satisfied)
        out[f"tier_eval__{tier_name_eval}_missing_required"] = ",".join(
            ev.missing_required
        )
        for metric_name, status in ev.details.items():
            key = f"tier_eval__{tier_name_eval}__{metric_name}"
            out[key] = None if status is None else int(status)
    return out


def _process_clip(args: Tuple[
    Dict[str, Any],
    Dict[str, Any],
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
    Dict[str, Dict[str, Any]],
]
                  ) -> List[Dict[str, Any]]:
    """Worker function. Args: (row, io_cfg, stress_cfgs, tier_params_by_name).
    """
    row, io_cfg, stress_cfgs, tier_params, stress_defaults = args
    detector: BaseDetector = _WORKER_STATE["detector"]
    extras = _WORKER_STATE["extras"]
    proxies = _WORKER_STATE["proxies"]
    tier_system: Optional[PerceptualTierSystem] = _WORKER_STATE["tier_system"]

    out_rows: List[Dict[str, Any]] = []
    try:
        clip = load_clip(
            row,
            max_frames=io_cfg.get("max_frames", 32),
            frame_stride=io_cfg.get("frame_stride", 1),
            image_size=io_cfg.get("image_size"),
        )
        sample_id = (
            clip.meta.get("sample_id")
            or row.get("sample_id")
            or row.get("path")
            or clip.clip_id
        )
        split = clip.meta.get("split", row.get("split"))
        fake_type = clip.meta.get("fake_type", row.get("fake_type"))
        path_value = clip.meta.get("path") or row.get("path")
        original_score = float(detector.predict_clip(clip))
        original_logit = _safe_logit(detector, clip)
        threshold = float(io_cfg.get("fake_threshold", 0.5))
        fake_label = int(io_cfg.get("fake_label", 1))
        original_pred = int(original_score >= threshold)
        original_branches = _safe_branch_scores(detector, clip)

        for tier_name, params in tier_params.items():
            for sc in stress_cfgs:
                stress_name = sc["name"]
                stress_params = _resolve_stress_params(
                    params, stress_name, stress_defaults
                )
                start = time.perf_counter()
                try:
                    if sc.get("compose"):
                        composed_params = {
                            name: _resolve_stress_params(
                                params, name, stress_defaults
                            )
                            for name in sc["compose"]
                        }
                        attacked = apply_composed_stress(
                            clip, sc["compose"], composed_params
                        )
                    elif stress_name in STRESS_REQUIRES_GRAD_DETECTOR:
                        attacked = apply_stress_with_context(
                            clip, stress_name, stress_params,
                            detector=detector,
                        )
                    else:
                        attacked = apply_stress(clip, stress_name, stress_params)
                except Exception as exc:
                    out_rows.append({
                        "sample_id": sample_id,
                        "clip_id": clip.clip_id,
                        "label": clip.label,
                        "split": split,
                        "fake_type": fake_type,
                        "path": path_value,
                        "detector": detector.name,
                        "stress": stress_name,
                        "modality": sc.get("modality"),
                        "tier": tier_name,
                        "status": "stress_error",
                        "error": f"{exc.__class__.__name__}: {exc}",
                        "runtime_sec": time.perf_counter() - start,
                    })
                    continue
                runtime = time.perf_counter() - start

                attacked_score = float(detector.predict_clip(attacked))
                attacked_logit = _safe_logit(detector, attacked)
                attacked_pred = int(attacked_score >= threshold)
                attacked_branches = _safe_branch_scores(detector, attacked)

                # basic metrics
                basic = profile_metrics(clip, attacked)
                es = evidence_state_delta(clip, attacked)
                er = _branch_delta(original_branches, attacked_branches)

                # extras
                extras_dict = extras_profile(clip, attacked, extras) if extras else {}

                # sync proxies
                if proxies:
                    conv = convergence_analysis(clip, attacked, proxies)
                    proxy_dict = conv.as_dict()
                else:
                    proxy_dict = {}

                # tier evaluation
                tier_eval_dict: Dict[str, Any] = {}
                tier_observed: Optional[str] = None
                if tier_system:
                    all_metrics = {**basic, **extras_dict}
                    tier_observed = tier_system.classify(all_metrics)
                    tier_eval_dict = _flatten_tier_evaluations(
                        tier_system.evaluate_all(all_metrics)
                    )

                is_fake = int(clip.label == fake_label)
                originally_correct_fake = int(is_fake and original_pred == fake_label)
                attack_success = int(originally_correct_fake and
                                     attacked_pred != fake_label)

                rec = {
                    "sample_id": sample_id,
                    "clip_id": clip.clip_id,
                    "label": clip.label,
                    "split": split,
                    "fake_type": fake_type,
                    "path": path_value,
                    "detector": detector.name,
                    "stress": stress_name,
                    "modality": sc.get("modality"),
                    "tier": tier_name,
                    "tier_observed": tier_observed,
                    "sync_normalization_mode": attacked.meta.get(
                        "sync_normalization_mode"
                    ),
                    "original_score": original_score,
                    "original_logit": original_logit,
                    "attacked_score": attacked_score,
                    "attacked_logit": attacked_logit,
                    "score_delta": attacked_score - original_score,
                    "logit_delta": (
                        (attacked_logit - original_logit)
                        if attacked_logit is not None and original_logit is not None
                        else None
                    ),
                    "original_pred": original_pred,
                    "attacked_pred": attacked_pred,
                    "originally_correct_fake": originally_correct_fake,
                    "attack_success": attack_success,
                    "runtime_sec": runtime,
                    "status": "ok",
                    "error": "",
                }
                rec.update(basic)
                rec.update(es)
                rec.update(er)
                rec.update(extras_dict)
                rec.update(proxy_dict)
                rec.update(tier_eval_dict)
                out_rows.append(rec)
    except Exception as exc:
        out_rows.append({
            "sample_id": row.get("sample_id") or row.get("path") or row.get("clip_id"),
            "clip_id": row.get("clip_id"),
            "label": row.get("label"),
            "split": row.get("split"),
            "fake_type": row.get("fake_type"),
            "path": row.get("path"),
            "status": "load_error",
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc()[-500:],
        })
    return out_rows


# ──────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────────────────────────────────────


def run_profile_v2(
    manifest_path: str,
    config_path: str,
    out_dir: str,
    detector_name: str = "heuristic",
    detector_plugin: Optional[str] = None,
    include_extras: bool = False,
    include_proxies: bool = False,
    perceptual_tier_path: Optional[str] = None,
    num_workers: int = 1,
    resume: bool = False,
    save_every: int = 20,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    io_cfg = cfg.get("io", {})
    io_cfg["fake_label"] = cfg.get("evaluation", {}).get("fake_label", 1)
    io_cfg["fake_threshold"] = cfg.get("evaluation", {}).get("fake_threshold", 0.5)
    max_clips = cfg.get("evaluation", {}).get("max_clips")

    extras_names = cfg.get("extras_metrics", []) if include_extras else []
    proxies_names = cfg.get("sync_proxies", []) if include_proxies else []
    proxy_options: Dict[str, Any] = cfg.get("sync_proxy_options", {}) or {}
    for key, value in list(proxy_options.items()):
        if isinstance(value, str):
            proxy_options[key] = os.path.expanduser(os.path.expandvars(value))
    tier_params: Dict[str, Dict[str, Any]] = cfg.get("tiers", {})
    stress_cfgs: List[Dict[str, Any]] = cfg.get("stress_tests", [])
    stress_defaults: Dict[str, Dict[str, Any]] = cfg.get("stress_defaults", {})
    device = cfg.get("device", "cuda:0")

    df = read_manifest(manifest_path, max_clips=max_clips,
                       path_map=io_cfg.get("path_map") or None)
    rows_in = [dict(r) for _, r in df.iterrows()]

    out_path = Path(out_dir) / "results.csv"
    done_keys = _load_done_keys(out_path) if resume else set()
    if done_keys:
        print(f"Resume: {len(done_keys)} (sample, stress, tier) rows already done")

    # Filter clips that have ANY pending work
    pending_rows = []
    for r in rows_in:
        identity = _sample_identity(r)
        if not identity:
            pending_rows.append(r)
            continue
        any_pending = False
        for tier_name in tier_params:
            for sc in stress_cfgs:
                if _row_key(identity, sc["name"], tier_name) not in done_keys:
                    any_pending = True
                    break
            if any_pending:
                break
        if any_pending:
            pending_rows.append(r)
    print(f"Processing {len(pending_rows)} of {len(rows_in)} clips")

    nw = max(1, int(num_workers))
    new_rows: List[Dict[str, Any]] = []
    buffer: List[Dict[str, Any]] = []

    work_items = [
        (r, io_cfg, stress_cfgs, tier_params, stress_defaults) for r in pending_rows
    ]

    def _flush():
        nonlocal buffer
        if buffer:
            _append_rows(out_path, buffer)
            buffer.clear()

    if nw == 1:
        _worker_init(detector_name, detector_plugin, extras_names,
                     proxies_names, proxy_options, perceptual_tier_path, device)
        for w in tqdm(work_items, desc="Profiling clips"):
            rows = _process_clip(w)
            # filter rows already done
            identity = _sample_identity(w[0])
            rows = [r for r in rows
                    if _row_key(identity, r.get("stress",""), r.get("tier","")) not in done_keys]
            new_rows.extend(rows)
            buffer.extend(rows)
            if len(buffer) >= save_every:
                _flush()
        _flush()
    else:
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=nw,
            initializer=_worker_init,
            initargs=(detector_name, detector_plugin, extras_names,
                      proxies_names, proxy_options, perceptual_tier_path, device),
        ) as pool:
            for rows in tqdm(pool.imap_unordered(_process_clip, work_items, chunksize=1),
                             total=len(work_items), desc="Profiling clips"):
                if not rows:
                    continue
                identity = _sample_identity(rows[0])
                rows = [r for r in rows
                        if _row_key(identity, r.get("stress",""), r.get("tier","")) not in done_keys]
                new_rows.extend(rows)
                buffer.extend(rows)
                if len(buffer) >= save_every:
                    _flush()
        _flush()

    print(f"Wrote {len(new_rows)} new rows to {out_path}")

    # rebuild summaries
    if out_path.exists():
        full = pd.read_csv(out_path, low_memory=False)
        compacted = _compact_results(full)
        if len(compacted) != len(full):
            compacted.to_csv(out_path, index=False)
        full = compacted
        summary_declared = _summarize(full, group_by_tier_col="tier")
        summary_declared.to_csv(Path(out_dir) / "summary.csv", index=False)
        # Always emit the perceptual-tier summary too when available; this is
        # the one that answers the paper's central question.
        if "tier_observed" in full.columns and full["tier_observed"].notna().any():
            summary_perc = _summarize(full, group_by_tier_col="tier_observed")
            summary_perc.to_csv(
                Path(out_dir) / "summary_by_perceptual_tier.csv", index=False)
        return full
    return pd.DataFrame(new_rows)


def _summarize(results: pd.DataFrame, group_by_tier_col: str = "tier"
               ) -> pd.DataFrame:
    """Aggregate results by (detector, stress, modality, <tier_col>).

    Pass group_by_tier_col="tier"            for the DECLARED parameter tier.
    Pass group_by_tier_col="tier_observed"   for the OBSERVED perceptual tier
                                              (only meaningful when perceptual
                                              tier system is provided).
    """
    if results.empty:
        return pd.DataFrame()
    ok = results[results.get("status", "ok") == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()
    if group_by_tier_col not in ok.columns:
        ok[group_by_tier_col] = None
    group_cols = ["detector", "stress", "modality", group_by_tier_col]
    agg: Dict[str, Any] = {
        "attack_success": "sum",
        "originally_correct_fake": "sum",
        "score_delta": "mean",
        "logit_delta": "mean",
        "runtime_sec": "mean",
    }
    optional_cols = [
        "ssim", "psnr", "audio_snr",
        "hf_ratio_delta", "temporal_delta", "spectral_centroid_delta",
        "delta_q_freq", "delta_q_temporal", "delta_q_audio_centroid",
        "arcface_id_cos", "ecapa_speaker_cos", "lpips_vgg",
        "pesq_wb", "stoi", "whisper_wer",
        "signal_corr_delta", "syncnet_conf_delta", "avhubert_cos_delta",
        "sync_agreement", "sync_disrupted",
    ]
    for col in optional_cols:
        if col in ok.columns:
            agg[col] = "mean"
    summary = ok.groupby(group_cols, dropna=False).agg(agg).reset_index()
    denom = pd.to_numeric(summary["originally_correct_fake"], errors="coerce")
    numer = pd.to_numeric(summary["attack_success"], errors="coerce")
    summary["attack_success"] = numer.div(denom.where(denom.ne(0)))
    summary = summary.rename(columns={
        "attack_success": "asr_on_originally_correct_fake",
        "originally_correct_fake": "n_originally_correct_fake",
    })
    return summary
