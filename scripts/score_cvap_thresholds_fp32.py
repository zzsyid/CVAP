#!/usr/bin/env python3
"""Supplement the standard profiler with FP32-only scoring and transform checks."""

import argparse
import csv
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from profiling_mvp.io import load_clip
from profiling_mvp.metrics import _psnr_no_warning, audio_metrics
from profiling_mvp.stress import apply_stress
from profiling_mvp.stress_extras import register_extra_stress_tests
from xception_visual_artifact_plugin import Detector


def init():
    global detector, config
    import cv2
    cv2.setNumThreads(1)
    register_extra_stress_tests()
    config = yaml.safe_load((ROOT / "configs/cvap_threshold_sensitivity_fp32.yaml").read_text())
    detector = Detector()
    if detector.use_amp:
        raise ValueError("Expected FP32")


def score(task):
    split, row = task
    clip = load_clip(row, max_frames=config["io"]["max_frames"])
    clean = detector.predict_clip_logit(clip)
    results = []
    audio = None
    for tier, params in config["tiers"].items():
        for stress in config["stress_tests"]:
            name = stress["name"]
            if name == "audio_lowpass_matched" and audio is not None:
                # The same 5.5-kHz counterfactual is used for both tiers.
                results.append({**audio, "tier": tier})
                continue
            opts = {**config["stress_defaults"].get(name, {}), **params.get(name, {})}
            view = apply_stress(clip, name, opts)
            result = dict(split=split, sample_id=row["path"], clip_id=clip.clip_id,
                          label=clip.label, tier=tier, stress=name, status="ok",
                          original_logit=clean, attacked_logit=detector.predict_clip_logit(view),
                          psnr=None, delta_q_audio_centroid=None)
            if name == "audio_lowpass_matched":
                result["delta_q_audio_centroid"] = audio_metrics(clip, view)["spectral_centroid_delta"]
                audio = result
            elif split == "V":
                result["psnr"] = np.mean([_psnr_no_warning(a, b) for a, b in zip(clip.frames, view.frames)])
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/cvap_threshold_sensitivity_fp32_v2")
    args = parser.parse_args()
    os.environ["ARTIFACT_DETECTOR_USE_AMP"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    tasks = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, file in [("D", "discovery.csv"), ("V", "validation.csv")]:
        manifest = pd.read_csv(ROOT / "manifests" / file)
        path = args.out_dir / split / "results.csv"
        if path.exists():
            rows = pd.read_csv(path)
            complete = rows.loc[rows.status.eq("ok")].groupby("sample_id").size()
            # Keep a few duplicates to verify numerical agreement with run_profile_v2.
            manifest = manifest[~manifest.path.isin(complete[complete == 6].index[3:])]
        tasks.extend((split, row) for row in manifest.iloc[::-1].to_dict("records"))
    print(f"Scoring {len(tasks)} clips", flush=True)
    with (args.out_dir / "supplement.csv").open("w", newline="") as fp:
        with mp.get_context("spawn").Pool(args.workers, initializer=init) as pool:
            for i, results in enumerate(pool.imap_unordered(score, tasks), 1):
                if i == 1:
                    writer = csv.DictWriter(fp, fieldnames=results[0])
                    writer.writeheader()
                writer.writerows(results)
                fp.flush()
                if i % 20 == 0:
                    print(f"{i}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
