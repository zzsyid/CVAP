#!/usr/bin/env python3
"""Materialize aligned clean, probe, and matched-control views for CVAP-R."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profiling_mvp.io import load_clip, read_manifest  # noqa: E402
from profiling_mvp.metrics_extras import (  # noqa: E402
    _frames_uint8,
    _write_audio_temp,
    _write_video_temp,
)
from profiling_mvp.stress import apply_stress  # noqa: E402
from profiling_mvp.stress_extras import register_extra_stress_tests  # noqa: E402


CONTROL_MAP = {
    "fingerprint_suppression": "random_gaussian_visual",
    "audio_lowpass": "random_gaussian_audio",
    "sync_normalization": "sync_artifact_matched_control",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target-probe", required=True, choices=sorted(CONTROL_MAP))
    parser.add_argument(
        "--control-probe",
        default=None,
        help="Override the default same-modality control, e.g. for an orthogonal counterfactual.",
    )
    parser.add_argument("--tier", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--formal-config", required=True)
    parser.add_argument("--control-config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=125)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else ROOT / value


def _read_yaml(path: str | Path) -> Dict[str, Any]:
    payload = yaml.safe_load(_resolve(path).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def _params(config: Dict[str, Any], tier: str, stress: str) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    defaults = (config.get("stress_defaults") or {}).get(stress)
    if isinstance(defaults, dict):
        params.update(deepcopy(defaults))
    tier_values = ((config.get("tiers") or {}).get(tier) or {}).get(stress)
    if isinstance(tier_values, dict):
        params.update(deepcopy(tier_values))
    return _expand(params)


def _safe_name(value: object) -> str:
    chars = []
    for char in str(value):
        chars.append(char if char.isalnum() or char in {"-", "_", "."} else "_")
    return "".join(chars).strip("._") or "unknown"


def _write_view(clip, path: Path, fps: float, resume: bool) -> None:
    if resume and path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = _write_video_temp(clip, fps=fps)
    if temp_path is None:
        temp_path = _write_video_temp_cv2(clip, fps=fps)
    if temp_path is None:
        raise RuntimeError(f"Could not serialize view {clip.clip_id}")
    try:
        if path.exists():
            path.unlink()
        shutil.move(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _write_video_temp_cv2(clip, fps: float) -> Optional[str]:
    """Fallback for environments where imageio selects an incompatible backend."""
    import cv2

    frames = _frames_uint8(clip)
    if frames is None or len(frames) == 0:
        return None
    fd_video, video_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd_video)
    writer = None
    audio_path = None
    output_path = None
    try:
        height, width = frames.shape[1:3]
        writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            return None
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        writer = None

        if clip.audio is None or clip.sample_rate is None:
            return video_path
        audio_path = _write_audio_temp(clip)
        if audio_path is None:
            return video_path
        fd_output, output_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd_output)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-i",
                audio_path,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                output_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.remove(video_path)
        video_path = ""
        return output_path
    except Exception:
        return None
    finally:
        if writer is not None:
            writer.release()
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)
        if video_path and output_path and os.path.exists(video_path):
            os.remove(video_path)


def _ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _flat_row(
    source_row: pd.Series,
    source_clip_id: str,
    view: str,
    view_id: str,
    path: Path,
    target_probe: str,
    control_probe: str,
    tier: str,
) -> Dict[str, Any]:
    return {
        "clip_id": view_id,
        "sample_id": f"{source_row.get('sample_id', source_row.get('path'))}|{view}",
        "path": str(path),
        "label": int(source_row.get("label")),
        "fake_type": source_row.get("fake_type", source_row.get("type", "")),
        "dataset": source_row.get("dataset", source_row.get("source_dataset", "FakeAVCeleb")),
        "source_id": source_row.get("source_id", ""),
        "source_clip_id": source_clip_id,
        "source_path": source_row.get("path"),
        "view": view,
        "target_probe": target_probe,
        "control_probe": control_probe,
        "tier": tier,
        "xavdt_feature_id": view_id,
        "xavdt_model_id": f"cvap_r_{target_probe}_{tier}_{view}",
    }


def main() -> None:
    args = parse_args()
    register_extra_stress_tests()

    formal_config = _read_yaml(args.formal_config)
    control_config = _read_yaml(args.control_config)
    control_probe = args.control_probe or CONTROL_MAP[args.target_probe]
    target_params = _params(formal_config, args.tier, args.target_probe)
    control_params = _params(control_config, args.tier, control_probe)
    if not target_params:
        raise KeyError(f"No parameters found for {args.target_probe}/{args.tier}")
    if not control_params:
        raise KeyError(f"No parameters found for {control_probe}/{args.tier}")

    source = read_manifest(str(_resolve(args.manifest)))
    if args.max_clips is not None:
        source = source.head(args.max_clips).copy()

    out_dir = _resolve(args.out_dir)
    views_csv = out_dir / "repair_views.csv"
    flat_csv = out_dir / "repair_views_flat.csv"
    status_csv = out_dir / "materialize_status.csv"
    rows: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []
    started = time.perf_counter()

    for index, source_row in source.reset_index(drop=True).iterrows():
        source_clip_id = str(source_row.get("clip_id"))
        safe_id = _safe_name(source_clip_id)
        started_item = time.perf_counter()
        clean_id = f"{source_clip_id}_cvapr_clean"
        probe_id = f"{source_clip_id}_cvapr_{args.target_probe}_{args.tier}"
        control_id = f"{source_clip_id}_cvapr_{control_probe}_{args.tier}"
        clean_path = out_dir / "videos" / "clean" / f"{safe_id}.mp4"
        probe_path = out_dir / "videos" / "probe" / f"{safe_id}.mp4"
        control_path = out_dir / "videos" / "control" / f"{safe_id}.mp4"
        try:
            complete_triplet = all(_ready(path) for path in (clean_path, probe_path, control_path))
            if not (args.resume and complete_triplet):
                clip = load_clip(
                    source_row,
                    max_frames=args.max_frames,
                    frame_stride=args.frame_stride,
                    image_size=args.image_size,
                )
                probe = apply_stress(clip, args.target_probe, target_params)
                control = apply_stress(clip, control_probe, control_params)
                _write_view(clip, clean_path, args.fps, args.resume)
                _write_view(probe, probe_path, args.fps, args.resume)
                _write_view(control, control_path, args.fps, args.resume)

            rows.append({
                "source_clip_id": source_clip_id,
                "source_id": source_row.get("source_id", ""),
                "sample_id": source_row.get("sample_id", source_row.get("path")),
                "source_path": source_row.get("path"),
                "label": int(source_row.get("label")),
                "fake_type": source_row.get("fake_type", source_row.get("type", "")),
                "dataset": source_row.get("dataset", source_row.get("source_dataset", "FakeAVCeleb")),
                "target_probe": args.target_probe,
                "control_probe": control_probe,
                "tier": args.tier,
                "clean_clip_id": clean_id,
                "clean_path": str(clean_path),
                "probe_clip_id": probe_id,
                "probe_path": str(probe_path),
                "control_clip_id": control_id,
                "control_path": str(control_path),
            })
            flat_rows.extend([
                _flat_row(source_row, source_clip_id, "clean", clean_id, clean_path, args.target_probe, control_probe, args.tier),
                _flat_row(source_row, source_clip_id, "probe", probe_id, probe_path, args.target_probe, control_probe, args.tier),
                _flat_row(source_row, source_clip_id, "control", control_id, control_path, args.target_probe, control_probe, args.tier),
            ])
            status_rows.append({
                "source_clip_id": source_clip_id,
                "status": "ok",
                "error": "",
                "runtime_sec": time.perf_counter() - started_item,
            })
        except Exception as exc:
            status_rows.append({
                "source_clip_id": source_clip_id,
                "status": "error",
                "error": f"{exc.__class__.__name__}: {exc}",
                "runtime_sec": time.perf_counter() - started_item,
            })

        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(views_csv, index=False)
        pd.DataFrame(flat_rows).to_csv(flat_csv, index=False)
        pd.DataFrame(status_rows).to_csv(status_csv, index=False)
        done = index + 1
        if done == 1 or done % 10 == 0 or done == len(source):
            print(
                f"[materialize] {done}/{len(source)} rows, ok={len(rows)}, "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    errors = sum(row["status"] == "error" for row in status_rows)
    print({
        "views_csv": str(views_csv),
        "flat_csv": str(flat_csv),
        "rows": len(rows),
        "errors": errors,
        "target_probe": args.target_probe,
        "control_probe": control_probe,
        "tier": args.tier,
    })
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
