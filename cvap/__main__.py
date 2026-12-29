"""Replay aggregate sweeps, audit a cell, or evaluate a frozen checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate
from .routing import DEFAULT, TIERS, content_grid, measurements, route, sensitivity


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def read_scores(path, counterfactual=False):
    frame = pd.read_csv(path, dtype={"source_clip_id": str})
    keys = ["clean_logit", "probe_logit", "control_logit"]
    if counterfactual:
        keys.append("counterfactual_logit")
        if "counterfactual_clean_logit" in frame:
            keys.append("counterfactual_clean_logit")
    if "status" in frame and not frame.status.eq("ok").all():
        raise ValueError(f"{path}: failed inference rows")
    if set(frame.label) != {0, 1} or not np.isfinite(frame[keys].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: expected both binary classes and finite logits")
    if frame.source_clip_id.isna().any() or not frame.source_clip_id.is_unique:
        raise ValueError(f"{path}: missing or duplicate source_clip_id")
    return frame.sort_values("source_clip_id").reset_index(drop=True)


def replay():
    from scripts.select_audio_cutoff import select_cutoff

    cases = pd.read_csv(FIXTURES / "gate_inputs.csv")
    summary = pd.DataFrame(sensitivity(m) for m in cases.to_dict("records"))
    print("Fixed-checkpoint response sweep (Table 10)")
    print(summary.to_string(index=False))
    quality = pd.read_csv(FIXTURES / "visual_quality.csv")
    for tier, (name, _) in TIERS.items():
        grid = content_grid(quality, tier)
        controls = ", ".join(grid.selected_control.dropna().unique())
        print(f"{name}: {grid.valid.sum()}/{len(grid)} valid content settings; control: {controls}")
    audio = pd.read_csv(FIXTURES / "audio_quality.csv")
    audio["valid"] = (audio.ecapa_mean.ge(.85) & audio.pesq_mean.ge(3)
                      & audio.stoi_mean.ge(.95) & audio.centroid_delta_mean_hz.abs().ge(250))
    print(f"AVFF cutoff check (200 clips): {select_cutoff(audio):g} Hz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("replay", help="Recompute both grids from anonymized aggregate measurements")
    score = modes.add_parser("evaluate", help="Transfer one worst-BA threshold to test")
    score.add_argument("--threshold-split", type=Path, required=True)
    score.add_argument("--test", type=Path, required=True)
    audit = modes.add_parser("audit", help="Route one development cell, not a final test set")
    audit.add_argument("--validation", type=Path, required=True)
    audit.add_argument("--discovery", type=Path, required=True)
    audit.add_argument("--cell", required=True)
    audit.add_argument("--auc-on-discovery", action="store_true")
    for name in ("probe", "control", "counterfactual"):
        audit.add_argument(f"--{name}-valid", action="store_true",
                           help=f"Confirm the {name} independently passed the required signal checks")
    args = parser.parse_args()
    if args.mode == "replay":
        return replay()
    if args.mode == "evaluate":
        first, second = read_scores(args.threshold_split), read_scores(args.test)
    else:
        first, second = read_scores(args.validation), read_scores(args.discovery, True)
    if set(first.source_clip_id) & set(second.source_clip_id):
        raise ValueError("Clip overlap across splits; assign a single stable ID per clip")
    if args.mode == "evaluate":
        result = evaluate(first, second)
    else:
        metrics = measurements(first, second, args.cell, valid=args.probe_valid,
                               control_valid=args.control_valid,
                               counterfactual_valid=args.counterfactual_valid,
                               auc_on_discovery=args.auc_on_discovery)
        result = {**metrics, **route(metrics, DEFAULT)}
    # Undefined conditional rates (e.g., empty retained cohort) serialize as null.
    print(pd.Series(result).to_json(indent=2, double_precision=12))


if __name__ == "__main__":
    main()
