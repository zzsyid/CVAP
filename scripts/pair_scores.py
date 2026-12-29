"""Pivot one complete long-format profile to paired scores for python -m cvap."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


VIEWS = {
    "visual": ("fingerprint_suppression", "random_gaussian_visual", "audio_lowpass_matched"),
    "audio": ("audio_lowpass", "random_gaussian_audio", "fingerprint_suppression"),
}


def pair_scores(rows, family, tier):
    if not rows.status.eq("ok").all():
        raise ValueError("Profile contains errors; check results before pairing")
    if rows.clip_id.isna().any() or rows.label.isna().any():
        raise ValueError("Missing clip ID or label")
    if "detector" in rows and rows.detector.nunique() != 1:
        raise ValueError("Select one detector per profile")
    index = pd.Index(sorted(rows.clip_id.unique()), name="source_clip_id")
    out = pd.DataFrame(index=index)
    for view, stress in zip(("probe", "control", "counterfactual"), VIEWS[family]):
        part = rows.loc[rows.stress.eq(stress) & rows.tier.eq(tier)]
        part = part.set_index("clip_id", verify_integrity=True).reindex(index)
        if not np.isfinite(part[["original_logit", "attacked_logit"]]).all().all():
            raise ValueError(f"Missing or invalid logit in {tier}/{stress}")
        if view == "probe":
            out["label"] = part.label
            out["clean_logit"] = part.original_logit
        elif not out.label.equals(part.label) or not np.allclose(
                out.clean_logit, part.original_logit, atol=1e-5, rtol=0):
            raise ValueError(f"Inconsistent labels or clean scores in {stress}")
        out[view + "_logit"] = part.attacked_logit
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--family", choices=VIEWS, required=True)
    parser.add_argument("--tier", default="medium")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_csv(args.results, dtype={"clip_id": str})
    scores = pair_scores(rows, args.family, args.tier)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
