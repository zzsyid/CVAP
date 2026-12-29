"""Audit a detector/probe/tier cell and vary the response and content bounds."""

from itertools import product

import numpy as np
import pandas as pd

from .metrics import arrays, auc, response, select_threshold


TIERS = {"medium": ("FP-M", "s10"), "high": ("FP-H", "s15")}
QUALITY = ["ssim", "psnr", "lpips_vgg", "arcface_id_cos"]
GATES = {
    "asr_gate": (.10, .15, .20),
    "clean_ratio_cutoff": (.20, .30, .40),
    "confound_ratio_cutoff": (.40, .50, .60),
    "residual_gate": (.10, .15, .20),
    "logit_gate": (.25, .50, 1.0),
    "cf_asr_gate": (.10, .15, .20),
    "cf_logit_gate": (.25, .50, 1.0),
}
BOUNDS = {
    "ssim_min": (.94, .95, .96, .98, .99),
    "lpips_max": (.04, .06, .08, .10),
    "arcface_min": (.97, .98, .99),
    "evidence_min": (2e-5, 3e-5, 4e-5, 5e-5, 6e-5),
}
DEFAULT = {name: values[1] for name, values in GATES.items()}



def visual_quality(profiles, tier):
    """Normalize distances over the available content candidates for one tier."""
    data = profiles.loc[profiles.probe_tier.eq(tier)].set_index("tier", verify_integrity=True)
    if len(data) != 8 or not np.isfinite(data[QUALITY + ["delta_q_freq"]]).all().all():
        raise ValueError("Expected one probe and seven measured visual controls")
    means = data[QUALITY + ["arcface_n"]].copy()
    spans = (means[QUALITY].max() - means[QUALITY].min()).replace(0, 1)
    means["matching_error"] = ((means[QUALITY] - means.loc[tier, QUALITY]).abs() / spans).mean(axis=1)
    return means, data.loc[tier, "delta_q_freq"]


def content_grid(profiles, tier):
    means, delta = visual_quality(profiles, tier)
    probe = means.loc[tier]
    controls = means.drop(tier).sort_values("matching_error", kind="stable")
    rows = []
    for thresholds in product(*BOUNDS.values()):
        ssim, lpips, arcface, evidence = thresholds
        def passes(row):
            return row.ssim >= ssim and row.lpips_vgg <= lpips and row.arcface_id_cos >= arcface

        choice = next((c.Index for c in controls.itertuples() if passes(c)), None)
        valid = passes(probe) and abs(delta) >= evidence and choice is not None
        if valid and choice != TIERS[tier][1]:
            raise ValueError(f"Need D and V FP32 logits for newly selected control {choice}")
        rows.append({
            "cell": TIERS[tier][0], **dict(zip(BOUNDS, thresholds)),
            "probe_ssim": probe.ssim, "probe_lpips": probe.lpips_vgg,
            "probe_arcface": probe.arcface_id_cos, "delta_q_freq": delta,
            "probe_arcface_n": int(probe.arcface_n),
            "control_arcface_n": int(controls.loc[choice, "arcface_n"]) if valid else None,
            "probe_content_valid": passes(probe), "evidence_valid": abs(delta) >= evidence,
            "selected_control": choice if valid else None, "valid": valid,
        })
    return pd.DataFrame(rows)


def route(m, gates):
    def screen(n, asr, ds, dz):
        return n >= 10 and asr >= gates["asr_gate"] and (ds <= -.05 or dz <= -gates["logit_gate"])

    def verdict(rho):
        if rho < gates["clean_ratio_cutoff"]:
            return "clean"
        return "partial" if rho < gates["confound_ratio_cutoff"] else "confounded"

    nominal = screen(m["n_c_nominal"], m["probe_asr_nominal"], m["probe_score_delta_nominal"],
                     m["probe_logit_delta_normalized"])
    persistent = nominal and screen(m["n_c_clean_threshold"], m["probe_asr_clean_threshold"],
                                    m["score_delta_val"], m["normalized_delta_val"])
    support = (m["counterfactual_valid"] and m["a_attr"] >= gates["cf_asr_gate"]
               and m["z_attr_normalized"] >= gates["cf_logit_gate"])
    common = m["valid"] and m["control_valid"] and support
    nominal_label = verdict(m["rho_0"])
    val_label = verdict(m["rho_clean_threshold"])
    dec = common and persistent and val_label == "clean" and m["residual_val"] >= gates["residual_gate"]
    rank = common and nominal and nominal_label == "clean" and m["d_auc"] >= .05
    return {
        "cell": m["cell"], **gates, "nominal_label": nominal_label, "val_label": val_label,
        "screen": nominal, "persistent": persistent, "support": support,
        "decision": dec, "ranking": rank, "eligible": dec or rank,
        "route": "+".join(k for k, ok in [("E_dec", dec), ("E_rank", rank)] if ok) or "ineligible",
    }


def response_grid(metrics):
    rows = []
    for values in product(*GATES.values()):
        gates = dict(zip(GATES, values))
        if gates["clean_ratio_cutoff"] < gates["confound_ratio_cutoff"]:
            rows.append(route(metrics, gates))
    return pd.DataFrame(rows)




def measurements(validation, discovery, cell, *, valid, control_valid, counterfactual_valid,
                 auc_on_discovery=False):
    """Compute gate inputs on one aligned cohort, with threshold and scale from validation."""
    y_val, v = arrays(validation)
    eta = select_threshold(y_val, v, "clean")
    scale = max(float(np.std(v["clean"])), 1e-8)
    labels, views = arrays(discovery)
    clean = views["clean"]
    probe = response(labels, clean, views["probe"], 0.)
    control = response(labels, clean, views["control"], 0.)
    cf = response(labels, clean, discovery.counterfactual_logit.to_numpy(), 0.,
                  discovery.get("counterfactual_clean_logit", discovery.clean_logit).to_numpy())
    op = response(labels, clean, views["probe"], eta)
    oc = response(labels, clean, views["control"], eta)
    y, scores = (labels, views) if auc_on_discovery else (y_val, v)
    aucs = {k: auc(y, s) for k, s in scores.items()}

    def ratio(c, p):
        return c["asr"] / p["asr"] if p["asr"] > 0 else float("inf")

    return {
        "cell": cell, "valid": valid, "control_valid": control_valid,
        "counterfactual_valid": counterfactual_valid,
        "n_c_nominal": probe["n_c"], "probe_asr_nominal": probe["asr"],
        "probe_score_delta_nominal": probe["score_delta"],
        "probe_logit_delta_normalized": probe["logit_delta"] / scale,
        "clean_threshold": eta, "n_c_clean_threshold": op["n_c"],
        "probe_asr_clean_threshold": op["asr"], "score_delta_val": op["score_delta"],
        "normalized_delta_val": op["logit_delta"] / scale,
        "rho_0": ratio(control, probe), "rho_clean_threshold": ratio(oc, op),
        "residual_val": max(0., op["asr"] - oc["asr"]),
        "a_attr": probe["asr"] - cf["asr"],
        "z_attr_normalized": (abs(probe["logit_delta"]) - abs(cf["logit_delta"])) / scale,
        "d_auc": aucs["clean"] - min(aucs["probe"], aucs["control"]),
    }


def sensitivity(metrics):
    default = route(metrics, DEFAULT)["route"]
    grid = response_grid(metrics)
    same = grid.route.eq(default)
    one = grid[list(GATES)].ne(pd.Series(DEFAULT)).sum(axis=1).eq(1)
    return {"cell": metrics["cell"], "route": default, "settings": len(grid),
            "eligible": int(grid.eligible.sum()), "same_route": int(same.sum()),
            "one_change": int((same & one).sum()), "single_tests": int(one.sum())}
