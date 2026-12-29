"""Paired score metrics; all thresholds operate on pre-sigmoid logits."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    ranks = rankdata(scores, method="average")
    numerator = ranks[positive].sum() - n_positive * (n_positive + 1) / 2
    return float(numerator / (n_positive * n_negative))


def response(
    labels: np.ndarray,
    clean: np.ndarray,
    changed: np.ndarray,
    threshold: float,
    delta_clean: np.ndarray | None = None,
) -> dict[str, float | int]:
    retained = (labels == 1) & (clean >= threshold)
    reference = clean if delta_clean is None else delta_clean
    n = int(retained.sum())
    if n == 0:
        return {
            "n_c": 0,
            "asr": float("nan"),
            "score_delta": float("nan"),
            "logit_delta": float("nan"),
        }
    return {
        "n_c": n,
        "asr": float((changed[retained] < threshold).mean()),
        "score_delta": float(
            (expit(changed[retained]) - expit(reference[retained])).mean()
        ),
        "logit_delta": float((changed[retained] - reference[retained]).mean()),
    }


def balanced_accuracy(
    labels: np.ndarray,
    logits: np.ndarray,
    threshold: float,
) -> float:
    predictions = logits >= threshold
    return 0.5 * (
        float(predictions[labels == 1].mean())
        + float((~predictions[labels == 0]).mean())
    )


def threshold_candidates(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(scores)
    return np.unique(
        np.concatenate(
            [
                np.array(
                    [
                        np.nextafter(unique[0], -np.inf),
                        np.nextafter(unique[-1], np.inf),
                    ]
                ),
                unique,
                (unique[:-1] + unique[1:]) / 2.0,
            ]
        )
    )


def balanced_accuracy_curve(
    labels: np.ndarray,
    scores: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    fake = np.sort(scores[labels == 1])
    real = np.sort(scores[labels == 0])
    true_positive = len(fake) - np.searchsorted(
        fake,
        candidates,
        side="left",
    )
    true_negative = np.searchsorted(
        real,
        candidates,
        side="left",
    )
    return 0.5 * (
        true_positive / len(fake)
        + true_negative / len(real)
    )


def select_threshold(
    labels: np.ndarray,
    views: dict[str, np.ndarray],
    rule: str,
) -> float:
    names = ("clean",) if rule == "clean" else (
        "clean",
        "probe",
        "control",
    )
    candidates = threshold_candidates(
        np.concatenate([views[name] for name in names])
    )
    curves = np.vstack(
        [
            balanced_accuracy_curve(labels, views[name], candidates)
            for name in names
        ]
    )
    if rule == "clean":
        order = np.lexsort(
            (
                candidates,
                -np.abs(candidates),
                curves[0],
            )
        )
    elif rule == "robust":
        order = np.lexsort(
            (
                candidates,
                -np.abs(candidates),
                curves[0],
                curves.mean(axis=0),
                curves.min(axis=0),
            )
        )
    else:
        raise ValueError(f"Unknown threshold rule: {rule}")
    return float(candidates[order[-1]])


def arrays(frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    labels = frame["label"].to_numpy(dtype=np.int64)
    views = {
        name: frame[f"{name}_logit"].to_numpy(dtype=np.float64)
        for name in ("clean", "probe", "control")
    }
    return labels, views


def cross_class_tie_rate(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float:
    fake = scores[labels == 1]
    real = scores[labels == 0]
    return float(np.equal.outer(fake, real).mean())


def decision_metrics(
    labels: np.ndarray,
    views: dict[str, np.ndarray],
    threshold: float,
) -> dict[str, float | int]:
    bas = {
        name: balanced_accuracy(labels, values, threshold)
        for name, values in views.items()
    }
    fake = labels == 1
    retained = fake & (views["clean"] >= threshold)
    probe_flips = retained & (views["probe"] < threshold)
    control_flips = retained & (views["control"] < threshold)
    retained_n = int(retained.sum())
    return {
        "clean_ba": bas["clean"],
        "probe_ba": bas["probe"],
        "control_ba": bas["control"],
        "worst_ba": min(bas.values()),
        "fake_total": int(fake.sum()),
        "real_total": int((~fake).sum()),
        "retained_fake_n": retained_n,
        "probe_flip_n": int(probe_flips.sum()),
        "control_flip_n": int(control_flips.sum()),
        "probe_asr": float(probe_flips.sum() / retained_n) if retained_n else float("nan"),
        "control_asr": float(control_flips.sum() / retained_n) if retained_n else float("nan"),
    }




def evaluate(validation, test):
    """Select one operating point before inspecting the test scores."""
    threshold = select_threshold(*arrays(validation), rule="robust")
    labels, views = arrays(test)
    metrics = decision_metrics(labels, views, threshold)
    metrics["threshold"] = threshold
    aucs = {name: auc(labels, values) for name, values in views.items()}
    metrics.update({f"{name}_auc": value for name, value in aucs.items()})
    metrics["worst_auc"] = min(aucs.values())
    for name, scores in views.items():
        metrics[f"{name}_tie_rate"] = cross_class_tie_rate(labels, scores)
    return metrics
