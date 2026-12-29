#!/usr/bin/env python3
"""Compute ECAPA speaker preservation for the held-out AVFF audio probe."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profiling_mvp.io import load_audio_from_video
from profiling_mvp.metrics_extras import _patch_hf_hub_download_compat


DEFAULT_MODEL = Path("checkpoints/ecapa")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--views-csv", required=True)
    parser.add_argument("--model-source", default=str(DEFAULT_MODEL))
    parser.add_argument("--reference-column", default="clean_path")
    parser.add_argument("--attacked-column", default="probe_path")
    parser.add_argument(
        "--synthesize-lowpass-hz",
        type=float,
        default=None,
        help="Apply the probe directly to full reference audio instead of reading attacked-column.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "outputs/audio_content"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.85)
    return parser.parse_args()


def load_model(source: Path, device: str):
    _patch_hf_hub_download_compat()
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier

    return EncoderClassifier.from_hparams(
        source=str(source),
        savedir=str(Path.home() / ".cache/cvap/ecapa"),
        run_opts={"device": device},
    )


def load_mono_16k(path: str) -> np.ndarray:
    audio, sample_rate = load_audio_from_video(path)
    if audio is None or sample_rate is None:
        raise RuntimeError(f"Could not extract audio from {path}")
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        import torchaudio

        waveform = (
            torchaudio.functional.resample(
                torch.from_numpy(waveform), sample_rate, 16000
            )
            .numpy()
            .astype(np.float32, copy=False)
        )
    if waveform.size < 16000:
        raise RuntimeError(f"Audio shorter than one second in {path}")
    return waveform


def load_pair(
    index: int,
    row: pd.Series,
    reference_column: str,
    attacked_column: str,
    synthesize_lowpass_hz: Optional[float],
) -> tuple[int, np.ndarray, np.ndarray]:
    reference = load_mono_16k(str(row[reference_column]))
    if synthesize_lowpass_hz is not None:
        from profiling_mvp.stress import fft_lowpass

        attacked = fft_lowpass(
            reference, 16000, synthesize_lowpass_hz
        ).astype(np.float32)
    else:
        attacked = load_mono_16k(str(row[attacked_column]))
    return index, reference, attacked


@torch.inference_mode()
def encode(model, waveforms: list[np.ndarray], device: torch.device) -> np.ndarray:
    lengths = torch.tensor([len(item) for item in waveforms], dtype=torch.long)
    maximum = int(lengths.max())
    padded = torch.zeros((len(waveforms), maximum), dtype=torch.float32)
    for index, waveform in enumerate(waveforms):
        padded[index, : len(waveform)] = torch.from_numpy(waveform)
    relative = lengths.float() / maximum
    embeddings = model.encode_batch(padded.to(device), relative.to(device))
    embeddings = embeddings.reshape(len(waveforms), -1).float()
    embeddings = torch.nn.functional.normalize(embeddings, dim=1)
    return embeddings.cpu().numpy()


def markdown_summary(summary: dict[str, object]) -> str:
    return "\n".join(
        [
            "# AVFF Audio-M content audit",
            "",
            "ECAPA-TDNN compares the speaker embeddings from "
            f"`{summary['reference_column']}` and "
            f"`{summary['attacked_column']}`.",
            "",
            f"- Complete pairs: {summary['n_ok']}/{summary['n_total']}",
            f"- Mean cosine: {summary['mean']:.6f}",
            f"- Standard deviation: {summary['std']:.6f}",
            f"- 5th percentile: {summary['q05']:.6f}",
            f"- Median: {summary['median']:.6f}",
            f"- Minimum: {summary['min']:.6f}",
            f"- Pass rate at cosine >= {summary['threshold']:.2f}: "
            f"{summary['pass_rate']:.6f}",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = pd.read_csv(args.views_csv).reset_index(drop=True)
    model = load_model(Path(args.model_source), str(device))

    loaded: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    errors: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                load_pair,
                index,
                row,
                args.reference_column,
                args.attacked_column,
                args.synthesize_lowpass_hz,
            ): index
            for index, row in rows.iterrows()
        }
        for done, future in enumerate(as_completed(futures), start=1):
            index = futures[future]
            try:
                _, clean, probe = future.result()
                loaded[index] = (clean, probe)
            except Exception as exc:
                errors[index] = f"{exc.__class__.__name__}: {exc}"
            if done == 1 or done % 25 == 0 or done == len(futures):
                print(
                    f"[audio] {done}/{len(futures)} pairs, "
                    f"ok={len(loaded)}, errors={len(errors)}",
                    flush=True,
                )

    output_rows = []
    ordered = sorted(loaded)
    for start in range(0, len(ordered), args.batch_size):
        indexes = ordered[start : start + args.batch_size]
        clean_batch = [loaded[index][0] for index in indexes]
        probe_batch = [loaded[index][1] for index in indexes]
        clean_embeddings = encode(model, clean_batch, device)
        probe_embeddings = encode(model, probe_batch, device)
        cosines = np.sum(clean_embeddings * probe_embeddings, axis=1)
        for index, cosine in zip(indexes, cosines):
            output_rows.append(
                {
                    "source_clip_id": rows.loc[index, "source_clip_id"],
                    "source_id": rows.loc[index, "source_id"],
                    "label": int(rows.loc[index, "label"]),
                    "ecapa_speaker_cos": float(cosine),
                    "passes": bool(cosine >= args.threshold),
                    "status": "ok",
                    "error": "",
                }
            )
        print(
            f"[ecapa] {min(start + args.batch_size, len(ordered))}/"
            f"{len(ordered)} pairs",
            flush=True,
        )

    for index, error in sorted(errors.items()):
        output_rows.append(
            {
                "source_clip_id": rows.loc[index, "source_clip_id"],
                "source_id": rows.loc[index, "source_id"],
                "label": int(rows.loc[index, "label"]),
                "ecapa_speaker_cos": float("nan"),
                "passes": False,
                "status": "error",
                "error": error,
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(output_rows).sort_values("source_clip_id")
    result.to_csv(out_dir / "ecapa_per_clip.csv", index=False)
    values = result.loc[result["status"].eq("ok"), "ecapa_speaker_cos"].to_numpy()
    if len(values) == 0:
        raise RuntimeError("No ECAPA pairs completed")
    summary = {
        "n_total": int(len(rows)),
        "n_ok": int(len(values)),
        "n_error": int(len(rows) - len(values)),
        "threshold": args.threshold,
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "q05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "pass_rate": float((values >= args.threshold).mean()),
        "model_source": str(Path(args.model_source).resolve()),
        "views_csv": str(Path(args.views_csv).resolve()),
        "reference_column": args.reference_column,
        "attacked_column": (
            f"synthetic_lowpass_{args.synthesize_lowpass_hz:g}Hz"
            if args.synthesize_lowpass_hz is not None
            else args.attacked_column
        ),
    }
    (out_dir / "ecapa_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "ecapa_summary.md").write_text(
        markdown_summary(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
