# CVAP

Control-Validated Audio-Visual Probing tests whether an intervention changes
the intended evidence, whether a matched control can reproduce a response,
and whether the response persists in decisions or ranking. CVAP-R trains on
the views selected for an eligible cell. This work had been accept to AAAI-27 Main Track.s

## Quick start (CPU, no model downloads)

Use Python 3.10 or 3.11. Run the commands from the directory containing this file.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m cvap replay
python -m unittest discover -s tests -v
```

The replay recomputes the gate decisions from **aggregate measurements**.
It does not run inference or train any model. For each cell it tries 1,944
valid combinations of the seven response cutoffs. The final column below
counts unchanged routes when changing just one cutoff.

| Cell | Default gates | Eligible | Same route | One change |
| --- | --- | ---: | ---: | ---: |
| Xception FP-M | ranking | 1296 | 1152 | 13/14 |
| Xception FP-H | decision + ranking | 1944 | 1944 | 14/14 |
| AVFF audio 5.5 kHz | ranking | 576 | 432 | 10/14 |

The visual sweep tests 300 content settings for each tier, selecting noise
levels s10 (standard deviation 1.0 in pixel units) and s15 (1.5). The
separate audio cutoff check uses means over 200 clips. The response sweep
for AVFF describes the 447-clip held-out set; do not use it to tune cutoffs.
The audio identity bootstrap needs per-clip measurements, not these means.

## Bring your own data

The package contains no videos, identities, split lists, trained weights,
external repositories, or per-clip model predictions. Exact retraining needs
the original data, partitions, and starting checkpoints. The tests use generated
image and audio arrays; the heuristic detector is only a pipeline check.

Provide local CSV manifests in `manifests/`. Each row needs a unique
`clip_id`, a `path` (video file or directory of frames with `audio.wav`),
and a binary `label` (1 fake, 0 real). Use a stable `source_id` for
identity-based checks. Clip IDs must be unique across splits. For example:

```csv
clip_id,source_id,path,label
a001,group_a,data/clip_a.mp4,1
a002,group_b,data/clip_b.mp4,0
```

Keep training, discovery, validation, threshold selection and final evaluation
roles explicit. Check source identities separately from clip overlap. Select
the intervention, control, route and training procedure on development data.
Use the same initial checkpoint for all methods within an architecture.

For media install FFmpeg and FFprobe on PATH. For model runs use a compatible
PyTorch, torchvision and torchaudio build; the experiments used PyTorch 2.5.1.
Optional quality metrics need additional packages and their own pretrained
assets.

```bash
python -m pip install -r requirements-models.txt
python -m pip install -r requirements-quality.txt
```

### Detectors

- **Xception**: put the compatible AV-Deepfake1M visual checkpoint at
  `checkpoints/xception.pt` or set `ARTIFACT_DETECTOR_CKPT` for profiling.
  The included timm adapter expects a dictionary with `model` and optional
  `args`. It averages frame features before binary classification. Set
  `ARTIFACT_DETECTOR_DEVICE=cpu` for CPU inference.
- **AVFF**: supply OpenAVFF under `third_party/OpenAVFF` (including
  `src.dataloader` and `src.models.video_cav_mae`) and its
  `checkpoints/stage-3.pth`. The profiling plugin uses a separate conda
  environment named by `AVFF_RUNTIME_ENV` (default `openavff`).
  Override the assets with `AVFF_DETECTOR_REPO` and `AVFF_DETECTOR_CKPT`.
  Run direct evaluation and training inside the compatible model environment.
- **AVH-Align**: set `AVH_DETECTOR_REPO`, `AVH_DETECTOR_CKPT`,
  `AVH_AVHUBERT_CKPT` and `AVH_RUNTIME_ENV` (default `AVH`). The external
  repository must include its AV-HuBERT and face alignment assets.
- **Synchformer**: this is an adapter for the dual-evidence variant, not
  a generic upstream checkpoint. Supply `SYNCHFORMER_REPO` containing
  `scripts/dual_evidence.py` and `scripts/precompute_phoneme_sync_cache.py`,
  `SYNCHFORMER_CKPT`, AV-HuBERT and the variant's identity/phoneme assets.
  See `scripts/synchformer_best_plugin.py` for the environment variables.

Only use trusted plugins, command templates and checkpoints. Some optional
metrics fetch model assets on first use. Keep datasets and outputs local;
new manifests, results and checkpoints can contain paths and identifiers.

### From profiles to routing

Use `configs/cvap_threshold_sensitivity_fp32.yaml` for the Xception paired
views and `configs/audio.yaml` for the selected AVFF audio views.
`configs/matrix.yaml` contains the original diagnostic tiers, including
invalid audio and sync transforms. For sync, provide a working
`WAV2LIP_CMD` template with `{video_in}`, `{audio_in}`, `{video_out}` and
configure `SYNCNET_REPO` and `SYNCNET_CKPT` for the optional proxy.

```bash
export ARTIFACT_DETECTOR_USE_AMP=0
export NVIDIA_TF32_OVERRIDE=0
for split in discovery validation; do
  python scripts/run_profile_v2.py \
    --config configs/cvap_threshold_sensitivity_fp32.yaml \
    --manifest "manifests/$split.csv" \
    --detector-plugin scripts/xception_visual_artifact_plugin.py \
    --out-dir "outputs/$split"
  python scripts/pair_scores.py "outputs/$split/results.csv" \
    --family visual --tier medium --out "outputs/$split.csv"
done
```

For AVFF use `scripts/avff_published_detector_plugin.py` with
`--family audio`. For candidate visual controls, profile the validation
split with the three `profiling_cvap_r_control_calibration_*.yaml` configs
and `--include-extras`. Use the resulting validation means in the format of
`fixtures/visual_quality.csv`. The supplied sweep expects the selected
controls for the reference study; a new control requires rescoring it.

**Signal validity is a separate input.** Verify the probe and counterfactual
on the actual media, and check content preservation for the matched control.
The CLI does not infer validity from logits. Each validity flag defaults to
false. Only supply a flag after its checks pass. Example for a verified cell:

```bash
python -m cvap audit --cell FP-M \
  --validation outputs/validation.csv --discovery outputs/discovery.csv \
  --probe-valid --control-valid --counterfactual-valid
```

The default uses validation for the logit scale, clean BA threshold and AUC
drop, and discovery for the response. Use `--auc-on-discovery` only when
the declared design calls for it. The CLI reports the two eligibility gates;
it never starts training automatically.

### Training and evaluation

```bash
python scripts/train_cvap_r_xception.py --method cvap_r \
  --train-manifest manifests/train.csv --val-manifest manifests/validation.csv \
  --init-ckpt checkpoints/xception.pt --epochs 1 --batch-size 6 \
  --out-dir outputs/xception
```

For the Xception baselines use `erm`, `generic_aug_joint`, `targeted_aug_joint`
or `control_only_joint`. For joint supervision without auxiliary losses,
keep `--method cvap_r` and set `--lambda-consistency 0`,
`--lambda-probe-consistency 0`, and `--lambda-pair-margin 0`.

To serialize the clean, probe and control views for AVFF:

```bash
for split in train validation; do
  python scripts/materialize_cvap_r_repair_views.py \
    --manifest "manifests/$split.csv" --target-probe audio_lowpass \
    --formal-config configs/audio.yaml --control-config configs/audio.yaml \
    --out-dir "outputs/audio/$split"
done
python scripts/train_cvap_r_avff.py --method cvap_r \
  --train-views outputs/audio/train/repair_views.csv \
  --val-views outputs/audio/validation/repair_views.csv \
  --out-dir outputs/avff
```

For AVFF joint supervision use `--lambda-consistency 0`. Use
`scripts/audit_avff_audio_content.py` with a local ECAPA model and
`scripts/audit_avff_serialized_audio_quality.py` for the other audio checks.
For each cutoff, join the two per-clip outputs by clip ID, source ID and
label and add `cutoff_hz`. The required metrics are `ecapa_speaker_cos`,
`pesq_wb`, `stoi`, and `centroid_delta_hz`. Select the lowest passing
cutoff and resample identities with:

```bash
python scripts/select_audio_cutoff.py --measurements outputs/audio_grid.csv \
  --bootstrap 10000 --out-dir outputs/audio_selection
```

Score each checkpoint on **separate** threshold and held-out manifests using
`scripts/evaluate_cvap_r_views.py` (plugin) or `scripts/evaluate_avff_direct.py`
(OpenAVFF). Both produce `view_scores.csv`. For each checkpoint:

```bash
python -m cvap evaluate --threshold-split outputs/threshold/view_scores.csv \
  --test outputs/test/view_scores.csv
```


