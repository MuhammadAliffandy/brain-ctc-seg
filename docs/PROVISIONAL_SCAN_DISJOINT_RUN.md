# Provisional scan-disjoint Colab experiment

The user explicitly authorized a preliminary scan-disjoint run. Patient
independence and clinical NCCT cohort membership remain unverified. These
results must not replace or be mixed directly with the historical NTUH table.

Training source is pinned to `f58fc57`. The executable notebook is
`notebooks/Brain_CT_Scan_Disjoint_Colab.ipynb`; the existing connected Colab
also has launch/resume cell 31 and monitor-only cell 32.

## Frozen common protocol

- 24 original paired NIfTI volumes selected deterministically using SHA256 of
  `42:` plus the complete original basename, before model outcomes are seen.
  Filename hints must identify head/brain and exclude body/contrast/angiography
  hints. This rule does not prove that a study is non-contrast or diagnose it.
- Matching 3D image/mask shapes and affines, explicit mm units, orthogonal
  geometry, native 512x512 and binary 0/1 masks are required. All slices,
  including negatives, are retained. No missing slices are reconstructed.
- Canonical RAS axis permutations/flips only, no interpolation/resizing;
  scaled source CT float32 and mask uint8 are cached as axial 2D arrays with
  rows=y and columns=x. Source voxel spacing is preserved per volume.
- Exact canonical voxel-content duplicates are removed; conflicting copies
  and invalid volumes are rejected. Same-basename copies must match content
  and geometry. Clinical subject IDs are not inferred from filenames.
- Whole scans are grouped by filename acquisition day; fixed seed 42 assigns
  groups to a 70/15/15 target split. Actual counts are in `cohort/cohort.json`.
  Acquisition-day grouping is a conservative proxy, not a patient identity.
- One manifest, full native grid, per-stack minmax and registered A8-aligned
  augmentation/CLAHE are shared by all arms. Historical preprocessing cannot
  be claimed to be exactly reconstructed from the available sources.
- 150 epochs, seeds 42/43/44, batch 2, accumulation 16 (effective batch 32),
  AMP, stage activation checkpointing with BatchNorm buffer restoration,
  AdamW and the same validation-IoU plateau scheduler across all arms.
- The composite focal/Dice/boundary loss and weights [1,10] are shared by
  **every** arm. The Mod arm keeps one input slice; its loss is now controlled
  to match the others and is not an exact historical A2 replay.
- Best checkpoint selection uses validation IoU only; no test tuning. The
  2x2 C8/CNN × rotation-on/off design isolates the controlled contrasts.

| Condition | Input | Width | Rotation augmentation |
|---|---:|---:|---|
| ct_se2_no_rot | 3 slices | C8 base 32 | off |
| ct_se2_rot | 3 slices | C8 base 32 | on |
| plain_no_rot | 3 slices | CNN width 74 | off |
| plain_rot | 3 slices | CNN width 74 | on |
| mod_se2_a2_rot | 1 slice | C8 base 32 | on |

C8 and CNN trainable capacities are approximately 41.83M and 41.96M
parameters, a 0.29% difference. FLOPs/runtime are not asserted to be matched.
The Mod comparison is a full-method/input-context comparison, not an isolated
equivariance contrast. Every condition has the same training/evaluation scans.

## Live paths and outputs

Drive output:
`/content/drive/MyDrive/Brain_CT_Revision_Colab/scan_disjoint_full_width_v1`

Local regenerable cache:
`/content/brainct_scan_disjoint_cache_v1`

Private source inventory:
`/content/drive/MyDrive/Brain_CT_Revision_Colab/setup/raw_nifti_inventory.json`

`status.json` records the active phase and worker PID; `pipeline.log` contains
preparation counts and live training batches. `cohort/cohort.json` freezes
source records, hashes, exclusions and grouped assignments; `cohort/manifest.csv`
is the common slice manifest. Private source paths stay on the user's Drive.

Runs are under `runs/ct/<arm>/seed_<seed>`. `run.json` captures plan, manifest,
data and source hashes, package versions and GPU. Best/last checkpoints and
epoch histories are saved to Drive. Evaluation uses `scan_metrics.csv` and
`scan_mean_dice`; no patient confidence intervals are estimated. Comparison
tables are named `provisional_by_run.csv`, with the provisional scope in their
associated JSON outputs. Physical metrics use verified per-volume header
geometry, not the earlier UI's configured display spacing.

## Resume after Colab interruption

The queue runs one GPU process at a time, all arms for seed 42, then 43 and 44.
It automatically trains, evaluates and compares while the allocated runtime
remains available. It does not bypass Colab limits or guarantee an uninterrupted
multi-day allocation.

For a fresh runtime, run the standalone notebook setup, then Launch/resume.
The cache is rebuilt from the same frozen source records if missing, with
voxel hashes checked. Existing complete runs are skipped; partial training
resumes from the last completed epoch. Work within an unfinished epoch is
repeated. Incomplete attempts before the first checkpoint and interrupted
evaluation folders are preserved, not deleted. A lock refuses duplicate live
workers. Do not change the source pin, plan, output or cohort during a run.

CLI after the validated Python environment and Drive mount are ready:

```bash
/content/brainct-py311/bin/python -u -m experiments.rotation_revision.colab_scan_experiment \
  --inventory '/content/drive/MyDrive/Brain_CT_Revision_Colab/setup/raw_nifti_inventory.json' \
  --output '/content/drive/MyDrive/Brain_CT_Revision_Colab/scan_disjoint_full_width_v1' \
  --cache /content/brainct_scan_disjoint_cache_v1
```

Before launch, all 48 unit tests passed in the Colab Python-3.11 environment,
including original-NIfTI preparation/frozen-cache regeneration and scoped
training/evaluation/aggregation fixtures. Those fixtures and the synthetic GPU
preflights are tests, not the experiment's observed segmentation results.

## Verified live launch (2026-12-24)

The original-data cohort was successfully frozen and the manifest audit passed:

| Split | Scans | Complete-volume slices |
|---|---:|---:|
| Train | 18 | 4,411 |
| Validation | 3 | 694 |
| Test | 3 | 734 |
| Total | 24 | 5,839 |

The realized counts follow acquisition-day grouping, not independent slice
sampling. Manifest SHA256:
`c0b39cbd095eefc652b07548d1fe426f32cae0df27de812453ba0083b8391104`.
Data SHA256:
`68fd2912e57a4cd43229f07399a93ab6289cc5e6724bf215a951ff667fff7f89`.

Actual data training was observed at `TRAINING/ct_se2_no_rot/seed_42`, epoch
1/150, batch 40/2,206, with two optimizer windows logged. Training loss averaged
2.920559 over those batches, GPU utilization was 98%, and nvidia-smi reported
5,759 MiB used on the Tesla T4. This is a startup/progress observation, not a
test Dice score, convergence claim, or evidence that all queued runs finished.
The worker remains in the allocated Colab runtime; epoch checkpoints will be
written to Drive after validation. The initial epoch is not yet checkpointed
at this observation, so an interruption now would restart that epoch.

The connected notebook has a concise refresh-only dashboard in cell 33, in
addition to the launch/resume cell 31 and raw monitor cell 32. The later cohort
audit cell writes `independent_cohort_check.json` on Drive. No final test scores
are reported at launch.
