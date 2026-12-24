# Full-width Colab training and split readiness

Update: the user has authorized a provisional scan-disjoint experiment.
See `PROVISIONAL_SCAN_DISJOINT_RUN.md` for the new controlled run. The earlier
patient-independent data limitation below still applies; it does not prevent
the separately labeled provisional scope.

## Working runtime

`experiments/rotation_revision/plan.colab_full_width.json` retains C8 base 32,
three slices, native 512x512, 150 epochs and the measured CNN width 74.
Every arm uses microbatch 2, accumulation 16 and stage activation checkpointing.
The effective batch is 32. This is a new shared protocol: BatchNorm statistics
are not identical to historical microbatch 8, so all comparison arms must be
rerun; old manuscript scores cannot be mixed into a controlled comparison.

Checkpoint recomputation restores running_mean, running_var and
num_batches_tracked afterward. Plain and C8 tests in Colab confirmed identical
forward outputs, matching gradients and unchanged running statistics relative
to a real forward/backward without recomputation on small test networks.

Full-width native-grid T4 synthetic optimizer steps passed:

| Architecture | Microbatch | Peak allocated CUDA bytes | Total initialization + step, seconds |
|---|---:|---:|---:|
| C8 base 32 | 2 | 4,983,678,976 | 10.37 |
| CNN width 74 | 2 | 1,594,190,848 | 1.26 |

These are runtime checks, not training results or steady-state benchmarks.
Microbatch 8 failed with CUDA OOM both with checkpointing and with checkpointing
plus expandable allocator segments. No architecture/input reduction was used.

The final complete-window check also passed for both full-width architectures:
16 microbatches (32 synthetic images) followed by one AdamW update, finite
gradients, and exactly 16 BatchNorm counter increments rather than 32. Peak
allocated memory was 5,151,023,616 bytes for C8 and 1,762,034,688 bytes for the
CNN. The C8 window took 73.34 seconds including initialization; CNN took 10.10
seconds. All 45 repository unit tests passed in the Colab Python-3.11 environment
(the local environment skips two escnn-specific tests).

## Correct split construction

`experiments/rotation_revision/split_cohort.py` operates before slice expansion:

- Require explicit sourced cohort inclusion, scaled voxel-content SHA256 for
  images/masks, and source-backed subject identity for patient-level splitting.
- Join all known same-subject and same-acquisition scans into common groups.
- Join exact voxel duplicates before splitting, remove duplicate copies, and
  reject identical images with conflicting annotations for review.
- Assign whole groups with fixed seed 42 and a 70/15/15 target proportion;
  never assign adjacent slices independently.
- Refuse patient-independent splitting when subject IDs are unavailable.
  Acquisition-only mode has an explicit exploratory/unverified-subject scope.

The audit mode accepts the existing private raw inventory directly:

```bash
python -m experiments.rotation_revision.split_cohort \
  --input /path/to/raw_nifti_inventory.json \
  --output /path/to/raw_cohort_audit.json --audit-only
```

To split a verified cohort, supply JSON records containing scan_id, subject_id,
identity_source, acquisition_group, image_sha256, mask_sha256,
cohort_included=true and cohort_source. Hashes must represent scaled voxel
arrays, not NIfTI gzip streams or filenames (`voxel_content_hash` provides a
dtype/byte-order-independent hash for finite numeric arrays).

```bash
python -m experiments.rotation_revision.split_cohort \
  --input /path/to/verified_cohort_records.json \
  --output /path/to/subject_split.json --unit subject
```

## Current data blocker

The available report only has Patient/Slice/Type, with CT_, CT_2 and CT_3 as
folder values. The original-data directories contain NIfTI files only, with no
sidecars. The sampled NIfTI identity fields contain acquisition time and no
patient ID; their extensions are empty. No sourced subject mapping has been
recovered from the project. Folder names and protocol prefixes must not be
invented into patient identities.

Across 3,703 images there are 3,655 unique basenames and 48 basenames occurring
in multiple source groups. These are duplicate candidates, not yet proven
voxel-identical copies. Filenames hint at 1,702 other head/brain scans, 1,979
unspecified protocols, two routine head/brain scans and 20 body scans. Hints
do not establish NCCT status, target lesion definition, or cohort eligibility.
The original three folders therefore cannot simply become three independent
patient splits, and restricting to just the two routine-named volumes cannot
produce three independent train/validation/test groups.

The legacy `training/train_ablation.py` entry point now aborts before loading
data whenever its row split selects overlapping folders. Historical source
remains in Git; unsafe reruns no longer silently proceed through that path.

No full clinical/paper training has been launched on an invented split. The
runtime problem has a verified shared-protocol solution; patient-independent
data readiness remains blocked. A separately labeled acquisition-disjoint
experiment is a different scientific scope, not a replacement for the old
NTUH patient-level table. Its use is pending clarification with the user.

Evidence is retained in the existing Colab notebook and private Drive setup
folder: checkpoint_equivalence.json, full_width_preflight_checkpoint_batch8
and full_width_preflight_checkpoint_expandable_batch8 logs/JSON,
shared_batch2_preflight.json, and dataset_readiness.json.
