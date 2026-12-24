# A8 source-aligned rerun status

The repository and its referenced Drive paths are the available sources. The
three-epoch, reduced-width Colab pilot is exploratory only and cannot fill the
paper's main comparison tables. Its poor segmentation scores must be retained.

## Protocol

`experiments/rotation_revision/plan.a8_source_aligned.json` follows the A8 source
in `training/train_ablation.py`: C8, base width 32, three input slices, AdamW
1e-4 / weight decay 1e-4, class weights [1,10], composite loss and plateau
scheduler. The common controlled budget is 150 epochs, batch 8, accumulation 4.
CT-SE2 and the matched ordinary CNN each have rotation-off and rotation-on arms.
The Mod-SE2/A2 reference remains registered, with its one-slice input and
different loss explicitly retained; it does not isolate equivariance alone.

This is a new controlled rerun, not an exact historical replay. Differences are
recorded in the plan: independent split requirement, deterministic evaluation
CLAHE, fixed augmentation version and quantization, float32 loss reductions,
corrected final accumulation window, and no legacy early stopping. Historical
package versions and checkpoint provenance are not available.

## Observed data limitation

The Drive report contains 55,331 CT rows. Applying the legacy 85% row split
produces 47,031 train and 8,300 validation rows, but both select CT_, CT_2 and
CT_3. The legacy loader loads every NPY in each selected folder, ignoring the
individual Slice entries. Thus this code/report combination does not provide
independent validation. This does not establish which split an unavailable
historical checkpoint actually used.

The small ZIPs contain only 561 slices. Original Data contains 3,703 image NIfTI
files, of which 3,696 have paired mask filenames and seven do not. These are
file counts, not verified independent patients or valid NCCT studies. Full
filenames must be preserved because dots can occur inside identifiers.
Source groups are not established patient identifiers. Protocol/cohort,
duplicate scans, subject grouping, image/mask geometry and spatial units need
verification before paper training and patient-level confidence intervals.
Inventories remain on the user's Drive; private filenames are not committed.

## Colab verification

Environment: Python 3.11.18, torch 2.5.1+cu121, escnn 1.0.11,
numpy 1.26.4, scipy 1.13.1; Tesla T4.

The original full-width initialization process exited -9; its cause was not
confirmed. Block-wise computation avoids the expanded per-weight metadata
list. Exact variance and seeded-weight equality against escnn passed for C4
and C8, including mixed trivial/regular fields (18 input/output combinations).
The architecture, variance formula and random weight draw are unchanged.

A full C8 base-32 model completed a synthetic AMP forward, backward and AdamW
step at 512x512 and microbatch 1 in 11.74 seconds, with finite loss/gradients.
Peak allocated CUDA memory was 5,249,701,376 bytes. This is runtime evidence,
not a segmentation result. The original microbatch 8 was separately tested
and failed with `torch.OutOfMemoryError` during decoder tensor concatenation
on the 14.56-GiB T4. The JSON records FAILED even though the exception-reporting
subprocess exits zero; consumers must check the JSON status. The registered
batch size is retained at 8; no smaller-batch paper run was silently launched.
Gradient accumulation alone cannot reproduce BatchNorm's batch statistics.

Measured trainable parameters: CT-SE2 41,834,882; matched CNN width 74:
41,956,448 (ratio 1.00290585, approximately 0.29% difference). Both CNN arms
use width 74 in the registered plan.

Evidence on Drive under `Brain_CT_Revision_Colab/setup` includes the legacy
split audit, original-data inventory, initialization equivalence test and
full-width preflight JSON/log. No full paper training has started at this
checkpoint. Do not populate mL/HD95-mm values from assumed voxel geometry,
or mix new baseline scores with old scores from an unverified test cohort.

Six representative paired NIfTI headers (two per source group) were also read.
All six image/mask shapes and affines matched, with LAS orientation, spatial
units mm, spacing approximately 0.585938 x 0.585938 x 1.25 mm, and 176–225
slices. These observations do not validate the remaining files, establish
patient identity, or justify applying one spacing globally. The pinned
albumentations training path passed a joint elastic/CLAHE smoke test with
deterministic outputs, finite intensities and preserved binary mask labels.

Remaining blockers: construct an audited independent NCCT cohort/split from
the available sources, and obtain a runtime that fits the original batch or
verify an explicitly documented memory-saving implementation. A reduced
microbatch would require a new common protocol for all controlled arms and
cannot be described as an exact replay of the historical run.
