#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root, inside the existing DGX Python environment.
# Required paths are explicit; no dataset, GPU, split, or voxel size is inferred.
if [[ $# -ne 7 ]]; then
  echo "Usage: bash experiments/rotation_revision/run_dgx.sh PLAN MANIFEST DATA_ROOT DATASET OUTPUT GPU_ID train|resume|evaluate" >&2
  exit 2
fi
PLAN="$1"
MANIFEST="$2"
DATA_ROOT="$3"
DATASET="$4"
OUTPUT="$5"
GPU_ID="$6"
ACTION="$7"
if [[ "$ACTION" != "train" && "$ACTION" != "resume" && "$ACTION" != "evaluate" ]]; then
  echo "Action must be train, resume or evaluate" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$GPU_ID"
JOBS=$(python - "$PLAN" <<'PY'
import sys
from experiments.rotation_revision.protocol import read_plan
plan = read_plan(sys.argv[1])
for arm in plan["arms"]:
    for seed in plan["seeds"]:
        print(arm, seed)
PY
)
EXTRA=()
if [[ "$ACTION" == "resume" ]]; then
  ACTION=train
  EXTRA=(--resume)
fi
while IFS=' ' read -r ARM SEED; do
  RUN_DIR="$OUTPUT/$DATASET/$ARM/seed_$SEED"
  if [[ ${#EXTRA[@]} -gt 0 && ! -f "$RUN_DIR/last.pt" ]]; then
    python -u -m experiments.rotation_revision.run train \
      --plan "$PLAN" --manifest "$MANIFEST" --data-root "$DATA_ROOT" \
      --dataset "$DATASET" --arm "$ARM" --seed "$SEED" --output "$OUTPUT" --device cuda:0
  else
    python -u -m experiments.rotation_revision.run "$ACTION" \
      --plan "$PLAN" --manifest "$MANIFEST" --data-root "$DATA_ROOT" \
      --dataset "$DATASET" --arm "$ARM" --seed "$SEED" \
      --output "$OUTPUT" --device cuda:0 "${EXTRA[@]}"
  fi
done <<< "$JOBS"
