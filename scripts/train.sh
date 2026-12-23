#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MOP_ROOT:?}" "${DINOV2:?}" "${CLIP:?}"
mopt="${MOPT:-checkpoints/init.pth}"
python_cmd="${PYTHON:-python}"
exec "$python_cmd" -B -m activemopt train --root "$MOP_ROOT" --dinov2 "$DINOV2" \
    --clip "$CLIP" --mopt "$mopt" --run "${RUN:-outputs/activemopt}" \
    --gpus "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1}}" "$@"
