#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DINOV2:?}" "${CLIP:?}"
python_cmd="${PYTHON:-python}"
run="${RUN:-outputs/activemopt}"
smoke=false
for arg in "$@"; do
    case "$arg" in
        --limit|--limit=*) smoke=true ;;
        --output|--output=*) echo "Set EVAL_DIR to choose an evaluation output root" >&2; exit 2 ;;
    esac
done
if [[ "$smoke" == true ]]; then
    eval_dir="${EVAL_DIR:-$run/debug/eval_smoke}"
else
    eval_dir="${EVAL_DIR:-$run/eval}"
fi
stages=("${STAGE:-grpo}")
datasets=("${DATASET:-activegeo}")
case "${stages[0]}" in
    sft|grpo) ;;
    both) stages=(sft grpo) ;;
    *) echo "STAGE must be sft, grpo or both" >&2; exit 2 ;;
esac
case "${datasets[0]}" in
    mop|activegeo) ;;
    both) datasets=(mop activegeo) ;;
    *) echo "DATASET must be mop, activegeo or both" >&2; exit 2 ;;
esac

if [[ "${STAGE:-grpo}" == both && -n "${POLICY:-}" ]]; then
    echo "POLICY override requires a single STAGE" >&2
    exit 2
fi
if [[ "${DATASET:-activegeo}" == both ]]; then
    : "${MOP_ROOT:?Set MOP_ROOT for the MoP-UAV dataset}"
    : "${ACTIVEGEO_ROOT:?Set ACTIVEGEO_ROOT for ActiveGeo-858}"
fi

for stage in "${stages[@]}"; do
    for dataset in "${datasets[@]}"; do
        prompts=(P B PB)
        if [[ "$dataset" == mop ]]; then
            prompts+=(L PL BL PBL)
            root="${MOP_ROOT:-${DATA_ROOT:-}}"
        else
            root="${ACTIVEGEO_ROOT:-${DATA_ROOT:-}}"
        fi
        : "${root:?Set the selected dataset root}"
        for prompt in "${prompts[@]}"; do
            "$python_cmd" -B -m activemopt evaluate --root "$root" --dataset "$dataset" --prompt "$prompt" \
                --dinov2 "$DINOV2" --clip "$CLIP" --device "${DEVICE:-cuda}" \
                --localizer "${LOCALIZER:-$run/adapt/best.pt}" --policy "${POLICY:-$run/$stage/best.pt}" \
                --output "$eval_dir/$stage/$dataset/$prompt" "$@"
        done
    done
done
if [[ "${STAGE:-grpo}" == both && "${DATASET:-activegeo}" == both && "$smoke" == false ]]; then
    "$python_cmd" -B scripts/summarize_evaluation.py --eval-dir "$eval_dir"
fi
