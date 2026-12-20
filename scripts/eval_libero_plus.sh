#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    echo 'bash scripts/eval_libero_plus.sh CHECKPOINT [--suite libero_all] [--tasks 0] [--output-dir outputs/eval/libero_plus/GROUP]'
    exit 0
fi
checkpoint=$1
shift
export LIBERO_ROOT="$PWD/third_party/LIBERO-plus"
export LIBERO_CONFIG_PATH="$PWD/.libero/plus"
export MAGICK_HOME="${MAGICK_HOME:-$HOME/miniconda3/envs/cosmos}"
export MYVLA_LIBERO_PLUS=1
export PYTHONPATH="$LIBERO_CONFIG_PATH/deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
[[ -f "$LIBERO_ROOT/libero/libero/benchmark/task_classification.json" ]] || { echo 'LIBERO-Plus source missing' >&2; exit 2; }
group=$(basename "$(dirname "$checkpoint")")
for arg in "$@"; do
    case "$arg" in
        --libero-root|--libero-root=*) echo 'LIBERO-Plus root is fixed' >&2; exit 2 ;;
    esac
done
exec bash scripts/eval_libero.sh "$checkpoint" --suite libero_all --episodes 1 \
    --output-dir "outputs/eval/libero_plus/${group#libero_all_}" "$@"
