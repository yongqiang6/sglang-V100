#!/usr/bin/env bash
# One CUDA stream per rank. Positional arguments are FP16 input sizes in bytes.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set four GPUs in NVLink cycle order, e.g. 0,1,5,4}"
export SGLANG_RING4_ORDER=0,1,2,3
export SGLANG_RING4_NUM_BLOCKS=4
export SGLANG_RING4_USE_REGISTER_CACHE=1
export SGLANG_RING4_OPT_SYNC=1
export SGLANG_RING4_USE_TAGGED_PACKETS=0
if (( $# == 0 )); then
    set -- 20480 10240 15360 25600 30720
fi
exec torchrun --standalone --nproc-per-node=4 \
    "$(dirname "$0")/check_custom_all_reduce.py" \
    --backend ring4 --layers 101 --replays 10 --benchmark-replays 40 \
    --profile-ring4-replays 20 --stage-timeout 600 --bytes "$@"
