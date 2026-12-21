#!/usr/bin/env bash
# Run the CPU regression suite for the backports on this branch.
#
# Usage:
#   PYTHON=/path/to/python bash scripts/v100/run_backport_cpu_tests.sh
#
# CUDA/pytest-only upstream tests (for example
# test/registered/kernels/ops/attention/qsa/test_qsa.py and
# test/registered/unit/cp/test_qsa_cp_unit.py) need a GPU and pytest; the
# CPU-runnable cases from those patches live in test_qsa_backport_cpu.py.
set -uo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
python_bin=${PYTHON:-python}

export PYTHONPATH="$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"

tests=(
    "test/registered/unit/layers/attention/test_qsa_backport_cpu.py"
    "test/registered/unit/layers/attention/test_qsa_sm70_routing.py"
    "test/registered/unit/layers/attention/test_verify_mask.py"
    "test/registered/unit/layers/attention/test_kv_translate_ownership.py"
    "test/registered/unit/spec/test_dflash_overlap_hostsync.py"
    "test/registered/unit/sampling/test_penaltylib.py"
    "test/registered/unit/sampling/test_sampling_metadata_staging.py"
    "test/registered/unit/managers/test_schedule_batch_prepare_for_decode.py"
    "test/registered/unit/model_executor/test_prefill_cuda_graph_runner.py"
    "test/registered/unit/model_loader/test_default_model_loader.py"
    "test/registered/unit/layers/test_v100_branch_backport_cpu.py"
    "test/registered/unit/layers/test_sm70_decode_fusions.py"
    "test/registered/unit/spec/test_sm70_mtp_rank4_cpu.py"
    "test/registered/unit/spec/test_prompt_lookup.py"
    "test/registered/unit/layers/quantization/test_sm70_marlin_v100.py"
    "test/registered/unit/layers/test_sm70_w8a16_dense.py"
    "test/registered/unit/layers/test_sm70_hc_pair_sharded.py"
    "test/registered/unit/layers/test_sm70_ple_fusions.py"
)

if ! "$python_bin" -c "import torch" >/dev/null 2>&1; then
    echo "python '$python_bin' cannot import torch; set PYTHON to a test environment." >&2
    exit 1
fi

failed=0
for test_file in "${tests[@]}"; do
    echo "===== $test_file ====="
    if ! (cd "$repo_root" && "$python_bin" "$test_file"); then
        failed=$((failed + 1))
    fi
done

echo
if (( failed > 0 )); then
    echo "FAILED: $failed/${#tests[@]} test files failed."
    exit 1
fi
echo "PASSED: ${#tests[@]}/${#tests[@]} CPU test files passed."
