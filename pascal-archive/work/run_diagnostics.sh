#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/uv-cache"
export TRITON_CACHE_DIR="$PWD/triton-cache"
export HF_HOME="$PWD/hf-cache"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYTHONPATH="$PWD/lookatmyquant"
venv="$PWD/.venv"
uv pip install --python "$venv/bin/python" -e "$PWD/lookatmyquant[cuda]" pytest
uv pip check --python "$venv/bin/python"
"$venv/bin/python" -u probe_gpu.py > gpu.log 2>&1
"$venv/bin/python" -u probe_gpu.py triton > triton.log 2>&1 || true
"$venv/bin/python" -u probe_gpu.py lamq > lamq-kernel.log 2>&1 || true
"$venv/bin/python" -u probe_real_upstream.py > real-upstream.log 2>&1 || true
(
 cd lookatmyquant
 CUDA_VISIBLE_DEVICES='' "$venv/bin/python" -m pytest -q tests/test_qwen4_runtime.py
) > cpu-tests.log 2>&1 &
cpu_tests=$!
CUDA_VISIBLE_DEVICES='' "$venv/bin/python" -u probe_cli.py > cli-cpu.log 2>&1 || true
"$venv/bin/python" -u probe_cli.py > cli-gpu.log 2>&1 || true
(
 cd lookatmyquant
 "$venv/bin/python" -m pytest -q --tb=short \
  tests/test_qwen4_runtime.py::PeriodicModelParityTest \
  runtime_cuda/tests/test_qwen4_triton.py::QsaGroupScoringTests::test_strided_fractional_queries_and_keys \
  runtime_cuda/tests/test_qwen4_triton.py::DeltaNetPrefillTests::test_matches_python_loop_at_model_shape \
  runtime_cuda/tests/test_cuda.py::PackedCudaTests::test_all_code_formats_and_routed_slots
) > upstream-gpu-tests.log 2>&1 || true
wait "$cpu_tests" || true
"$venv/bin/python" -u probe_hybrid.py > hybrid.log 2>&1 || true
"$venv/bin/python" -u probe_slice.py > slices.log 2>&1 || true
"$venv/bin/python" -u probe_storage.py > storage.log 2>&1 || true
