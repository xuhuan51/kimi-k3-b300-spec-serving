#!/usr/bin/env bash
# Stage 2 healthy NV18 benchmark runner:
#   Arms: dflash2 | dspark_static_fp8 | dspark_compact_opt | dspark_compact_ctx_sps
# Optional env:
#   RUN_QPS_SWEEP=1    -> additionally sweep open-loop QPS=3.0, 4.0, 5.0 to find max SLA goodput
#   REPEATS=3          -> repeat each clean case N times for mean +/- std
#   RUN_PROFILE=0      -> skip dedicated profiling pass
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_nv18_common.sh
source "${SCRIPT_DIR}/lib_nv18_common.sh"

ARM="${1:-dflash2}"
IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.24-cu130}"
TARGET_MODEL="${TARGET_MODEL:-/mnt/nvme/models/moonshotai/Kimi-K3}"
DSPARK_DRAFT="${DSPARK_DRAFT:-/mnt/nvme/models/moonshotai/Kimi-K3-DSpark}"
DFLASH2_DRAFT="${DFLASH2_DRAFT:-/mnt/nvme/models/moonshotai/kimi-k3_spc/kimi-k3-dflash2}"
DATASET_DIR="${DATASET_DIR:-/mnt/nvme/datasets/ShareGPT_Vicuna_unfiltered}"
DATASET_FILE="/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
SCRIPTS_DIR="${SCRIPTS_DIR:-${SCRIPT_DIR}}"
RUN_DIR="${RUN_DIR:-/data/lgl_dspark/nv18_stage2/${ARM}}"
PORT="${PORT:-30087}"
CONTAINER_NAME="lgl-k3-nv18-${ARM}"

CTX_LEN=32768
DCP_SIZE=1
MEM_FRAC="0.90"
EXTRA_ENV=()
EXTRA_MOUNTS=()
EXTRA_ARGS=()
DRAFT_MOUNT="${DSPARK_DRAFT}"

mount_compact_overlay() {
  local overlay_dir="$1"
  if [[ ! -d "${overlay_dir}" ]]; then
    echo "[ERROR] Overlay directory missing: ${overlay_dir}. Build it with build_overlay_from_patches.sh." >&2
    exit 1
  fi
  EXTRA_ENV+=(
    -e SGLANG_RAGGED_VERIFY_MODE=compact
    -e SGLANG_DSPARK_AUTO_PROFILE_SPS_TABLE=1
  )
  EXTRA_MOUNTS+=(
    -v "${overlay_dir}/srt/environ.py:/opt/k31-runtime/sglang/srt/environ.py:ro"
    -v "${overlay_dir}/srt/model_executor/runner/decode_cuda_graph_runner.py:/opt/k31-runtime/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:ro"
    -v "${overlay_dir}/srt/speculative/dspark_components/dspark_planner.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_planner.py:ro"
    -v "${overlay_dir}/srt/speculative/dspark_components/dspark_sps.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_sps.py:ro"
    -v "${overlay_dir}/srt/speculative/dspark_components/dspark_verify.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_verify.py:ro"
    -v "${overlay_dir}/srt/speculative/dspark_components/dspark_worker_v2.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_worker_v2.py:ro"
    -v "${overlay_dir}/srt/layers/attention/linear/kda_backend.py:/opt/k31-runtime/sglang/srt/layers/attention/linear/kda_backend.py:ro"
    -v "${overlay_dir}/kernels/ops/attention/kda_decode_mtp.py:/opt/k31-runtime/sglang/kernels/ops/attention/kda_decode_mtp.py:ro"
  )
}

case "${ARM}" in
  dflash2)
    DRAFT_MOUNT="${DFLASH2_DRAFT}"
    EXTRA_ARGS+=(
      --kv-cache-dtype fp8_e4m3
      --max-mamba-cache-size 360
      --max-running-requests 90
      --speculative-algorithm DFLASH
      --speculative-draft-model-path /draft
      --speculative-draft-attention-backend triton
      --enable-linear-replayssm-spec
    )
    ;;
  dspark_static_fp8)
    DRAFT_MOUNT="${DSPARK_DRAFT}"
    EXTRA_ARGS+=(
      --kv-cache-dtype fp8_e4m3
      --max-mamba-cache-size 360
      --max-running-requests 90
      --speculative-algorithm DSPARK
      --speculative-draft-model-path /draft
      --speculative-dspark-block-size 7
      --enable-linear-replayssm-spec
    )
    ;;
  dspark_compact_opt)
    DRAFT_MOUNT="${DSPARK_DRAFT}"
    mount_compact_overlay "${OPT_OVERLAY_V2_DIR:-/data/lgl_dspark/overlays/compact_opt}"
    EXTRA_ARGS+=(
      --kv-cache-dtype fp8_e4m3
      --max-mamba-cache-size 360
      --max-running-requests 90
      --speculative-algorithm DSPARK
      --speculative-draft-model-path /draft
      --speculative-dspark-block-size 7
      --speculative-dspark-align-verify-tokens-to-graph-tier
      --enable-linear-replayssm-spec
    )
    ;;
  dspark_compact_ctx_sps)
    DRAFT_MOUNT="${DSPARK_DRAFT}"
    mount_compact_overlay "${OPT_OVERLAY_V3_DIR:-/data/lgl_dspark/overlays/compact_ctx_sps}"
    EXTRA_ARGS+=(
      --kv-cache-dtype fp8_e4m3
      --max-mamba-cache-size 360
      --max-running-requests 90
      --speculative-algorithm DSPARK
      --speculative-draft-model-path /draft
      --speculative-dspark-block-size 7
      --speculative-dspark-align-verify-tokens-to-graph-tier
      --enable-linear-replayssm-spec
    )
    ;;
  *)
    echo "Unknown ARM=${ARM}. Expected: dflash2 | dspark_static_fp8 | dspark_compact_opt | dspark_compact_ctx_sps" >&2
    exit 1
    ;;
esac

nv18_launch_and_wait "${DRAFT_MOUNT}"

# Warmup
nv18_run_clean_case "warmup_c4" --concurrency 4 --num-requests 8 --input-tokens 512 --output-tokens 64

# Clean end-to-end suite (no Profiler attached)
nv18_run_clean_case "c1_8k1k" --concurrency 1 --num-requests 8 --input-tokens 8192 --output-tokens 1024 \
  --sla-ttft-s 2.0 --sla-tpot-ms 15.0

nv18_run_clean_case "c16_8k1k" --concurrency 16 --num-requests 32 --input-tokens 8192 --output-tokens 1024 \
  --sla-ttft-s 8.0 --sla-tpot-ms 25.0

nv18_run_clean_case "c64_8k1k" --concurrency 64 --num-requests 128 --input-tokens 8192 --output-tokens 1024 \
  --sla-ttft-s 25.0 --sla-tpot-ms 60.0 --sla-e2e-s 120.0

nv18_run_clean_case "c128_2k512" --concurrency 128 --num-requests 128 --input-tokens 2048 --output-tokens 512 \
  --sla-ttft-s 15.0 --sla-tpot-ms 50.0

nv18_run_clean_case "qps2_2k512" --concurrency 128 --request-rate 2.0 --num-requests 64 --input-tokens 2048 --output-tokens 512 \
  --sla-ttft-s 5.0 --sla-tpot-ms 35.0

if [[ "${RUN_QPS_SWEEP:-0}" == "1" ]]; then
  for qps in 3.0 4.0 5.0; do
    qtag="qps${qps%.0}_2k512"
    nv18_run_clean_case "${qtag}" --concurrency 128 --request-rate "${qps}" --num-requests 128 \
      --input-tokens 2048 --output-tokens 512 --sla-ttft-s 5.0 --sla-tpot-ms 35.0
  done
fi

nv18_run_clean_case "c32_16k1k" --concurrency 32 --num-requests 32 --input-tokens 16384 --output-tokens 1024 \
  --sla-ttft-s 20.0 --sla-tpot-ms 45.0

# Dedicated 8-rank decode-plateau Profiler capture (isolated from clean metrics)
nv18_run_profile_case "profile_c64_8k1k" --concurrency 64 --num-requests 128 --input-tokens 8192 --output-tokens 1024 \
  --profile-trigger-mode plateau --profile-min-running 40 --profile-plateau-hits 3 \
  --profile-min-elapsed-s 10.0 --profile-timeout-s 240.0 --profile-steps 10

echo "=== [${ARM}] ALL CASES COMPLETED ==="
