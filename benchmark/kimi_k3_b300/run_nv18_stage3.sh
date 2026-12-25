#!/usr/bin/env bash
# Stage 3 healthy NV18 benchmark runner:
#   Arms: ep8_megamoe_compact | tp8_dcp1_longctx | dcp4_longctx
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_nv18_common.sh
source "${SCRIPT_DIR}/lib_nv18_common.sh"

ARM="${1:-ep8_megamoe_compact}"
IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.24-cu130}"
TARGET_MODEL="${TARGET_MODEL:-/mnt/nvme/models/moonshotai/Kimi-K3}"
DSPARK_DRAFT="${DSPARK_DRAFT:-/mnt/nvme/models/moonshotai/Kimi-K3-DSpark}"
DATASET_DIR="${DATASET_DIR:-/mnt/nvme/datasets/ShareGPT_Vicuna_unfiltered}"
DATASET_FILE="/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
SCRIPTS_DIR="${SCRIPTS_DIR:-${SCRIPT_DIR}}"
RUN_DIR="${RUN_DIR:-/data/lgl_dspark/nv18_stage3/${ARM}}"
PORT="${PORT:-30087}"
CONTAINER_NAME="lgl-k3-nv18-${ARM}"

CTX_LEN=65536
DCP_SIZE=1
MEM_FRAC="0.90"
EXTRA_ENV=()
EXTRA_MOUNTS=()
EXTRA_ARGS=()

case "${ARM}" in
  ep8_megamoe_compact)
    OVERLAY_DIR="${OPT_OVERLAY_V3_DIR:-/data/lgl_dspark/overlays/compact_ctx_sps}"
    if [[ ! -d "${OVERLAY_DIR}" ]]; then
      echo "[ERROR] Overlay directory missing: ${OVERLAY_DIR}. Build it with build_overlay_from_patches.sh." >&2
      exit 1
    fi
    EXTRA_ENV+=(
      -e SGLANG_RAGGED_VERIFY_MODE=compact
      -e SGLANG_DSPARK_AUTO_PROFILE_SPS_TABLE=1
      -e SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=4096
    )
    EXTRA_MOUNTS+=(
      -v "${OVERLAY_DIR}/srt/environ.py:/opt/k31-runtime/sglang/srt/environ.py:ro"
      -v "${OVERLAY_DIR}/srt/model_executor/runner/decode_cuda_graph_runner.py:/opt/k31-runtime/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:ro"
      -v "${OVERLAY_DIR}/srt/speculative/dspark_components/dspark_planner.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_planner.py:ro"
      -v "${OVERLAY_DIR}/srt/speculative/dspark_components/dspark_sps.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_sps.py:ro"
      -v "${OVERLAY_DIR}/srt/speculative/dspark_components/dspark_verify.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_verify.py:ro"
      -v "${OVERLAY_DIR}/srt/speculative/dspark_components/dspark_worker_v2.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_worker_v2.py:ro"
      -v "${OVERLAY_DIR}/srt/layers/attention/linear/kda_backend.py:/opt/k31-runtime/sglang/srt/layers/attention/linear/kda_backend.py:ro"
      -v "${OVERLAY_DIR}/kernels/ops/attention/kda_decode_mtp.py:/opt/k31-runtime/sglang/kernels/ops/attention/kda_decode_mtp.py:ro"
    )
    EXTRA_ARGS+=(
      --ep-size 8
      --moe-a2a-backend megamoe
      --shared-experts-tp-size 8
      --chunked-prefill-size 4096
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
  tp8_dcp1_longctx)
    # Fair ctx=65536 TP8/DCP=1 baseline isolating DCP=4 KV scaling & comm overhead.
    DCP_SIZE=1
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
  dcp4_longctx)
    DCP_SIZE=4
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
  *)
    echo "Unknown ARM=${ARM}. Expected: ep8_megamoe_compact | tp8_dcp1_longctx | dcp4_longctx" >&2
    exit 1
    ;;
esac

nv18_launch_and_wait "${DSPARK_DRAFT}"

nv18_run_clean_case "warmup_c4" --concurrency 4 --num-requests 8 --input-tokens 512 --output-tokens 64

if [[ "${ARM}" == "ep8_megamoe_compact" ]]; then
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
  nv18_run_profile_case "profile_c64_8k1k" --concurrency 64 --num-requests 128 --input-tokens 8192 --output-tokens 1024 \
    --profile-trigger-mode plateau --profile-min-running 40 --profile-plateau-hits 3 \
    --profile-min-elapsed-s 10.0 --profile-timeout-s 240.0 --profile-steps 10
fi

# Long-context sweep (16K, 32K, 64K)
nv18_run_clean_case "c32_16k1k" --concurrency 32 --num-requests 32 --input-tokens 16384 --output-tokens 1024 \
  --sla-ttft-s 20.0 --sla-tpot-ms 45.0
nv18_run_clean_case "c16_32k1k" --concurrency 16 --num-requests 16 --input-tokens 32768 --output-tokens 1024 \
  --sla-ttft-s 25.0 --sla-tpot-ms 45.0
nv18_run_clean_case "c8_64k1k" --concurrency 8 --num-requests 8 --input-tokens 62464 --output-tokens 1024 \
  --sla-ttft-s 30.0 --sla-tpot-ms 45.0

echo "=== [${ARM}] ALL CASES COMPLETED ==="
