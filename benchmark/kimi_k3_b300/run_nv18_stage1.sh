#!/usr/bin/env bash
# Stage 1 healthy NV18 benchmark runner for Kimi-K3 MXFP4 on 8xB300.
# Usage: run_nv18_stage1.sh <arm_name>
#   Arms: nospec | nospec_fp8 | dspark_static | dspark_static_bf16 | dspark_compact_autosps
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_nv18_common.sh
source "${SCRIPT_DIR}/lib_nv18_common.sh"

ARM="${1:-nospec}"
IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.24-cu130}"
SGLANG_SRC="${SGLANG_SRC:-}"
TARGET_MODEL="${TARGET_MODEL:-/mnt/nvme/models/moonshotai/Kimi-K3}"
DRAFT_MODEL="${DRAFT_MODEL:-/mnt/nvme/models/moonshotai/Kimi-K3-DSpark}"
DATASET_DIR="${DATASET_DIR:-/mnt/nvme/datasets/ShareGPT_Vicuna_unfiltered}"
DATASET_FILE="/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
SCRIPTS_DIR="${SCRIPTS_DIR:-${SCRIPT_DIR}}"
RUN_DIR="${RUN_DIR:-/data/lgl_dspark/nv18_stage1/${ARM}}"
PORT="${PORT:-30087}"
CONTAINER_NAME="lgl-k3-nv18-${ARM}"

CTX_LEN=32768
DCP_SIZE=1
MEM_FRAC="0.88"
EXTRA_ENV=()
EXTRA_MOUNTS=()
EXTRA_ARGS=()
DRAFT_MOUNT="${DRAFT_MODEL}"

case "${ARM}" in
  nospec)
    DRAFT_MOUNT=""
    EXTRA_ARGS+=(
      --max-running-requests 128
    )
    ;;
  nospec_fp8)
    # Fair FP8-KV / mem=0.90 autoregressive baseline isolating speculative decoding gain.
    DRAFT_MOUNT=""
    MEM_FRAC="0.90"
    EXTRA_ARGS+=(
      --kv-cache-dtype fp8_e4m3
      --max-running-requests 90
    )
    ;;
  dspark_static)
    EXTRA_ARGS+=(
      --max-mamba-cache-size 360
      --max-running-requests 72
      --speculative-algorithm DSPARK
      --speculative-draft-model-path /draft
      --speculative-dspark-block-size 7
      --enable-linear-replayssm-spec
    )
    ;;
  dspark_static_bf16)
    EXTRA_ARGS+=(
      --mamba-ssm-dtype bfloat16
      --kv-cache-dtype fp8_e4m3
      --max-mamba-cache-size 640
      --max-running-requests 128
      --speculative-algorithm DSPARK
      --speculative-draft-model-path /draft
      --speculative-dspark-block-size 7
      --enable-linear-replayssm-spec
    )
    ;;
  dspark_compact_autosps)
    MEM_FRAC="0.90"
    OVERLAY_DIR="${PR56290_OVERLAY_DIR:-/data/lgl_dspark/overlays/pr56290_only/srt}"
    EXTRA_ENV+=(
      -e SGLANG_RAGGED_VERIFY_MODE=compact
      -e SGLANG_DSPARK_AUTO_PROFILE_SPS_TABLE=1
    )
    EXTRA_MOUNTS+=(
      -v "${OVERLAY_DIR}/environ.py:/opt/k31-runtime/sglang/srt/environ.py:ro"
      -v "${OVERLAY_DIR}/model_executor/runner/decode_cuda_graph_runner.py:/opt/k31-runtime/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:ro"
      -v "${OVERLAY_DIR}/speculative/dspark_components/dspark_planner.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_planner.py:ro"
      -v "${OVERLAY_DIR}/speculative/dspark_components/dspark_sps.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_sps.py:ro"
      -v "${OVERLAY_DIR}/speculative/dspark_components/dspark_verify.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_verify.py:ro"
      -v "${OVERLAY_DIR}/speculative/dspark_components/dspark_worker_v2.py:/opt/k31-runtime/sglang/srt/speculative/dspark_components/dspark_worker_v2.py:ro"
    )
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
    echo "Unknown ARM=${ARM}. Expected: nospec | nospec_fp8 | dspark_static | dspark_static_bf16 | dspark_compact_autosps" >&2
    exit 1
    ;;
esac

if [[ -n "${SGLANG_SRC}" ]]; then
  EXTRA_MOUNTS+=(-v "${SGLANG_SRC}/python/sglang:/opt/k31-runtime/sglang:ro")
fi

nv18_launch_and_wait "${DRAFT_MOUNT}"

# Warmup (excluded from timed results)
nv18_run_clean_case "warmup_c4" --concurrency 4 --num-requests 8 --input-tokens 512 --output-tokens 64

# Clean end-to-end cases (strictly no Profiler attached)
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

# Dedicated 8-rank decode-plateau Profiler capture (isolated from clean metrics)
nv18_run_profile_case "profile_c64_8k1k" --concurrency 64 --num-requests 128 --input-tokens 8192 --output-tokens 1024 \
  --profile-trigger-mode plateau --profile-min-running 40 --profile-plateau-hits 3 \
  --profile-min-elapsed-s 10.0 --profile-timeout-s 240.0 --profile-steps 10

echo "=== [${ARM}] ALL CASES COMPLETED ==="
