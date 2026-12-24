#!/usr/bin/env bash
# Stage 1 healthy NV18 benchmark runner for Kimi-K3 MXFP4 on 8xB300.
# Usage: run_nv18_stage1.sh <arm_name>
#   Arms: nospec | dspark_static | dspark_static_bf16 | dspark_compact_autosps
set -euo pipefail

ARM="${1:-nospec}"
IMAGE="${SGLANG_IMAGE:-1bdbafd6a674}"
SGLANG_SRC="${SGLANG_SRC:-}"
TARGET_MODEL="${TARGET_MODEL:-/mnt/nvme/models/moonshotai/Kimi-K3}"
DRAFT_MODEL="${DRAFT_MODEL:-/mnt/nvme/models/moonshotai/Kimi-K3-DSpark}"
DATASET_DIR="${DATASET_DIR:-/mnt/nvme/datasets/ShareGPT_Vicuna_unfiltered}"
DATASET_FILE="/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
SCRIPTS_DIR="${SCRIPTS_DIR:-/data/lgl_dspark/scripts_v2}"
RUN_DIR="${RUN_DIR:-/data/lgl_dspark/nv18_stage1/${ARM}}"
PORT="${PORT:-30087}"
CONTAINER_NAME="lgl-k3-nv18-${ARM}"

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/metrics" "${RUN_DIR}/profiles"

# Guard: ensure no foreign GPU job is running before launching.
BUSY="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF{c++} END{print c+0}')"
if [[ "${BUSY}" != "0" ]]; then
  echo "[ERROR] ${BUSY} active GPU compute process(es) detected. Aborting." >&2
  exit 2
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

EXTRA_ENV=()
EXTRA_MOUNTS=()
EXTRA_ARGS=()

case "${ARM}" in
  nospec)
    EXTRA_ARGS+=(
      --max-running-requests 128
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
    OVERLAY_DIR="${PR56290_OVERLAY_DIR:-/data/lgl_dspark/pr56290_0524/srt}"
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
      --mem-fraction-static 0.90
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
    echo "Unknown ARM=${ARM}. Expected: nospec | dspark_static | dspark_static_bf16 | dspark_compact_autosps" >&2
    exit 1
    ;;
esac

cleanup() {
  echo "[$(date '+%F %T')] Cleaning up container ${CONTAINER_NAME}..."
  docker logs "${CONTAINER_NAME}" > "${RUN_DIR}/server.log" 2>&1 || true
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

if [[ -n "${SGLANG_SRC}" ]]; then
  EXTRA_MOUNTS+=(-v "${SGLANG_SRC}/python/sglang:/opt/k31-runtime/sglang:ro")
fi

echo "[$(date '+%F %T')] Launching ${CONTAINER_NAME} (image=${IMAGE}, src=${SGLANG_SRC:-builtin})..."
docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --network host \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e PYTHONUNBUFFERED=1 \
  -e HF_HUB_OFFLINE=1 \
  -e SGLANG_SIMULATE_ACC_LEN=-1 \
  -e NCCL_DEBUG=WARN \
  -e SGLANG_TORCH_PROFILER_DIR=/run/profiles \
  "${EXTRA_ENV[@]}" \
  -v "${TARGET_MODEL}:/model:ro" \
  -v "${DRAFT_MODEL}:/draft:ro" \
  -v "${DATASET_DIR}:/datasets:ro" \
  -v "${SCRIPTS_DIR}:/scripts:ro" \
  -v "${RUN_DIR}:/run" \
  -v "/root/.cache/sglang/flashinfer/autotune:/root/.cache/sglang/flashinfer/autotune" \
  "${EXTRA_MOUNTS[@]}" \
  --entrypoint python3 \
  "${IMAGE}" \
  -m sglang.launch_server \
    --model-path /model \
    --trust-remote-code \
    --tp-size 8 \
    --dcp-size 1 \
    --context-length 32768 \
    --mem-fraction-static 0.88 \
    --enable-metrics \
    --host 127.0.0.1 \
    --port "${PORT}" \
    "${EXTRA_ARGS[@]}"

READY=0
for i in $(seq 1 240); do
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    echo "[$(date '+%F %T')] ${CONTAINER_NAME} READY after $((i * 10))s!"
    curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/get_server_info" > "${RUN_DIR}/server_info.json" 2>/dev/null || true
    docker logs "${CONTAINER_NAME}" 2>&1 | grep -iE "custom_all_reduce|all-reduce|allreduce|mamba cache|kv cache|max_running|sps_table|ragged-verify|cuda graph|ready to roll" | tail -n 30
    break
  fi
  if ! docker ps --filter "name=^/${CONTAINER_NAME}$" --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "[$(date '+%F %T')] CONTAINER EXITED EARLY!" >&2
    docker logs --tail 80 "${CONTAINER_NAME}" 2>&1 >&2
    exit 1
  fi
  if (( i % 3 == 0 )); then
    MEM0="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true)"
    echo "[$(date '+%F %T')] Waiting for ${CONTAINER_NAME} ($((i * 10))s, GPU0=${MEM0})..."
  fi
  sleep 10
done

if [[ "${READY}" != "1" ]]; then
  echo "[$(date '+%F %T')] TIMEOUT waiting for ${CONTAINER_NAME}!" >&2
  docker logs --tail 80 "${CONTAINER_NAME}" 2>&1 >&2
  exit 1
fi

run_case() {
  local CASE_TAG="$1"
  shift
  echo "=== [${ARM}] STARTING ${CASE_TAG} ==="
  bash "${SCRIPTS_DIR}/monitor_daemon.sh" "${CASE_TAG}" "${PORT}" "${RUN_DIR}/metrics/${CASE_TAG}" 1 &
  local MON_PID=$!
  docker exec "${CONTAINER_NAME}" python3 /scripts/run_profile_window.py \
    --tag "${CASE_TAG}" \
    --port "${PORT}" \
    --model /model \
    --tokenizer /model \
    --dataset "${DATASET_FILE}" \
    --prompt-mode exact_bpe \
    --out-dir /run/logs \
    --profile-output-dir "/run/profiles/${CASE_TAG}" \
    --no-monitor \
    "$@"
  kill "${MON_PID}" 2>/dev/null || true
  wait "${MON_PID}" 2>/dev/null || true
}

# Warmup (excluded from timed results)
run_case "warmup_c4" --concurrency 4 --num-requests 8 --input-tokens 512 --output-tokens 64

# 1. Official SGLang-aligned 8K/1K low-latency point (C1)
run_case "c1_8k1k" --concurrency 1 --num-requests 8 --input-tokens 8192 --output-tokens 1024 \
  --sla-ttft-s 2.0 --sla-tpot-ms 15.0

# 2. Official SGLang-aligned 8K/1K medium concurrency (C16)
run_case "c16_8k1k" --concurrency 16 --num-requests 32 --input-tokens 8192 --output-tokens 1024 \
  --sla-ttft-s 8.0 --sla-tpot-ms 25.0

# 3. Official SGLang-aligned 8K/1K high concurrency (C64) + decode-plateau Profiler capture
run_case "c64_8k1k" --concurrency 64 --num-requests 128 --input-tokens 8192 --output-tokens 1024 \
  --sla-ttft-s 25.0 --sla-tpot-ms 60.0 --sla-e2e-s 120.0 \
  --profile --profile-trigger-mode plateau --profile-min-running 40 --profile-plateau-hits 3 --profile-min-elapsed-s 10.0 --profile-timeout-s 240.0 --profile-steps 10

# 4. Short-context high concurrency (2K/512, C128; directly comparable to 12-08)
run_case "c128_2k512" --concurrency 128 --num-requests 128 --input-tokens 2048 --output-tokens 512 \
  --sla-ttft-s 15.0 --sla-tpot-ms 50.0

# 5. Open-loop Poisson arrival QPS=2.0 + SLA Goodput (2K/512)
run_case "qps2_2k512" --concurrency 128 --request-rate 2.0 --num-requests 64 --input-tokens 2048 --output-tokens 512 \
  --sla-ttft-s 5.0 --sla-tpot-ms 35.0

echo "=== [${ARM}] ALL CASES COMPLETED ==="
