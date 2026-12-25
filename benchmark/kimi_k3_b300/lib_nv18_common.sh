#!/usr/bin/env bash
# Shared runtime helpers for NV18 Stage 1/2/3 benchmark runners.
# Enforces:
#   - Foreign GPU occupancy guard
#   - Safe cleanup of both Docker container and background monitor_daemon.sh (no orphans)
#   - Strict separation between clean benchmark runs (--ignore-eos, optional --repeats / correctness gate)
#     and dedicated PyTorch Profiler capture runs (run_profile_case)

ACTIVE_MON_PID=""

nv18_check_idle_gpus() {
  local busy
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF{c++} END{print c+0}')"
  if [[ "${busy}" != "0" ]]; then
    echo "[ERROR] ${busy} active GPU compute process(es) detected. Aborting." >&2
    exit 2
  fi
}

nv18_stop_monitor() {
  if [[ -n "${ACTIVE_MON_PID}" ]]; then
    kill "${ACTIVE_MON_PID}" 2>/dev/null || true
    wait "${ACTIVE_MON_PID}" 2>/dev/null || true
    ACTIVE_MON_PID=""
  fi
}

CLEANUP_DONE=0
nv18_cleanup() {
  if [[ "${CLEANUP_DONE}" == "1" ]]; then
    return 0
  fi
  CLEANUP_DONE=1
  nv18_stop_monitor
  if [[ -n "${CONTAINER_NAME:-}" ]]; then
    echo "[$(date '+%F %T')] Cleaning up container ${CONTAINER_NAME}..."
    docker logs "${CONTAINER_NAME}" > "${RUN_DIR}/server.log" 2>&1 || true
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  fi
}

nv18_record_provenance() {
  local img_digest
  img_digest="$(docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "${IMAGE}" 2>/dev/null || echo "${IMAGE}")"
  cat > "${RUN_DIR}/run_provenance.txt" <<EOF
timestamp=$(date '+%Y-%m-%dT%H:%M:%S%z')
arm=${ARM}
image_arg=${IMAGE}
image_inspect=${img_digest}
ctx_len=${CTX_LEN}
dcp_size=${DCP_SIZE}
mem_fraction_static=${MEM_FRAC}
repeats=${REPEATS:-1}
run_profile=${RUN_PROFILE:-1}
EOF
}

nv18_launch_and_wait() {
  local draft_mount="$1"
  local log_grep="${2:-auto-profiled|kv_slope|sps_table|ragged-verify|mamba cache|kv cache|max_running|dflash|dspark|megamoe|dcp|cuda graph|ready to roll}"

  mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/metrics" "${RUN_DIR}/profiles" /root/.cache/sglang/flashinfer_jit_cache
  nv18_check_idle_gpus
  nv18_record_provenance
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  trap nv18_cleanup EXIT
  trap 'nv18_cleanup; exit 130' INT TERM

  local mounts=(
    -v "${TARGET_MODEL}:/model:ro"
    -v "${DATASET_DIR}:/datasets:ro"
    -v "${SCRIPTS_DIR}:/scripts:ro"
    -v "${RUN_DIR}:/run"
    -v "/root/.cache/sglang/flashinfer/autotune:/root/.cache/sglang/flashinfer/autotune"
    -v "/root/.cache/sglang/flashinfer_jit_cache:/root/.cache/sglang/.cache/flashinfer"
  )
  if [[ -n "${draft_mount}" ]]; then
    mounts+=(-v "${draft_mount}:/draft:ro")
  fi

  echo "[$(date '+%F %T')] Launching ${CONTAINER_NAME} (image=${IMAGE}, ctx=${CTX_LEN}, dcp=${DCP_SIZE}, mem=${MEM_FRAC})..."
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
    "${mounts[@]}" \
    "${EXTRA_MOUNTS[@]}" \
    --entrypoint python3 \
    "${IMAGE}" \
    -m sglang.launch_server \
      --model-path /model \
      --trust-remote-code \
      --tp-size 8 \
      --dcp-size "${DCP_SIZE}" \
      --context-length "${CTX_LEN}" \
      --mem-fraction-static "${MEM_FRAC}" \
      --enable-metrics \
      --host 127.0.0.1 \
      --port "${PORT}" \
      "${EXTRA_ARGS[@]}"

  local ready=0
  for i in $(seq 1 240); do
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ready=1
      echo "[$(date '+%F %T')] ${CONTAINER_NAME} READY after $((i * 10))s!"
      curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/get_server_info" > "${RUN_DIR}/server_info.json" 2>/dev/null || true
      docker logs "${CONTAINER_NAME}" 2>&1 | grep -iE "${log_grep}" | tail -n 35 || true
      break
    fi
    if ! docker ps --filter "name=^/${CONTAINER_NAME}$" --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
      echo "[$(date '+%F %T')] CONTAINER EXITED EARLY!" >&2
      docker logs --tail 80 "${CONTAINER_NAME}" 2>&1 >&2
      exit 1
    fi
    if (( i % 3 == 0 )); then
      local mem0
      mem0="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true)"
      echo "[$(date '+%F %T')] Waiting for ${CONTAINER_NAME} ($((i * 10))s, GPU0=${mem0})..."
    fi
    sleep 10
  done

  if [[ "${ready}" != "1" ]]; then
    echo "[$(date '+%F %T')] TIMEOUT waiting for ${CONTAINER_NAME}!" >&2
    docker logs --tail 80 "${CONTAINER_NAME}" 2>&1 >&2
    exit 1
  fi
}

# Clean benchmark run: NEVER attaches PyTorch Profiler, enforces --ignore-eos.
nv18_run_clean_case() {
  local case_tag="$1"
  shift
  local extra_flags=()
  if [[ "${REPEATS:-1}" != "1" && "${case_tag}" != warmup* ]]; then
    extra_flags+=(--repeats "${REPEATS}")
  fi
  if [[ "${SAVE_OUTPUTS:-0}" == "1" && "${case_tag}" == "c1_8k1k" ]]; then
    extra_flags+=(--save-outputs)
  fi
  if [[ -n "${COMPARE_C1_OUTPUTS:-}" && "${case_tag}" == "c1_8k1k" ]]; then
    extra_flags+=(--compare-outputs "${COMPARE_C1_OUTPUTS}")
  fi
  echo "=== [${ARM}] CLEAN BENCHMARK: ${case_tag} ==="
  bash "${SCRIPTS_DIR}/monitor_daemon.sh" "${case_tag}" "${PORT}" "${RUN_DIR}/metrics/${case_tag}" 1 &
  ACTIVE_MON_PID=$!
  docker exec "${CONTAINER_NAME}" python3 /scripts/run_profile_window.py \
    --tag "${case_tag}" \
    --port "${PORT}" \
    --model /model \
    --tokenizer /model \
    --dataset "${DATASET_FILE}" \
    --prompt-mode exact_bpe \
    --ignore-eos \
    --out-dir /run/logs \
    --profile-output-dir "/run/profiles/${case_tag}" \
    --no-monitor \
    "${extra_flags[@]}" \
    "$@"
  nv18_stop_monitor
}

# Dedicated profiling run: isolated tag so CUPTI pauses NEVER contaminate clean metrics.
nv18_run_profile_case() {
  local case_tag="$1"
  shift
  if [[ "${RUN_PROFILE:-1}" != "1" ]]; then
    echo "=== [${ARM}] SKIPPING PROFILE ${case_tag} (RUN_PROFILE=${RUN_PROFILE:-0}) ==="
    return 0
  fi
  echo "=== [${ARM}] DEDICATED PROFILE RUN: ${case_tag} ==="
  bash "${SCRIPTS_DIR}/monitor_daemon.sh" "${case_tag}" "${PORT}" "${RUN_DIR}/metrics/${case_tag}" 1 &
  ACTIVE_MON_PID=$!
  docker exec "${CONTAINER_NAME}" python3 /scripts/run_profile_window.py \
    --tag "${case_tag}" \
    --port "${PORT}" \
    --model /model \
    --tokenizer /model \
    --dataset "${DATASET_FILE}" \
    --prompt-mode exact_bpe \
    --ignore-eos \
    --out-dir /run/logs \
    --profile-output-dir "/run/profiles/${case_tag}" \
    --no-monitor \
    --profile \
    "$@"
  nv18_stop_monitor
}
