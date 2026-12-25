#!/usr/bin/env bash
# Portable 1-second hardware + SGLang Prometheus monitor daemon.
# Usage: monitor_daemon.sh <tag> [port] [out_dir] [interval_s]
# Set SAVE_RAW_PROM=1 to keep individual per-second raw Prometheus dumps.
set -euo pipefail

TAG="${1:-default}"
PORT="${2:-30087}"
OUT_DIR="${3:-./outputs/metrics/${TAG}}"
INTERVAL_S="${4:-1}"
HOST="${SGLANG_MONITOR_HOST:-127.0.0.1}"
SAVE_RAW_PROM="${SAVE_RAW_PROM:-0}"

mkdir -p "${OUT_DIR}"
if [[ "${SAVE_RAW_PROM}" == "1" ]]; then
  mkdir -p "${OUT_DIR}/prom"
fi

GPU_CSV="${OUT_DIR}/gpu_1s.csv"
SUMMARY_LOG="${OUT_DIR}/summary_1s.tsv"
TMP_PROM="${OUT_DIR}/.prom_latest.tmp"

cleanup() {
  rm -f "${TMP_PROM}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'cleanup; exit 0' INT TERM

echo "timestamp,index,util_gpu,util_mem,mem_used_mib,mem_total_mib,power_w,temp_c,sm_clock_mhz" > "${GPU_CSV}"
printf "ts\trunning\twaiting\ttoken_usage\tgen_tok_s\taccept_len\tspec_acc_rate\tgpu0_util\tgpu0_mem_mib\n" > "${SUMMARY_LOG}"

while true; do
  TS="$(date '+%Y-%m-%dT%H:%M:%S')"
  GPU_SNAP="$(nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm \
    --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -n "${GPU_SNAP}" ]]; then
    printf "%s\n" "${GPU_SNAP}" >> "${GPU_CSV}"
  fi
  G0="$(printf "%s\n" "${GPU_SNAP}" | awk -F',' 'gsub(/ /,"",$2) && $2=="0" {gsub(/ /,"",$3); gsub(/ /,"",$5); print $3 "\t" $5; exit}')"

  PROM_TARGET="${TMP_PROM}"
  if [[ "${SAVE_RAW_PROM}" == "1" ]]; then
    PROM_TARGET="${OUT_DIR}/prom/prom_${TS//:/-}.txt"
  fi
  if curl -fsS --max-time 2 "http://${HOST}:${PORT}/metrics" -o "${PROM_TARGET}" 2>/dev/null; then
    RUNNING=$(awk '/^sglang:num_running_reqs(\{| )/{print $NF; exit}' "${PROM_TARGET}")
    WAITING=$(awk '/^sglang:num_queue_reqs(\{| )/{print $NF; exit}' "${PROM_TARGET}")
    TOK_USE=$(awk '/^sglang:token_usage(\{| )/{print $NF; exit}' "${PROM_TARGET}")
    GEN_TPS=$(awk '/^sglang:gen_throughput(\{| )/{print $NF; exit}' "${PROM_TARGET}")
    ACC_LEN=$(awk '/^sglang:spec_accept_length(\{| )/{print $NF; exit}' "${PROM_TARGET}")
    ACC_RATE=$(awk '/^sglang:spec_accept_rate(\{| )/{print $NF; exit}' "${PROM_TARGET}")
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "${TS}" "${RUNNING:-0}" "${WAITING:-0}" "${TOK_USE:-0}" "${GEN_TPS:-0}" "${ACC_LEN:-0}" "${ACC_RATE:-0}" "${G0:-0	0}" >> "${SUMMARY_LOG}"
  fi
  sleep "${INTERVAL_S}"
done
