#!/usr/bin/env bash
# Portable 1-second hardware + SGLang Prometheus monitor daemon.
# Usage: monitor_daemon.sh <tag> [port] [out_dir] [interval_s]
set -euo pipefail

TAG="${1:-default}"
PORT="${2:-30087}"
OUT_DIR="${3:-./outputs/metrics/${TAG}}"
INTERVAL_S="${4:-1}"
HOST="${SGLANG_MONITOR_HOST:-127.0.0.1}"

mkdir -p "${OUT_DIR}/prom"

GPU_CSV="${OUT_DIR}/gpu_1s.csv"
SUMMARY_LOG="${OUT_DIR}/summary_1s.tsv"

echo "timestamp,index,util_gpu,util_mem,mem_used_mib,mem_total_mib,power_w,temp_c,sm_clock_mhz" > "${GPU_CSV}"
printf "ts\trunning\twaiting\ttoken_usage\tgen_tok_s\taccept_len\tspec_acc_rate\tgpu0_util\tgpu0_mem_mib\n" > "${SUMMARY_LOG}"

while true; do
  TS="$(date '+%Y-%m-%dT%H:%M:%S')"
  nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm \
    --format=csv,noheader,nounits >> "${GPU_CSV}" 2>/dev/null || true

  PROM_FILE="${OUT_DIR}/prom/prom_${TS//:/-}.txt"
  if curl -fsS --max-time 2 "http://${HOST}:${PORT}/metrics" -o "${PROM_FILE}" 2>/dev/null; then
    RUNNING=$(awk '/^sglang:num_running_reqs(\{| )/{print $NF; exit}' "${PROM_FILE}")
    WAITING=$(awk '/^sglang:num_queue_reqs(\{| )/{print $NF; exit}' "${PROM_FILE}")
    TOK_USE=$(awk '/^sglang:token_usage(\{| )/{print $NF; exit}' "${PROM_FILE}")
    GEN_TPS=$(awk '/^sglang:gen_throughput(\{| )/{print $NF; exit}' "${PROM_FILE}")
    ACC_LEN=$(awk '/^sglang:spec_accept_length(\{| )/{print $NF; exit}' "${PROM_FILE}")
    ACC_RATE=$(awk '/^sglang:spec_accept_rate(\{| )/{print $NF; exit}' "${PROM_FILE}")
    G0=$(nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr ',' '\t' | tr -d ' ')
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "${TS}" "${RUNNING:-0}" "${WAITING:-0}" "${TOK_USE:-0}" "${GEN_TPS:-0}" "${ACC_LEN:-0}" "${ACC_RATE:-0}" "${G0:-0	0}" >> "${SUMMARY_LOG}"
  fi
  sleep "${INTERVAL_S}"
done
