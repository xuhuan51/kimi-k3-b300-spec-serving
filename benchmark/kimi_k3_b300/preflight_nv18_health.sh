#!/usr/bin/env bash
# P0-1 NVLink & 8-GPU B300 communication health preflight.
# Captures topology, NVLink status/error counters, ECC health, and runs
# 8x8 P2P + NCCL AllReduce/AllGather sweeps inside the target serving image.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-./outputs/preflight_$(date '+%Y%m%d_%H%M%S')}"
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.22-cu130}"
RUN_COMM_BENCH="${RUN_COMM_BENCH:-1}"

mkdir -p "${OUT_DIR}"
echo "[preflight] Writing NV18 health artifacts to ${OUT_DIR}"

nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used,memory.total,temperature.gpu,power.draw --format=csv \
  > "${OUT_DIR}/gpus.csv"
nvidia-smi topo -m > "${OUT_DIR}/topology.txt"
nvidia-smi nvlink -s > "${OUT_DIR}/nvlink_status.txt"
nvidia-smi nvlink -e > "${OUT_DIR}/nvlink_errors.txt" 2>&1 || true
nvidia-smi -q -d ECC > "${OUT_DIR}/ecc_status.txt" 2>&1 || true

# Verify full 8x8 NV18 mesh (no NODE/SYS fallback between any GPU pair).
python3 - "${OUT_DIR}/topology.txt" <<'PY'
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore").splitlines()
bad = []
gpu_rows = 0
for line in lines:
    parts = line.split()
    if parts and parts[0].startswith("GPU") and len(parts) >= 9:
        src = parts[0]
        gpu_rows += 1
        for dst_idx, link in enumerate(parts[1:9]):
            if f"GPU{dst_idx}" == src:
                continue
            if not link.startswith("NV"):
                bad.append((src, f"GPU{dst_idx}", link))
print(f"[preflight] Checked {gpu_rows} GPU rows in topology.txt")
if gpu_rows < 8:
    print("[preflight] WARN: fewer than 8 GPUs detected", file=sys.stderr)
if bad:
    print(f"[preflight] FAIL: degraded GPU-to-GPU links detected: {bad}", file=sys.stderr)
    sys.exit(2)
print("[preflight] PASS: all 8x8 GPU-to-GPU links are NVLink-connected")
PY

if [[ "${RUN_COMM_BENCH}" == "1" ]]; then
  # Guard against running heavy collectives while other jobs occupy GPUs.
  BUSY="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF{c++} END{print c+0}')"
  if [[ "${BUSY}" != "0" ]]; then
    echo "[preflight] ABORT comm bench: ${BUSY} active GPU compute process(es) detected." >&2
    exit 3
  fi

  for proto in "AUTO" "Simple" "LL128"; do
    EXTRA_ENV=()
    EXTRA_ARGS=()
    if [[ "${proto}" != "AUTO" ]]; then
      EXTRA_ENV=(-e "NCCL_PROTO=${proto}")
      EXTRA_ARGS=(--skip-p2p)
    fi
    echo "[preflight] Running 8-GPU comm matrix (NCCL_PROTO=${proto})..."
    docker run --pull never --rm --gpus all --network host --ipc host \
      -e NCCL_DEBUG=WARN \
      "${EXTRA_ENV[@]}" \
      -v "${SCRIPT_DIR}/bench_comm_matrix.py:/tmp/bench_comm_matrix.py:ro" \
      -v "${OUT_DIR}:/out" \
      --entrypoint torchrun \
      "${SGLANG_IMAGE}" \
      --standalone --nproc-per-node=8 /tmp/bench_comm_matrix.py \
        --tag "proto_${proto}" \
        "${EXTRA_ARGS[@]}" \
        --out-json "/out/comm_proto_${proto}.json" \
      | tee "${OUT_DIR}/comm_proto_${proto}.log"
  done
fi

echo "[preflight] Complete."
