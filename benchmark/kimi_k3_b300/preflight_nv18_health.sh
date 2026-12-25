#!/usr/bin/env bash
# P0-1 NVLink & 8-GPU B300 communication health preflight.
# Captures topology, NVLink status/error counters, ECC health (with strict
# non-zero error assertions), and runs 8x8 P2P + NCCL AllReduce/AllGather sweeps.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-./outputs/preflight_$(date '+%Y%m%d_%H%M%S')}"
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.24-cu130}"
RUN_COMM_BENCH="${RUN_COMM_BENCH:-1}"
STRICT_HW_ERRORS="${STRICT_HW_ERRORS:-1}"

mkdir -p "${OUT_DIR}"
echo "[preflight] Writing NV18 health artifacts to ${OUT_DIR}"

nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used,memory.total,temperature.gpu,power.draw --format=csv \
  > "${OUT_DIR}/gpus.csv"
nvidia-smi topo -m > "${OUT_DIR}/topology.txt"
nvidia-smi nvlink -s > "${OUT_DIR}/nvlink_status.txt"
nvidia-smi nvlink -e > "${OUT_DIR}/nvlink_errors.txt" 2>&1 || true
nvidia-smi -q -d ECC > "${OUT_DIR}/ecc_status.txt" 2>&1 || true

# Verify full 8x8 NV18 mesh + zero NVLink/ECC hardware errors.
python3 - "${OUT_DIR}/topology.txt" "${OUT_DIR}/nvlink_errors.txt" "${OUT_DIR}/ecc_status.txt" "${STRICT_HW_ERRORS}" <<'PY'
import re
import sys
from pathlib import Path

topo_path, nvl_err_path, ecc_path, strict_flag = sys.argv[1:5]
strict = strict_flag == "1"

# 1. Topology check
lines = Path(topo_path).read_text(encoding="utf-8", errors="ignore").splitlines()
bad_links = []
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
                bad_links.append((src, f"GPU{dst_idx}", link))
print(f"[preflight] Checked {gpu_rows} GPU rows in topology.txt")
if gpu_rows < 8:
    print("[preflight] WARN: fewer than 8 GPUs detected", file=sys.stderr)
if bad_links:
    print(f"[preflight] FAIL: degraded GPU-to-GPU links detected: {bad_links}", file=sys.stderr)
    sys.exit(2)
print("[preflight] PASS: all 8x8 GPU-to-GPU links are NVLink-connected")

# 2. NVLink error counter check (Replay / Recovery / CRC Flit / CRC Data)
nvl_text = Path(nvl_err_path).read_text(encoding="utf-8", errors="ignore")
nvl_nonzero = []
cur_gpu = "unknown"
for line in nvl_text.splitlines():
    m_gpu = re.match(r"^\s*(GPU\s+\d+):?", line)
    if m_gpu:
        cur_gpu = m_gpu.group(1)
        continue
    m_cnt = re.search(r"(Replay|Recovery|CRC\s+Flit|CRC\s+Data|Error)[^:]*:\s*(\d+)", line, re.I)
    if m_cnt:
        val = int(m_cnt.group(2))
        if val > 0:
            nvl_nonzero.append((cur_gpu, line.strip()))
if nvl_nonzero:
    msg = f"[preflight] {'FAIL' if strict else 'WARN'}: non-zero NVLink error counters: {nvl_nonzero[:10]}"
    print(msg, file=sys.stderr)
    if strict:
        sys.exit(4)
else:
    print("[preflight] PASS: 0 NVLink error counters")

# 3. ECC uncorrected error check
ecc_text = Path(ecc_path).read_text(encoding="utf-8", errors="ignore")
ecc_bad = []
in_uncorrected = False
for line in ecc_text.splitlines():
    if re.search(r"Uncorrected", line, re.I) and ":" not in line:
        in_uncorrected = True
        continue
    if re.search(r"Corrected", line, re.I) and "Uncorrected" not in line and ":" not in line:
        in_uncorrected = False
        continue
    m_total = re.search(r"(Total|DRAM\s+Uncorrected|SRAM\s+Uncorrected)\s*:\s*(\d+)", line, re.I)
    if m_total and (in_uncorrected or "Uncorrected" in m_total.group(1)):
        val = int(m_total.group(2))
        if val > 0:
            ecc_bad.append(line.strip())
if ecc_bad:
    msg = f"[preflight] {'FAIL' if strict else 'WARN'}: non-zero Uncorrected ECC errors: {ecc_bad[:10]}"
    print(msg, file=sys.stderr)
    if strict:
        sys.exit(5)
else:
    print("[preflight] PASS: 0 Uncorrected ECC errors")
PY

if [[ "${RUN_COMM_BENCH}" == "1" ]]; then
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
