#!/usr/bin/env bash
# Reproducibly build a read-only SGLang overlay directory from the target container
# image + tracked patches/*.patch, recording a SHA-256 manifest for provenance.
#
# Usage:
#   build_overlay_from_patches.sh <profile> [out_dir]
# Profiles:
#   pr56290_only      -> patches/upstream/pr56290_auto_sps_table.patch
#   compact_opt       -> pr56290 + patches/0002-cutedsl-ragged-kda-verify.patch
#   compact_ctx_sps   -> pr56290 + 0002 + patches/0003-context-aware-diverse-router-autosps.patch
set -euo pipefail

PROFILE="${1:-compact_ctx_sps}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PATCH_DIR="${REPO_ROOT}/patches"
IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.24-cu130}"
CONTAINER_SGLANG_ROOT="${CONTAINER_SGLANG_ROOT:-/opt/k31-runtime/sglang}"
OUT_DIR="${2:-/data/lgl_dspark/overlays/${PROFILE}}"

FILES=(
  "srt/environ.py"
  "srt/model_executor/runner/decode_cuda_graph_runner.py"
  "srt/speculative/dspark_components/dspark_planner.py"
  "srt/speculative/dspark_components/dspark_sps.py"
  "srt/speculative/dspark_components/dspark_verify.py"
  "srt/speculative/dspark_components/dspark_worker_v2.py"
  "srt/layers/attention/linear/kda_backend.py"
  "kernels/ops/attention/kda_decode_mtp.py"
)

mkdir -p "${OUT_DIR}"
TMP_CID="$(docker create "${IMAGE}" true)"
cleanup() {
  docker rm -f "${TMP_CID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[overlay] Extracting baseline SGLang files from ${IMAGE} -> ${OUT_DIR}..."
for rel in "${FILES[@]}"; do
  mkdir -p "${OUT_DIR}/$(dirname "${rel}")"
  docker cp "${TMP_CID}:${CONTAINER_SGLANG_ROOT}/${rel}" "${OUT_DIR}/${rel}"
done

apply_patch() {
  local patch_file="$1"
  local strip_lvl="$2"
  echo "[overlay] Applying ${patch_file} (-p${strip_lvl})..."
  patch --batch --forward -d "${OUT_DIR}" "-p${strip_lvl}" < "${patch_file}"
}

case "${PROFILE}" in
  pr56290_only)
    apply_patch "${PATCH_DIR}/upstream/pr56290_auto_sps_table.patch" 3
    ;;
  compact_opt)
    apply_patch "${PATCH_DIR}/upstream/pr56290_auto_sps_table.patch" 3
    apply_patch "${PATCH_DIR}/0002-cutedsl-ragged-kda-verify.patch" 4
    ;;
  compact_ctx_sps)
    apply_patch "${PATCH_DIR}/upstream/pr56290_auto_sps_table.patch" 3
    apply_patch "${PATCH_DIR}/0002-cutedsl-ragged-kda-verify.patch" 4
    apply_patch "${PATCH_DIR}/0003-context-aware-diverse-router-autosps.patch" 4
    ;;
  *)
    echo "[ERROR] Unknown profile=${PROFILE}. Expected: pr56290_only | compact_opt | compact_ctx_sps" >&2
    exit 1
    ;;
esac

# Syntax-check every overlaid Python file before declaring success.
python3 -m py_compile $(printf "${OUT_DIR}/%s " "${FILES[@]}")

(
  cd "${OUT_DIR}"
  sha256sum "${FILES[@]}" > overlay_manifest.sha256
)
echo "[overlay] Built ${PROFILE} cleanly -> ${OUT_DIR}/overlay_manifest.sha256"
