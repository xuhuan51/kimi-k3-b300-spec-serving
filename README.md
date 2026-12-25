<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Speculative decoding, CuTeDSL kernel fusion &amp; high-concurrency optimization for Kimi-K3 on NVIDIA B300</strong>
</p>

<p align="center">
  8× B300 (NV18) &nbsp;·&nbsp; Kimi-K3 MXFP4 (2.8T) &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM &nbsp;·&nbsp; CuTeDSL Ragged KDA &nbsp;·&nbsp; Auto-SPS &nbsp;·&nbsp; DCP=4
</p>

<p align="center">
  <a href="#healthy-nv18-benchmark-2026-12-24">Healthy NV18 Benchmark</a> &nbsp;·&nbsp;
  <a href="#kernel--architecture-findings">Kernel &amp; Arch Findings</a> &nbsp;·&nbsp;
  <a href="#upstream-sglang-contributions">Upstream PRs</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

A full-stack real-hardware study of **Kimi-K3 MXFP4 (2.8T, 69 KDA + 23 MLA layers)** on **8× NVIDIA B300 SXM6 AC (275 GiB/GPU)**—spanning NVLink hardware diagnostics & recovery, 10-arm controlled benchmarks (Exact BPE, 0 failures across 55 timed cases), full 8-rank GPU kernel tracing, **CuTeDSL Ragged KDA kernel fusion**, **Auto-SPS**, **DSpark vs DFlash2**, **TP8 vs EP8 MegaMoE**, and **DCP=4 16K–64K long-context scaling**.

<table>
  <tr>
    <td align="center" width="25%"><h2>2,387.5 tok/s</h2>C128 2K/512 Throughput<br/><sub>Compact + CuTeDSL KDA + Ctx-SPS</sub></td>
    <td align="center" width="25%"><h2>5.21× / 4.04×</h2>KDA Layer Speedup<br/><sub>CuTeDSL Ragged Verify (−11,690 kernels)</sub></td>
    <td align="center" width="25%"><h2>6–0 Sweep</h2>DSpark vs DFlash2<br/><sub>+6.1% to +19.9% (Draft Attn 23× faster)</sub></td>
    <td align="center" width="25%"><h2>4 PRs</h2>Upstream SGLang<br/><sub>#61283 · #56290 · #56251 · #56258</sub></td>
  </tr>
</table>

> **Hardware Timeline & Data Provenance:** Earlier archived studies ([2026-11-28](results/kimi_k3_b300_20261128/README.md) and [2026-12-08](results/kimi_k3_b300_20261208/README.md)) were recorded while **GPU 1 NVLink was `inActive`** (`28.8 GB/s` P2P fallback to PCIe/NCCL). After restoring the full **8×8 `NV18` mesh** (`465–530 GB/s` P2P, `59.3 µs` 512-tok AllReduce, 0 NCCL in TP8 decode), the [2026-12-24 NV18 suite](results/kimi_k3_b300_20261224_nv18/README.md) re-established healthy baselines across 10 arms (verified via [`build_nv18_report_tables.py`](benchmark/kimi_k3_b300/build_nv18_report_tables.py) & [`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)).

## Healthy NV18 Benchmark (2026-12-24)

All runs use real ShareGPT dialogues with **Exact BPE** (`decode → encode` converged), strict server `usage` validation, and zero request failures across all 55 timed cases (`zkln-node-214-5-5-1`, SGLang `0.5.24`, FlashInfer `0.7.3`, PyTorch `2.14.1+cu130`).

| Arm | Configuration | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k`† tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | Autoregressive, BF16 KV, `m=0.88`, `max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4 (11.11s / 43.49ms / 100.0%) | 1,551.4 (51.6% / 799.9) | 823.0 (41.53ms / 29.7%) | — |
| **Arm 2 `dspark_static`** | Static DSpark, BF16 KV, `m360`, `max_req=72` | 304.5 (2.68ms) | 1,019.0 (10.81ms) | 1,342.3 (17.25s / 24.45ms / 81.2%) | 2,307.8 (75.0% / 1,730.8) | 989.7 (16.94ms / 98.4%) | — |
| **Arm 3 `dspark_static_bf16`** | Static DSpark, **BF16 SSM** + FP8 KV, `m640`, `max_req=128` | 276.0 (3.12ms) | 992.0 (10.65ms) | 1,466.4 (9.42s / 27.13ms / 89.1%) | **2,736.5** (100.0% / 2,736.5)* | 988.9 (16.99ms / 96.9%) | — |
| **Arm 4 `compact_old`** | Compact (Triton KDA fallback), FP8 KV, `m360`, `0.90`, `max_req=90` | 242.8 (3.61ms) | 910.4 (12.03ms) | 1,474.6 (1.46s / 31.78ms / 95.3%) | 2,185.6 (68.8% / 1,502.6) | 968.9 (19.38ms / 93.8%) | — |
| **Arm 5 `dflash2`** | **DFlash2** (`block=8`, MLA `triton`), FP8 KV, FP32 SSM | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4 (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**, FP8 KV, FP32 SSM, `m360`, `0.90`, `max_req=90` | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | **1,571.3 (1.47s / 30.42ms / 96.1%)** | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 7 `dspark_compact_opt`** | **Compact + CuTeDSL Ragged KDA + Auto-SPS (#56290)** | 277.6 (2.94ms) | 976.3 (11.16ms) | 1,552.5 (**1.45s / 29.71ms** / 94.5%) | 2,374.2 (75.8% / 1,799.2) | 1,001.8 (16.86ms / 98.4%) | 886.5 (21.63ms / 36.49s) |
| **Arm 8 `dspark_compact_ctx_sps`** | **Arm 7 + Diverse-Router & Context-Aware Auto-SPS** | 277.5 (2.94ms) | 956.6 (11.68ms) | 1,547.7 (1.50s / 29.99ms / 95.3%) | **2,387.5 (76.6% / 1,827.9)** | **1,005.5 (16.17ms / 98.4%)** | 884.1 (**19.15ms** / 36.65s) |
| **Arm 9 `ep8_megamoe_compact`** | **EP8 DeepGEMM `fp8_fp4_mega_moe`** + `shared-tp=8`, `ctx=65536` | 129.8 (6.24ms) | 648.9 (17.58ms) | 970.5 (2.88s / 46.65ms / 57.0%) | 1,528.5 (43.8% / 668.7) | 915.2 (24.54ms / 82.8%) | 493.2 (34.35ms / 65.69s) |
| **Arm 10 `dcp4_longctx`** | **TP8 + DCP=4 (`cutedsl_mla`, `3.30M` KV)**, Static DSpark, `ctx=65536` | — | — | — | — | — | 884.4 (20.27ms / 36.58s) |

*\*Arm 3 raised `max_running_requests=128` (`m640`) at the cost of BF16 SSM Triton fallback and a smaller KV pool. †Archived 12-24 `c64_8k1k` runs included a 10-step Profiler capture; the updated stage scripts strictly separate clean benchmark runs from profiling runs.*

### Long-Context Scaling (`16K / 32K / 64K`, `ctx=65536`)

| Arm | Logical KV Pool | `c32_16k1k` tok/s (TPOT / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10 `dcp4_longctx`** (`DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (20.27ms / 84.4%)** | **473.1 (15.59ms / 34.44s / 100.0%)** | **273.7 (13.34ms / 29.93s / 100.0%)** |

## Kernel & Architecture Findings

1. **NV18 Repair Flips the Bottleneck (Comm Share `67.4% → 15.9%`, 0 NCCL in TP8):** Restoring GPU 1 NVLink lifted P2P bandwidth **16–18×** (`28.8 → 465–530 GB/s`) and cut 512-tok AllReduce **8.6–11.6×** (`509.2 → 59.3 µs`). `NoSpec` `c128_2k512` jumped **2.80×** (`553.5 → 1,551.4 tok/s`), shifting the decode bottleneck back to **MXFP4 MoE GEMM (62%–70%)** and **MLA Attention**.
2. **CuTeDSL Ragged KDA Fusion (`patches/0002-cutedsl-ragged-kda-verify.patch` / PR `#61283`):** Fixed `kda_backend.py` rejecting `ragged_layout` and `kda_decode_mtp.py` enforcing `T % N == 0`, eliminating a **4.5×** fallback to 20+ unfused kernels across all 69 KDA layers. Single-GPU parity passes 5/5 (**5.21×** at C1, **4.04×** at C64); 8×B300 E2E cuts **11,690 kernels/10 steps**, lifting Compact across all scenarios (`c1` **+14.3%**, `c128` **+8.6%**, SLA Goodput **+19.7%**).
3. **Why DSpark Sweeps DFlash2 6–0 (`+6.1%` to `+19.9%`):** DFlash2's 6-layer MLA sliding-window draft requires `--speculative-draft-attention-backend triton` (`13.2 ms/step` in `_fwd_kernel`), whereas DSpark's dense MQA draft runs `trtllm_mha` in **`0.56 ms/step` (23× faster)** with higher `accept_len` (`4.08` vs `3.98`).
4. **Diverse-Router + Context-Aware Auto-SPS (`patches/0003-context-aware-diverse-router-autosps.patch`):** Eliminated all-zero `input_ids` MoE routing collapse during CUDA graph profiling (`31.59 ms → 48.57 ms` at 512 tokens) and added a dispersed-physical-page KV probe to calibrate HBM attention latency slope without L2 page-0 aliasing, pushing `c128_2k512` to **`2,387.5 tok/s`** (**+6.5% SLA Goodput** over Static FP8).
5. **Single-Node 8×B300 Verdict — TP8 Beats EP8 MegaMoE by +45% to +114%:** On single-node B300, `ep8_megamoe_compact` disables `K3 AR Fusion` and falls back to 3,690 NCCL ReduceScatter/AllGather calls (`144.5 ms/10step`, 2.1× slower than TP8 MNNVL AR fusion) while `sm100_fp8_fp4_mega_moe_impl` trails TP8 `flashinfer_mxfp4`. Use **TP8** on 1×8×B300, and enable **DCP=4** (`3.30M` logical KV) for 32K–64K long-context serving.

## Upstream SGLang Contributions

- **[sgl-project/sglang#61283](https://github.com/sgl-project/sglang/pull/61283)** — `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify`
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`

## Reproduce

Verify archived metrics, run 0-GPU harness/classifier tests, and inspect traces without GPUs:

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/build_nv18_report_tables.py results/kimi_k3_b300_20261224_nv18
python3 -m unittest discover -s benchmark/kimi_k3_b300 -p 'test_*.py' -v
python3 benchmark/kimi_k3_b300/analyze_trace.py /path/to/TP-0.trace.json.gz
```

On an 8×B300 node, run hardware preflight, reproducibly build patched overlays, and execute clean benchmarks + isolated profiling:

```bash
bash benchmark/kimi_k3_b300/preflight_nv18_health.sh
bash benchmark/kimi_k3_b300/build_overlay_from_patches.sh compact_ctx_sps
bash benchmark/kimi_k3_b300/run_nv18_stage2.sh dspark_compact_ctx_sps
```

## Artifacts

| Resource | Contents |
| --- | --- |
| [Healthy NV18 10-arm study (2026-12-24)](results/kimi_k3_b300_20261224_nv18/README.md) | Full 10-arm matrix, CuTeDSL Ragged KDA fusion, DFlash2 vs DSpark, EP8 MegaMoE vs TP8, DCP=4 64K sweep ([`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)) |
| [High-concurrency profiling under degraded NVLink (2026-12-08)](results/kimi_k3_b300_20261208/README.md) | Mamba pool unlock (`39 → 72`), Compact+SPS optimization, sync-free `_run_ragged` ([`summary.json`](results/kimi_k3_b300_20261208/summary.json)) |
| [Baseline paired experiment (2026-11-28)](results/kimi_k3_b300_20261128/README.md) | Initial C1 / C16 / C32 results and communication preflight ([`summary.json`](results/kimi_k3_b300_20261128/summary.json)) |
| [Kernel & scheduler patches](patches) | `0002-cutedsl-ragged-kda-verify.patch`, `0003-context-aware-diverse-router-autosps.patch`, upstream PR patches, B300 SPS table |
| [Public reference](results/kimi_k3_b300_20261108/README.md) | SGLang reference using input + output tokens/s/GPU and simulated acceptance length 4.5 |
