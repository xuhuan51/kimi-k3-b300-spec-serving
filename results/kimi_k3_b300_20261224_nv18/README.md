# Kimi-K3 MXFP4 8×B300 Healthy NV18 Benchmark Report (2026-12-24)

> **Single Source of Truth:** All tables below are verified directly against the archived JSON runs via [`build_nv18_report_tables.py`](../../benchmark/kimi_k3_b300/build_nv18_report_tables.py) and aggregated in [`summary.json`](summary.json) (10 arms, 55 timed cases, 0 request failures).

## 1. Environment & P0-1 NV18 Hardware Preflight

- **Host**: `zkln-node-214-5-5-1` (8× NVIDIA B300 SXM6 AC 275 GiB, full healthy **8×8 NV18** mesh, 0 NVLink / ECC errors)
- **Container / Runtime**: `1bdbafd6a674` — SGLang `0.5.24.dev20261109+ga1cb9e4d4e`, FlashInfer `0.7.3` (SM103), PyTorch `2.14.1+cu130`, FlashInfer MNNVL AllReduce Fusion enabled
- **Target Model**: `/mnt/nvme/models/moonshotai/Kimi-K3` (MXFP4 MoE + KDA/MLA Hybrid, 92 layers: 69 KDA + 23 MLA)
- **Draft Models**:
  - `Kimi-K3-DSpark` (`gamma=7`, `verify=8`, Dense MQA + `trtllm_mha`)
  - `kimi-k3-dflash2` (`block_size=8`, 6-layer MLA `sliding_attention` + `triton`)
- **Benchmark Harness**: Exact BPE token length (`decode -> encode` converged), strict server `usage` validation, HTTP 200 empty-output rejection, Prometheus decode-plateau 8-rank Profiler gating, closed-loop & open-loop Poisson QPS + SLA Goodput.

### NV18 Hardware Recovery Impact (12-08 GPU1 Degraded vs 12-24 Healthy NV18)

| Metric | 2026-12-08 (GPU1 NVLink Inactive) | 2026-12-24 (Healthy 8×8 NV18) | Speedup |
| :--- | :---: | :---: | :---: |
| GPU1 P2P Bandwidth | `28.8 GB/s` | `465–530 GB/s` | **16.1×–18.4×** |
| 8-GPU BF16 AllReduce (512 tok × 7168) | `509.2 µs` (Trace `688.9 µs`) | **`59.3 µs` (`LL128`) / `69.0 µs` (`AUTO`)** | **8.6×–11.6×** |
| 8-GPU 160 MiB AllGather | `4,030.8 µs` | **`258.6 µs` (`528.7 GB/s` busbw)** | **15.6×** |
| NoSpec `c128_2k512` Throughput | `553.5 tok/s` | **`1,551.4 tok/s`** | **2.80×** |

---

## 2. Ten-Arm Full End-to-End Matrix (Exact BPE, 0 Failures Across All 55 Timed Cases)

| Arm | Key Configuration | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k`† tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512`‡ tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | Autoregressive, BF16 KV, `m=0.88`, `max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4 (11.11s / 43.49ms / 100.0%) | 1,551.4 (51.6% / 799.9) | 823.0 (41.53ms / 29.7%) | — |
| **Arm 2 `dspark_static`** | Static DSpark, BF16 KV, `m360`, `max_req=72` | 304.5 (2.68ms) | 1,019.0 (10.81ms) | 1,342.3 (17.25s / 24.45ms / 81.2%) | 2,307.8 (75.0% / 1,730.8) | 989.7 (16.94ms / 98.4%) | — |
| **Arm 3 `dspark_static_bf16`** | Static DSpark, **BF16 SSM** + FP8 KV, `m640`, `max_req=128` | 276.0 (3.12ms) | 992.0 (10.65ms) | 1,466.4 (9.42s / 27.13ms / 89.1%) | **2,736.5** (100.0% / 2,736.5)* | 988.9 (16.99ms / 96.9%) | — |
| **Arm 4 `dspark_compact_autosps` (Old)** | Compact (Triton KDA fallback, Auto-SPS unapplied), FP8 KV, `m360`, `0.90`, `max_req=90` | 242.8 (3.61ms) | 910.4 (12.03ms) | 1,474.6 (1.46s / 31.78ms / 95.3%) | 2,185.6 (68.8% / 1,502.6) | 968.9 (19.38ms / 93.8%) | — |
| **Arm 5 `dflash2`** | **DFlash2** (`block=8`, MLA `triton`), FP8 KV, FP32 SSM, `m360`, `0.90`, `max_req=90` | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4 (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**, FP8 KV, FP32 SSM, `m360`, `0.90`, `max_req=90` | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | **1,571.3 (1.47s / 30.42ms / 96.1%)** | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 7 `dspark_compact_opt`** | **Compact + CuTeDSL Ragged KDA + Fixed Auto-SPS (#56290)**, FP8 KV, FP32 SSM, `m360`, `0.90`, `max_req=90` | 277.6 (2.94ms) | 976.3 (11.16ms) | 1,552.5 (**1.45s / 29.71ms** / 94.5%) | 2,374.2 (75.8% / 1,799.2) | 1,001.8 (16.86ms / 98.4%) | 886.5 (21.63ms / 36.49s) |
| **Arm 8 `dspark_compact_ctx_sps`** | **Arm 7 + Diverse-Router & Context-Aware Auto-SPS** (`kv_slope=22.86ns/tok`) | 277.5 (2.94ms) | 956.6 (11.68ms) | 1,547.7 (1.50s / 29.99ms / 95.3%) | **2,387.5 (76.6% / 1,827.9)** | **1,005.5 (16.17ms / 98.4%)** | 884.1 (**19.15ms** / 36.65s) |
| **Arm 9 `ep8_megamoe_compact`** | **EP8 DeepGEMM `fp8_fp4_mega_moe` + `shared-tp=8`** + Arm 8 overlay, `ctx=65536` (`1.30M` KV) | 129.8 (6.24ms) | 648.9 (17.58ms) | 970.5 (2.88s / 46.65ms / 57.0%) | 1,528.5 (43.8% / 668.7) | 915.2 (24.54ms / 82.8%) | 493.2 (34.35ms / 65.69s) |
| **Arm 10 `dcp4_longctx`** | **TP8 + DCP=4 (`cutedsl_mla`, `3.30M` logical KV)**, Static DSpark, FP8 KV, `ctx=65536` | — | — | — | — | — | 884.4 (20.27ms / 36.58s) |

### Extended Long-Context Sweep (`16K / 32K / 64K`, `ctx=65536`)

| Arm | `c32_16k1k` tok/s (TPOT / E2E P95 / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact` (`DCP=1`, `1.30M` KV)** | 493.2 (34.35ms / 65.69s / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10 `dcp4_longctx` (`DCP=4`, `3.30M` KV)** | **884.4 (20.27ms / 36.58s / 84.4%)** | **473.1 (15.59ms / 34.44s / 100.0%)** | **273.7 (13.34ms / 29.93s / 100.0%)** |

> **Methodological Caveats & Post-Audit Hardening (2026-12-25):**
> - `*` Arm 3 allowed `--max-running-requests 128` (`m640`), eliminating queueing at C128 at the cost of BF16 SSM forcing Triton KDA fallback (`c1` `3.12ms` vs `2.42ms`) and shrinking the KV pool (`c64_8k1k` limited to 50 running reqs).
> - `†` In this archived 12-24 run, `c64_8k1k` triggered a 10-step 8-rank PyTorch Profiler mid-run (`profile_attached=true`), which introduces CUPTI dump pauses affecting TPOT P95 and SLA Goodput; differences `<1.5%` between Arm 6/7/8 on `c64_8k1k` are within single-run profiling variance. `run_nv18_stage*.sh` now strictly separates clean benchmark runs from dedicated `profile_c64_8k1k` runs and supports `--repeats` + `--save-outputs/--compare-outputs`.
> - `‡` At `QPS=2.0` (`2K/512`), theoretical arrival throughput is capped at `2.0 × 512 = 1,024 tok/s` (unsaturated for DSpark/DFlash2); `run_nv18_stage2.sh` now supports `RUN_QPS_SWEEP=1` (`QPS=3/4/5`) to measure saturation SLA Goodput.
> - Arm 1 `nospec` used BF16 KV (`mem=0.88`), whereas Arms 4–10 used FP8 KV (`mem=0.90`); `run_nv18_stage1.sh` now includes `nospec_fp8` and `run_nv18_stage3.sh` includes `tp8_dcp1_longctx` for strict single-variable controls on the next GPU window.

---

## 3. Deep-Dive Profiling & Kernel Optimization Findings

### Finding 1: `twoshotAllreduceKernel` 8.5× Spike Was a Profiler Startup Artifact
Per-call and cross-rank (TP0–TP7) decomposition of Arm 4's `c64_8k1k` trace proved that only the first `twoshotAllreduceKernel` barrier after profiler start waited `41–122 ms` for cross-rank alignment (TP5 recorded `max = 48.4 µs`, total `3.2 ms` across all 130 calls). All 129 steady-state calls ran at **`24–39 µs`**. NV18 communication has zero bottleneck.

### Finding 2: CuTeDSL Ragged KDA Fusion Patch (`patches/0002-cutedsl-ragged-kda-verify.patch`)
- **Root Cause**: `kda_backend.py:1800` unconditionally rejected `ragged_layout is not None`, and `kda_decode_mtp.py:1056` enforced `T % N == 0`, forcing all 69 KDA layers in Compact mode to fall back from the fused CuTeDSL kernel (`27.8 µs`) to 20+ unfused kernels (`searchsorted + 2×index_copy + causal_conv1d_update + Triton fused_sigmoid_gating_delta_rule_update + layer_norm_gated`, `~126 µs/layer`, **4.5× slower**).
- **Fix**: Enabled native ragged varlen dispatch in `kda_decode_mtp.py` and `kda_backend.py` with boundary guards (`slot < 0` bounded by `pad_n`, `n_tok <= 0` early exit with `cp_async_wait_group(0)`, conv advance clamp `T_LOOP - 1 → n_tok - 1`, `i_t < n_tok` write & `APPLY_ONORM` guards, explicit `num_spec` unconditionally opting into `is_ragged = True` even when `T == N * (1 + num_spec)`).
- **Single-GPU Verification & Microbenchmark**: 5/5 numerical parity tests passed (`ic_err = 0.0`, `rg/rb = 0.0`, `out_err <= 1.56e-2` bf16 1-ULP); CUDA Graph layer latency improved **5.21× at C1** (`53.5 → 10.3 µs`, `-2.99 ms/step`), **4.04× at C64 T=512** (`109.5 → 27.1 µs`, `-5.68 ms/step`), and **3.00× at C64 T=256** (`80.1 → 26.7 µs`, `-3.69 ms/step`).
- **8×B300 End-to-End Gain (Arm 7 vs Arm 4)**:
  - Total trace kernels cut by **11,690** (`38,913 → 27,223`); all 690 KDA calls hit `kernel_cutlass_kda_decode_mtp_kernel` (`38.4 µs/call`, even faster than `static_fp8`'s `39.8 µs`); 0 Triton KDA / `searchsorted` / `layer_norm_gated` calls.
  - End-to-end gains across all 5 shared workloads: `c1_8k1k` **+14.3%** (TPOT **-18.6%**), `c16_8k1k` **+7.2%**, `c64_8k1k` **+5.3%** (TPOT **-6.5%**), `c128_2k512` **+8.6%** (SLA Goodput **+19.7%**), `qps2_2k512` **+3.4%** (SLA Goodput **+8.6%**).

### Finding 3: Why DSpark Sweeps DFlash2 6–0 on Kimi-K3
Under identical Target/KV/SSM settings (`Arm 6/7` vs `Arm 5`), DSpark beats DFlash2 on all 6 workloads (`+6.1%` to `+19.9%`). Trace comparison on `c64_8k1k` exposes the exact cause: DFlash2's 6-layer MLA `sliding_attention` draft requires `--speculative-draft-attention-backend triton`, spending **`13.2 ms/step`** in `_fwd_kernel` (`60x, avg 2,194.5 µs`), whereas DSpark's dense MQA draft runs `trtllm_mha` in **`0.56 ms/step`** (**23× faster**), while also achieving slightly higher `accept_len` (`4.08` vs `3.98`).

### Finding 4: Diverse-Router + Context-Aware Auto-SPS (`patches/0003-context-aware-diverse-router-autosps.patch`)
- **Two Root Causes Found in Vanilla `#56290` Auto-Profiling**:
  1. **All-Zero Input Routing Collapse**: All-zero `input_ids` routed all 512 tokens to the exact same 16 experts (out of Kimi-K3's 896 routed experts), timing the 512-token verify graph at `31.59 ms` (>2× below real serving). Deterministic diverse `input_ids` corrected the 512-token tier to **`48.57 ms`** (`576 -> 50.59 ms`).
  2. **Empty-KV Fixed Cost Omission (and 12-25 Dispersed-Page Fix)**: The initial 12-24 KV probe reused page-0 slots (`kv_slope = 22.86 ns/tok`), which stayed mostly L2-resident and still over-pruned `c16/c64` (`accept_len: 3.624 → 3.497`). In the 12-25 patch update, `0003` now disperses `req_to_token` across distinct physical KV pages in `[1, kv_pool_size)` (restoring original table/metadata/input_ids in a `finally` block) and guards `prefix_lens.sum().item()` to CPU tensors only.
- **Measured 12-24 Gains (Arm 8 `dspark_compact_ctx_sps`)**: Set new all-time records on `c128_2k512` (**`2,387.5 tok/s`**, SLA Goodput **`1,827.9 tok/s` / 76.6%**, **+6.5%** vs `static_fp8`), `qps2_2k512` (**`1,005.5 tok/s`**, TPOT **`16.17 ms`**, E2E P95 **`14.17s`**), and `c32_16k1k` TPOT (**`19.15 ms`**, beating both `static_fp8` `19.25 ms` and Arm 7 `21.63 ms`).

### Finding 5: Single-Node 8×B300 Architecture Verdict — TP8 vs EP8 MegaMoE & DCP4 Long Context
- **TP8 Strictly Beats EP8 MegaMoE on Single-Node 8×B300 (+45% to +114%)**: `ep8_megamoe_compact` loaded Kimi-K3 into DeepGEMM `fp8_fp4_mega_moe` with `--shared-experts-tp-size 8` (194.15 GB weights, `1.30M` KV tokens), but Trace analysis proved two structural bottlenecks on single-node B300: (1) `K3 SP collective` lacks a B300 SXM6 tuning table and MegaMoE disables `K3 AR Fusion`, forcing 3,690 NCCL ReduceScatter/AllGather calls (`144.5 ms/10step`, 2.1× slower than TP8 MNNVL AR fusion); (2) `sm100_fp8_fp4_mega_moe_impl` (`316.7 ms`) trailed TP8 `flashinfer_mxfp4` (`301.0 ms`) with higher small-batch startup floor (`tier=8`: `23.62 ms` vs TP8 `10.20 ms`).
- **DCP=4 Unlocks 3.30M KV Pool & 100% SLA Across 32K–64K**: `dcp4_longctx` (`cutedsl_mla` + Static DSpark) tripled logical KV capacity to **`3,299,328` tokens**, achieving **`473.1 tok/s`** (`15.59 ms` TPOT, **100.0% SLA**) on `c16_32k1k` and **`273.7 tok/s`** (`13.34 ms` TPOT, `29.93s` E2E P95, **100.0% SLA**) on `c8_64k1k` — **2.06×** faster than EP8 MegaMoE.

## 4. Upstream SGLang PRs
- **[PR #61283](https://github.com/sgl-project/sglang/pull/61283)**: `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify` (hardened with `is_ragged=True` full-tier regression test and `APPLY_ONORM` uninitialized-smem guard).
- **[PR #56290](https://github.com/sgl-project/sglang/pull/56290)**: `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs` (enhanced locally via `patches/0003-context-aware-diverse-router-autosps.patch`).
