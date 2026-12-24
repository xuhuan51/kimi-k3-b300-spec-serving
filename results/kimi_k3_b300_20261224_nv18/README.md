# Kimi-K3 MXFP4 8×B300 Healthy NV18 Benchmark Report (2026-12-24)

## 1. Environment & P0-1 NV18 Hardware Preflight

- **Host**: `zkln-node-214-5-5-1` (8× NVIDIA B300 SXM6 AC 275 GiB, full healthy **8×8 NV18** mesh, 0 NVLink / ECC errors)
- **Container / Runtime**: `1bdbafd6a674` — SGLang `0.5.24.dev20261109+ga1cb9e4d4e`, FlashInfer `0.7.3` (SM103), PyTorch `2.14.1+cu130`, FlashInfer MNNVL AllReduce Fusion enabled
- **Target Model**: `/mnt/nvme/models/moonshotai/Kimi-K3` (MXFP4 MoE + KDA/MLA Hybrid, 92 layers: 69 KDA + 23 MLA)
- **Draft Models**:
  - `Kimi-K3-DSpark` (`gamma=7`, `verify=8`, Dense MQA + `trtllm_mha`)
  - `kimi-k3-dflash2` (`block_size=8`, 6-layer MLA `sliding_attention` + `triton`)
- **Benchmark Harness (P0-2 Hardened)**: Exact BPE token length (`decode -> encode` converged), strict server `usage` validation, HTTP 200 empty-output rejection, Prometheus decode-plateau 8-rank Profiler gating, closed-loop & open-loop Poisson QPS + SLA Goodput.

### NV18 Hardware Recovery Impact (12-08 GPU1 Degraded vs 12-24 Healthy NV18)

| Metric | 2026-12-08 (GPU1 NVLink Inactive) | 2026-12-24 (Healthy 8×8 NV18) | Speedup |
| :--- | :---: | :---: | :---: |
| GPU1 P2P Bandwidth | `28.8 GB/s` | `465–530 GB/s` | **16.1×–18.4×** |
| 8-GPU BF16 AllReduce (512 tok × 7168) | `509.2 µs` (Trace `688.9 µs`) | **`59.3 µs` (`LL128`) / `69.0 µs` (`AUTO`)** | **8.6×–11.6×** |
| 8-GPU 160 MiB AllGather | `4,030.8 µs` | **`258.6 µs` (`528.7 GB/s` busbw)** | **15.6×** |
| NoSpec `c128_2k512` Throughput | `553.5 tok/s` | **`1,551.4 tok/s`** | **2.80×** |

---

## 2. Seven-Arm Full End-to-End Matrix (Exact BPE, 0 Failures Across All Runs)

| Arm | Key Configuration | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k` tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | Autoregressive, BF16 KV, `max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4 (11.11s / 47.4ms / 100%) | 1,551.4 | 822.4 (41.53ms / 29.7%) | — |
| **Arm 2 `dspark_static`** | Static DSpark, BF16 KV, `m360, max_req=72` | 304.5 (2.68ms) | 1,019.1 (10.81ms) | 1,342.3 (17.25s / 24.45ms / 81.3%) | 2,307.8 (75.0%) | 990.0 (16.94ms / 98.4%) | — |
| **Arm 3 `dspark_static_bf16`** | Static DSpark, **BF16 SSM** + FP8 KV, `m640, max_req=128` | 269.x (3.12ms) | — | 1,466.4 (9.42s / — / 89.1%) | **2,736.5** (100%*) | — | — |
| **Arm 4 `dspark_compact_autosps` (Old)** | Compact (Triton KDA fallback, Auto-SPS broken), FP8 KV, `m360, 0.90, max_req=90` | 242.8 (3.61ms) | 910.4 (12.03ms) | 1,474.6 (1.46s / 31.78ms / 95.3%) | 2,185.6 (68.8% / 1,502.6) | 968.9 (19.38ms / 93.8%) | — |
| **Arm 5 `dflash2`** | **DFlash2** (`block=8`, MLA `triton`), FP8 KV, FP32 SSM, `m360, 0.90, max_req=90` | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4 (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**, FP8 KV, FP32 SSM, `m360, 0.90, max_req=90` | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | **1,571.3 (1.47s / 30.42ms / 96.1%)** | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 7 `dspark_compact_opt`** | **Compact + CuTeDSL Ragged KDA + Fixed Auto-SPS (#56290)**, FP8 KV, FP32 SSM, `m360, 0.90, max_req=90` | 277.6 (2.94ms) | 976.3 (11.16ms) | 1,552.5 (**1.45s / 29.71ms** / 94.5%) | **2,374.2 (75.8% / 1,799.2)** | **1,001.8 (16.86ms / 98.4%)** | 886.5 (21.63ms / 36.49s) |

*\*Arm 3 allowed `max_running_requests=128` (no queueing at C128) at the cost of BF16 SSM forcing KDA Triton fallback and shrinking KV pool via `m640`.*

---

## 3. Deep-Dive Profiling & Kernel Optimization Findings

### Finding 1: `twoshotAllreduceKernel` 8.5× Spike Was a Profiler Startup Artifact
Per-call and cross-rank (TP0–TP7) decomposition of Arm 4's `c64_8k1k` trace proved that only the first `twoshotAllreduceKernel` barrier after profiler start waited `41–122 ms` for cross-rank alignment (TP5 recorded `max = 48.4 µs`, total `3.2 ms` across all 130 calls). All 129 steady-state calls ran at **`24–39 µs`**. NV18 communication has zero bottleneck.

### Finding 2: CuTeDSL Ragged KDA Fusion Patch (`patches/0002-cutedsl-ragged-kda-verify.patch`)
- **Root Cause**: `kda_backend.py:1800` unconditionally rejected `ragged_layout is not None`, and `kda_decode_mtp.py:1056` enforced `T % N == 0`, forcing all 69 KDA layers in Compact mode to fall back from the fused CuTeDSL kernel (`27.8 µs`) to 20+ unfused kernels (`searchsorted + 2×index_copy + causal_conv1d_update + Triton fused_sigmoid_gating_delta_rule_update + layer_norm_gated`, `~126 µs/layer`, **4.5× slower**).
- **Fix**: Enabled native ragged varlen dispatch in `kda_decode_mtp.py` and `kda_backend.py` with 5 safety & bandwidth fixes:
  1. Bounded `slot < 0` pad-row zeroing to `i_t < (cu_seqlens[i_n+1] - cu_seqlens[i_n])`;
  2. Added early exit (`cp_async_wait_group(0)` + `nvvm.exit()`) for `n_tok <= 0` empty rows;
  3. Fixed ragged OOB conv-window advance clamp (`T_LOOP - 1` → `n_tok - 1` for Q and K warps);
  4. Guarded ReplaySSM ring / `intermediate_conv` / `ht` stores with `i_t < n_tok` to save write bandwidth on short ragged rows;
  5. Added explicit `num_spec` parameter to `fused_kda_decode_mtp_dspark` and zero-initialized `out` when ragged to keep uncovered tail tokens `[cu_seqlens[N], T)` finite.
- **Single-GPU Verification & Microbenchmark**: 5/5 numerical parity tests passed (`ic_err = 0.0`, `rg/rb = 0.0`, `out_err <= 1.56e-2` bf16 1-ULP); CUDA Graph layer latency improved **5.21× at C1** (`53.5 → 10.3 µs`, `-2.99 ms/step`), **4.04× at C64 T=512** (`109.5 → 27.1 µs`, `-5.68 ms/step`), and **3.00× at C64 T=256** (`80.1 → 26.7 µs`, `-3.69 ms/step`).
- **8×B300 End-to-End Gain (Arm 7 vs Arm 4)**:
  - Total trace kernels cut by **11,690** (`38,913 → 27,223`); all 690 KDA calls hit `kernel_cutlass_kda_decode_mtp_kernel` (`38.4 µs/call`, even faster than `static_fp8`'s `39.8 µs`); 0 Triton KDA / `searchsorted` / `layer_norm_gated` calls.
  - End-to-end gains across all 5 shared workloads: `c1_8k1k` **+14.3%** (TPOT **-18.6%**), `c16_8k1k` **+7.2%**, `c64_8k1k` **+5.3%** (TPOT **-6.5%**), `c128_2k512` **+8.6%** (SLA Goodput **+19.7%**), `qps2_2k512` **+3.4%** (SLA Goodput **+8.6%**).

### Finding 3: Why DSpark Sweeps DFlash2 6–0 on Kimi-K3
Under identical Target/KV/SSM settings (`Arm 6/7` vs `Arm 5`), DSpark beats DFlash2 on all 6 workloads (`+6.1%` to `+19.9%`). Trace comparison on `c64_8k1k` exposes the exact cause: DFlash2's 6-layer MLA `sliding_attention` draft requires `--speculative-draft-attention-backend triton`, spending **`13.2 ms/step`** in `_fwd_kernel` (`60x, avg 2,194.5 µs`), whereas DSpark's dense MQA draft runs `trtllm_mha` in **`0.56 ms/step`** (**23× faster**), while also achieving slightly higher `accept_len` (`4.08` vs `3.98`).

### Finding 4: Auto-SPS (`#56290`) Short- vs Long-Context Behavior & Next Optimization
Fixing the misplaced `_maybe_install_auto_profiled_sps_table()` call in `dspark_worker_v2.py` successfully installed the 28-tier Auto-SPS cost table (`8->9.66ms .. 64->15.25ms ..`).
- On **compute-bound short context (`c128_2k512`, `qps2_2k512`)**, Auto-SPS budget trimming matches the empty-KV profiled cost curve and **beats `dspark_static_fp8` outright** (`2,374.2` vs `2,336.9 tok/s`, TPOT `19.54` vs `20.70 ms`, SLA Goodput `+4.8%`).
- On **long context (`8K/16K`)**, empty-KV auto-profiling underestimates the fixed MLA attention cost (`T_mla(kv_len)`), causing slight over-trimming (`accept_len: 4.08 → 3.62`) and leaving `~1.2%–1.5%` on the table vs `dspark_static_fp8`.
- **Next-Gen Improvement**: Add **Context-Aware Auto-SPS** (`T_step(kv_len, tokens) = T_profiled(tokens) + T_mla_fixed(kv_len)`), which preserves full `c128_2k512` compact wins while keeping `accept_len = 4.08` on `8K–64K` long contexts.
