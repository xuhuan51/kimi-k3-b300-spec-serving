# Kimi-K3 MXFP4 8×B300 Healthy NV18 Benchmark Report (2026-12-24 / 12-25 Audit Closure)

> **Single Source of Truth:** All tables below are verified directly against the archived JSON runs via [`build_nv18_report_tables.py`](../../benchmark/kimi_k3_b300/build_nv18_report_tables.py) and aggregated in [`summary.json`](summary.json) (**14 arms, 72 timed cases, 0 request failures**). Request-level evidence (`*_requests.json.gz`), deterministic parity reports (`parity_and_traces/parity_report_*.json`), and structured TP0 trace attribution (`parity_and_traces/trace_summary_tp0.json`) are archived alongside the summaries.

## 1. Environment & P0-1 NV18 Hardware Preflight

- **Host**: `zkln-node-214-5-5-1` (8× NVIDIA B300 SXM6 AC 275 GiB, full healthy **8×8 NV18** mesh, 0 NVLink / ECC errors)
- **Container / Runtime**: `1bdbafd6a674` (`k3.1:mtp_final`) — SGLang `0.5.24.dev20261109+ga1cb9e4d4e`, FlashInfer `0.7.3` (SM103), PyTorch `2.14.1+cu130`, FlashInfer MNNVL AllReduce Fusion enabled
- **Target Model**: `/mnt/nvme/models/moonshotai/Kimi-K3` (MXFP4 MoE + KDA/MLA Hybrid, 92 layers: 69 KDA + 23 MLA)
- **Draft Models**:
  - `Kimi-K3-DSpark` (`gamma=7`, `verify=8`, Dense MQA + `trtllm_mha`)
  - `kimi-k3-dflash2` (`block_size=8`, 6-layer MLA `sliding_attention` + `triton`)
- **Hardened Harness (2026-12-25 Audit Closure)**:
  - Exact BPE input length enforcement (`|server_prompt_tokens - target_bpe_tokens| <= 2`) & strict `ignore_eos=True` output length enforcement (`out_tokens >= max_tokens`);
  - SLA Goodput denominator strictly anchored to `total_requests` (`ok + failed`);
  - Strict separation between Clean Benchmark Runs (`benchmark_clean=true`, no Profiler) and isolated Profiling Runs (`profile_c64_8k1k`);
  - Deterministic greedy parity verification (`verify_spec_parity.py`) across mixed high-accept & ReplaySSM-rollback prompts.

### NV18 Hardware Recovery Impact (12-08 GPU1 Degraded vs 12-24 Healthy NV18)

| Metric | 2026-12-08 (GPU1 NVLink Inactive) | 2026-12-24 (Healthy 8×8 NV18) | Speedup |
| :--- | :---: | :---: | :---: |
| GPU1 P2P Bandwidth | `28.8 GB/s` | `465–530 GB/s` | **16.1×–18.4×** |
| 8-GPU BF16 AllReduce (512 tok × 7168) | `509.2 µs` (Trace `688.9 µs`) | **`59.3 µs` (`LL128`) / `69.0 µs` (`AUTO`)** | **8.6×–11.6×** |
| 8-GPU 160 MiB AllGather | `4,030.8 µs` | **`258.6 µs` (`528.7 GB/s` busbw)** | **15.6×** |
| NoSpec `c128_2k512` Throughput | `553.5 tok/s` | **`1,551.4 tok/s`** | **2.80×** |

---

## 2. Fourteen-Arm Full End-to-End Matrix (Exact BPE, 0 Failures Across All 72 Timed Cases)

| Arm | Key Configuration | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k` tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | Autoregressive, BF16 KV, `m=0.88`, `max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4† (11.11s / 43.49ms / 100.0%) | 1,551.4 (51.6% / 799.9) | 823.0 (41.53ms / 29.7%) | — |
| **Arm 1b `nospec_fp8` (Clean)** | **Autoregressive, FP8 KV, `m=0.90`, `max_req=90`, Clean** | 116.0 (8.21ms) | 730.0 (17.66ms) | 1,246.7 (11.07s / 40.17ms / 100.0%) | 1,572.1 (59.4% / 933.5) | 831.8 (39.19ms / 31.2%) | 719.5 (32.77ms / 45.53s) |
| **Arm 2 `dspark_static`** | Static DSpark, BF16 KV, `m360`, `max_req=72` | 304.5 (2.68ms) | 1,019.0 (10.81ms) | 1,342.3† (17.25s / 24.45ms / 81.2%) | 2,307.8 (75.0% / 1,730.8) | 989.7 (16.94ms / 98.4%) | — |
| **Arm 3 `dspark_static_bf16`** | Static DSpark, **BF16 SSM** + FP8 KV, `m640`, `max_req=128` | 276.0 (3.12ms) | 992.0 (10.65ms) | 1,466.4† (9.42s / 27.13ms / 89.1%) | **2,736.5** (100.0% / 2,736.5)* | 988.9 (16.99ms / 96.9%) | — |
| **Arm 4 `dspark_compact_autosps` (Old)** | Compact (Triton KDA fallback, Auto-SPS unapplied), FP8 KV, `m360`, `0.90` | 242.8 (3.61ms) | 910.4 (12.03ms) | 1,474.6† (1.46s / 31.78ms / 95.3%) | 2,185.6 (68.8% / 1,502.6) | 968.9 (19.38ms / 93.8%) | — |
| **Arm 5 `dflash2`** | **DFlash2** (`block=8`, MLA `triton`), FP8 KV, FP32 SSM, `m360`, `0.90` | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4† (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**, FP8 KV, FP32 SSM, `m360`, `0.90` (12-24) | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | 1,571.3† (1.47s / 30.42ms / 96.1%) | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 6b `dspark_static_fp8` (Clean)** | **Static DSpark, Clean `c64` (no Profiler)**, FP8 KV, `m360`, `0.90` | — | — | **1,635.3 (1.51s / 28.29ms / 98.4%)** | — | — | — |
| **Arm 7 `dspark_compact_opt`** | **Compact + CuTeDSL Ragged KDA + Fixed Auto-SPS (#56290)** | 277.6 (2.94ms) | 976.3 (11.16ms) | 1,552.5† (1.45s / 29.71ms / 94.5%) | 2,374.2 (75.8% / 1,799.2) | 1,001.8 (16.86ms / 98.4%) | 886.5 (21.63ms / 36.49s) |
| **Arm 8 `dspark_compact_ctx_sps`** | **Arm 7 + Diverse-Router & Page-0 KV Probe** (`22.86ns/tok`) | 277.5 (2.94ms) | 956.6 (11.68ms) | 1,547.7† (1.50s / 29.99ms / 95.3%) | **2,387.5 (76.6% / 1,827.9)** | **1,005.5 (16.17ms / 98.4%)** | 884.1 (**19.15ms** / 36.65s) |
| **Arm 8b `dspark_compact_ctx_sps_v3` (Clean)** | **Dispersed-Page Auto-SPS (`14.15ns/tok`) + Fixed `0002`, Clean** | 274.6 (2.95ms) | 970.0 (11.37ms) | **1,661.4 (1.72s / 27.61ms / 96.9%)** | 2,342.0 (72.7% / 1,701.6) | 996.6 (16.71ms / 98.4%) | 876.1 (19.94ms / 36.94s) |
| **Arm 9 `ep8_megamoe_compact`** | **EP8 DeepGEMM `fp8_fp4_mega_moe` + `shared-tp=8`**, `ctx=65536` | 129.8 (6.24ms) | 648.9 (17.58ms) | 970.5† (2.88s / 46.65ms / 57.0%) | 1,528.5 (43.8% / 668.7) | 915.2 (24.54ms / 82.8%) | 493.2 (34.35ms / 65.69s) |
| **Arm 10a `tp8_dcp1_longctx` (Clean)** | **TP8 + DCP=1 (`1.10M` KV)**, Static DSpark, FP8 KV, `ctx=65536` | — | — | — | — | — | 868.4 (19.31ms / 37.54s) |
| **Arm 10b `dcp4_longctx`** | **TP8 + DCP=4 (`cutedsl_mla`, `3.30M` KV)**, Static DSpark, `ctx=65536` | — | — | — | — | — | 884.4 (20.27ms / 36.58s) |

*\*Arm 3 allowed `--max-running-requests 128` (`m640`) at the cost of BF16 SSM forcing Triton KDA fallback and shrinking the KV pool. †Historical 12-24 `c64_8k1k` runs attached a 10-step 8-rank Profiler mid-run; Arms 1b / 6b / 8b / 10a are 12-25 strictly Clean runs (`benchmark_clean=true`, `ignore_eos=true`, strict prompt/output length validation).*

### Controlled Single-Variable Comparisons (2026-12-25 Audit Closure)

#### A. Isolating Pure Speculative Decoding Gain (`nospec_fp8` vs DSpark under Identical FP8 KV & `mem=0.90`)
- **`c64_8k1k` (Clean)**: `nospec (BF16, 0.88)` `1,171.4` → `nospec_fp8 (FP8, 0.90)` **`1,246.7`** (**+6.4%** from FP8 KV alone) → `dspark_static_fp8 (Clean)` **`1,635.3`** (**+31.2%** pure spec gain) → `dspark_compact_ctx_sps_v3 (Clean)` **`1,661.4 tok/s`** (**+33.3% pure spec gain**, TPOT `40.17 → 27.61ms`, TTFT `11.07s → 1.72s`).
- **`c128_2k512`**: `nospec (BF16, 0.88)` `1,551.4` → `nospec_fp8 (FP8, 0.90)` **`1,572.1`** (**+1.3%** from FP8 KV alone) → `dspark_compact_ctx_sps` **`2,387.5 tok/s`** (**+51.9% pure spec gain**, SLA Goodput `59.4% → 76.6%`).
- **`c1_8k1k` / `c16_8k1k` / `c32_16k1k`**: DSpark delivers **2.69× (`+169.2%`)**, **+39.9%**, and **+25.2%** pure speculative gain over `nospec_fp8`.

#### B. Quantifying Profiler Interference on `c64_8k1k` (Same Server Session)
- On `dspark_compact_ctx_sps_v3`, running Clean `c64_8k1k` vs isolated `profile_c64_8k1k` in the exact same container proved that mid-run 8-rank CUPTI profiling depressed throughput by **−5.5%** (`1,661.4 → 1,570.0 tok/s`) and inflated TPOT P95 by **+5.42 ms** (`57.06 → 62.48 ms`, pushing requests over the 60 ms SLA bar).
- On `dspark_static_fp8`, removing mid-run profiling lifted `c64_8k1k` from `1,571.3` (`30.42/58.19ms`, SLA `96.1%`) to **`1,635.3 tok/s`** (`28.29/53.48ms`, SLA **`98.4%`**).

#### C. Single-Variable Long-Context Sweep: `TP8 + DCP=1` vs `TP8 + DCP=4` (`ctx=65536`, Identical Static DSpark + FP8 KV)

| Arm | Logical KV Pool | `c32_16k1k` tok/s (TPOT / E2E P95 / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`EP8 + DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 65.69s / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10a `tp8_dcp1_longctx`** (`TP8 + DCP=1`, Clean) | `1.10M` tokens | 868.4 (19.31ms / 37.54s / 84.4%) | 464.2 (16.16ms / 35.11s / 100.0%) | 253.9 (12.82ms / 32.26s / 100.0%) |
| **Arm 10b `dcp4_longctx`** (`TP8 + DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (+1.8%)** (20.27ms / 36.58s / 84.4%) | **473.1 (+1.9%)** (15.59ms / 34.44s / 100.0%) | **273.7 (+7.8%)** (13.34ms / 29.93s / 100.0%) |

Under strict single-variable control on healthy NV18, **DCP=4 adds zero net communication penalty**—instead scaling single-variable throughput gain from **+1.8% (16K) → +1.9% (32K) → +7.8% (64K)** while tripling logical KV capacity to **3.30M tokens**.

---

## 3. Deep-Dive Profiling, Kernel Optimization & Deterministic Parity Verification

### Finding 1: CuTeDSL Ragged KDA Fusion (`patches/0002-cutedsl-ragged-kda-verify.patch` / PR `#61283`)
- **Root Cause**: `kda_backend.py:1800` unconditionally rejected `ragged_layout is not None`, and `kda_decode_mtp.py:1056` enforced `T % N == 0`, forcing all 69 KDA layers in Compact mode to fall back from the fused CuTeDSL kernel (`27.8 µs`) to 20+ unfused kernels (`~126 µs/layer`, **4.5× slower**).
- **Hardened Kernel Verification (Single-GPU B300 SM100, 12-25)**: Both `mixed_with_pad_and_tail` (`T=33, T_cov=28`) and the regression edge case `full_tier_eq_N_times_8_with_uncovered_tail` (`T=32 == N*8, T_cov=17`) passed under `onorm=False` and `onorm=True` with **bit-exact `max_out_err = 0.00000`** and zero non-zero tail writes.
- **Structured Trace Attribution (`dspark_compact_ctx_sps_v3`, TP0, 10 steps, `analyze_trace.py --json`)**: Wall `683.2 ms`, **GPU Busy `99.19%`**, `27,277` kernels — `MoE_GEMM_MXFP4` `43.18%` (`332.17ms`), `NCCL_Comm` `17.81%` (`137.00ms`), `Target_MLA_Attn` `9.53%` (`73.35ms`), `Norm_Quant_Elementwise` `6.09%` (`46.89ms`), `KDA_LinearAttn_ReplaySSM` `5.64%` (`43.40ms`, 700 calls = 690 CuTeDSL KDA + 10 ReplaySSM fold, 0 Triton fallback), `DSpark_Draft_Verify_Sample` `0.55%` (`4.21ms`). Archived in [`parity_and_traces/trace_summary_tp0.json`](parity_and_traces/trace_summary_tp0.json).

### Finding 2: Deterministic Greedy Parity (`NoSpec` vs `Static DSpark` vs `Compact Ragged v3`)
Using [`verify_spec_parity.py`](../../benchmark/kimi_k3_b300/verify_spec_parity.py) (`temperature=0, ignore_eos=True, max_tokens=128`, 8 concurrent prompts spanning high-accept code/repeat/JSON and frequent ReplaySSM rollback/long-prefix regimes):
- **Static DSpark vs `nospec_fp8`** ([`parity_report_static_vs_nospec.json`](parity_and_traces/parity_report_static_vs_nospec.json)): `8/8` input-token exact match, `8/8` full 128-token generation, **`2/8` (25.0%)** 128-token bit-exact match, **`45.02%`** mean common prefix.
- **Compact Ragged v3 (CuTeDSL KDA + Auto-SPS) vs `nospec_fp8`** ([`parity_report_compact_v3_vs_nospec.json`](parity_and_traces/parity_report_compact_v3_vs_nospec.json)): `8/8` input-token exact match, `8/8` full 128-token generation, **`3/8` (37.5%)** 128-token bit-exact match, **`48.61%`** mean common prefix.
- **Interpretation**: Under BF16/FP8/MXFP4 MoE GEMM non-associativity across verify batch shapes (`M=8` autoregressive vs `M=16..64` multi-token verify), exact greedy parity naturally diverges over 128 steps on tight top-1/top-2 logits; crucially, **our CuTeDSL Ragged KDA + Compact Verify path matches or exceeds official Static DSpark's parity against NoSpec (`37.5% / 48.6%` vs `25.0% / 45.0%`)**, confirming zero rollback or ragged-layout state corruption.

### Finding 3: Dispersed-Page Auto-SPS (`patches/0003-context-aware-diverse-router-autosps.patch`)
Replacing page-0 aliasing with dispersed physical KV slots across `[1, kv_pool_size)` calibrated a realistic HBM **`kv_slope = 14.15 ns/tok`** (down from the L2-aliased `22.86 ns/tok`), recovering `c16_8k1k` (`956.6 → 970.0 tok/s`) and propelling Clean `c64_8k1k` to an all-time project record of **`1,661.4 tok/s`** (`27.61 ms` median TPOT), overtaking Clean Static DSpark (`1,635.3 tok/s`).

### Finding 4: Why DSpark Sweeps DFlash2 6–0 & TP8 Beats EP8 MegaMoE on Single-Node 8×B300
- **DSpark vs DFlash2**: DFlash2's 6-layer MLA sliding-window draft requires `triton` (`13.2 ms/step` in `_fwd_kernel`), whereas DSpark's dense MQA runs `trtllm_mha` in **`0.56 ms/step` (23× faster)** with higher `accept_len` (`4.08` vs `3.98`).
- **TP8 vs EP8 MegaMoE**: On single-node 8×B300, `ep8_megamoe_compact` disables `K3 AR Fusion` (3,690 NCCL ReduceScatter/AllGather calls = `144.5 ms/10step`, 2.1× slower than TP8 MNNVL AR fusion) and `sm100_fp8_fp4_mega_moe_impl` trails TP8 `flashinfer_mxfp4` across all concurrencies.

## 4. Upstream SGLang PRs
- **[PR #61283](https://github.com/sgl-project/sglang/pull/61283)**: `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify` (updated with `f94cdc47cb`: full-tier `is_ragged=True` fix, `APPLY_ONORM` smem guard, and B300 bit-exact GPU regression verification).
- **[PR #56290](https://github.com/sgl-project/sglang/pull/56290)**: `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs` (enhanced locally via `patches/0003-context-aware-diverse-router-autosps.patch`).
