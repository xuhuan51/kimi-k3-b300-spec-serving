<h1 align="center">Kimi-K3 on 8×B300: Speculative Serving &amp; CuTeDSL Optimization</h1>

<p align="center">
  <strong>Full-stack speculative decoding, SM100 CuTeDSL kernel fusion &amp; serving architecture study for Kimi-K3 (2.8T) on 8× NVIDIA B300</strong>
</p>

<p align="center">
  8× B300 (NV18) &nbsp;·&nbsp; Kimi-K3 MXFP4 (69 KDA + 23 MLA) &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; CuTeDSL Ragged KDA &nbsp;·&nbsp; Auto-SPS &nbsp;·&nbsp; DCP=4
</p>

<p align="center">
  <a href="#production-decision-guide-18b300">Deployment Playbook</a> &nbsp;·&nbsp;
  <a href="#four-engineering-breakthroughs">Key Breakthroughs</a> &nbsp;·&nbsp;
  <a href="#healthy-nv18-benchmark-14-arms--72-cases">14-Arm Benchmark</a> &nbsp;·&nbsp;
  <a href="#upstream-sglang-contributions">Upstream PRs</a> &nbsp;·&nbsp;
  <a href="#reproduce--audit">Reproduce</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

An end-to-end, hardware-verified serving optimization study of **Kimi-K3 MXFP4 (2.8T total, hybrid 69-layer KDA linear attention + 23-layer MLA)** on a single **8× NVIDIA B300 SXM6 AC (275 GiB/GPU)** node—combining NVLink hardware fault diagnosis, **14 controlled arms (72 timed cases, Exact BPE, 0 failures)**, clean-vs-profiling isolation, deterministic NoSpec parity verification, **SM100 CuTeDSL Ragged KDA kernel fusion**, and **Dispersed-Page Auto-SPS**.

<table>
  <tr>
    <td align="center" width="25%"><h2>1,661.4 tok/s</h2>Clean C64 8K/1K<br/><sub>+33.3% pure spec vs FP8 NoSpec</sub></td>
    <td align="center" width="25%"><h2>2,387.5 tok/s</h2>C128 2K/512<br/><sub>+51.9% pure spec vs FP8 NoSpec</sub></td>
    <td align="center" width="25%"><h2>5.21× / 4.04×</h2>KDA Layer Speedup<br/><sub>CuTeDSL Ragged (0.00000 GPU err)</sub></td>
    <td align="center" width="25%"><h2>4 PRs</h2>Upstream SGLang<br/><sub>#61283 · #56290 · #56251 · #56258</sub></td>
  </tr>
</table>

> **Hardware Timeline & Audit Provenance:** Earlier archived runs ([2026-11-28](results/kimi_k3_b300_20261128/README.md), [2026-12-08](results/kimi_k3_b300_20261208/README.md)) were recorded while **GPU 1 NVLink was `inActive`** (`28.8 GB/s` P2P fallback to PCIe/NCCL). After restoring the full **8×8 `NV18` mesh** (`465–530 GB/s` P2P, `59.3 µs` 512-tok AllReduce, 0 NCCL in TP8 decode), the [2026-12-24 / 12-25 NV18 suite](results/kimi_k3_b300_20261224_nv18/README.md) completed 14 controlled arms with strict input/output length enforcement, total-request SLA denominators, clean `c64` measurements, deterministic NoSpec parity reports, compressed per-request logs (`*_requests.json.gz`), and structured TP0 trace attribution ([`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)).

## Production Decision Guide (1×8×B300)

| Target Workload | Recommended Config | Hardware-Verified Verdict |
| :--- | :--- | :--- |
| **Low-latency interactive (`C1–C16`, `8K–16K`)** | **TP8 + Static DSpark** (`FP8 KV`, `FP32 SSM`, `m360`, `mem=0.90`) | **312.3 tok/s (`2.42 ms` TPOT)** at C1 (**2.69×** vs `nospec_fp8`), avoiding ragged host/planner overhead at tiny batches |
| **High-concurrency serving (`C64–C128`, `2K–8K`)** | **TP8 + Compact Ragged DSpark + CuTeDSL KDA (`#61283`) + Dispersed-Page Auto-SPS (`0003`)** | **1,661.4 tok/s (`27.61 ms` TPOT)** on Clean `c64_8k1k` (**+33.3%** pure spec, overtaking Clean Static `1,635.3`); **2,387.5 tok/s** on `c128_2k512` (**+51.9%** pure spec) |
| **Long-context serving (`16K–64K`, `ctx=65536`)** | **TP8 + DCP=4 (`cutedsl_mla`) + DSpark** | Triples logical KV pool to **3.30M tokens (3.0×)** with **zero negative comm tax**—single-variable **+1.8% → +1.9% → +7.8%** over `TP8 + DCP=1`, **100% SLA** at 32K/64K |
| **Avoid on single-node 8×B300** | **EP8 DeepGEMM MegaMoE** & **DFlash2 (MLA Triton draft)** | Single-node EP8 disables `K3 AR Fusion` (3,690 NCCL calls, **−35% to −53%** vs TP8); DFlash2 Triton draft takes `13.2 ms/step` (**23×** slower than DSpark `trtllm_mha`) |

## Four Engineering Breakthroughs

### 1. CuTeDSL Ragged KDA Kernel Fusion ([PR #61283](https://github.com/sgl-project/sglang/pull/61283) · [`0002` patch](patches/0002-cutedsl-ragged-kda-verify.patch))
- **Debunked a false collective alarm:** Per-call, all-8-rank trace analysis proved an apparent 8.5× `twoshotAllreduceKernel` spike was merely a step-0 profiler alignment barrier (`24–39 µs` steady-state).
- **Root-caused a 4.5× silent fallback:** `kda_backend.py` unconditionally rejected `ragged_layout` and `kda_decode_mtp.py` required `T % N == 0`, forcing all **69 KDA layers** in Compact mode onto 20+ unfused Triton/elementwise kernels (`~126 µs/layer`).
- **SM100 CuTeDSL kernel fixes & verification:** Enabled native varlen ragged verify with bounded `slot < 0` pad zeroing, `n_tok <= 0` PDL-safe early exit (`cp_async_wait_group(0)`), Phase 1 conv clamp fix (`T_LOOP - 1 → n_tok - 1`), Phase 3 `APPLY_ONORM` uninitialized-smem guard, and full-tier `T == N * (1 + num_spec)` uncovered-tail zeroing.
- **Measured impact:** Single-GPU B300 regression passes **4/4 bit-exact (`max_out_err = 0.00000`)** with **5.21× (C1)** / **4.04× (C64)** layer speedup; 8×B300 E2E eliminates **11,690 kernels/10 steps** (`99.19%` GPU busy, 0 Triton fallback) and lifts Compact **+5.3% to +14.3%** across all scenarios.

### 2. Auto-SPS Hardware-Aware Calibration ([PR #56290](https://github.com/sgl-project/sglang/pull/56290) · [`0003` patch](patches/0003-context-aware-diverse-router-autosps.patch))
- **Startup auto-profiling (PR `#56290`):** Replays all 28 captured ragged verify CUDA graphs at startup and broadcasts TP0 latencies so every rank constructs a bit-identical SPS cost table with zero manual tuning.
- **Fixed MoE routing collapse:** All-zero dummy `input_ids` routed all 512 tokens to the exact same 16 of 896 experts (`31.59 ms` underestimated cost). Deterministic diverse `input_ids` corrected the 512-tok tier to **`48.65 ms`**.
- **Fixed Page-0 L2 cache aliasing:** Initial empty-KV / page-0 KV probes stayed L2-resident on B300 (`22.86 ns/tok`), causing long-context over-pruning. Dispersing temporary probe slots across `[1, kv_pool_size)` (with `finally:` state restoration and zero-D2H CPU `seq_lens_sum`) calibrated real HBM **`kv_slope = 14.15 ns/tok`**, lifting Clean `c64_8k1k` to a project-best **`1,661.4 tok/s`** (`27.61 ms` TPOT).

### 3. Controlled Single-Variable Proof (`nospec_fp8` & `TP8 + DCP=1 vs DCP=4`)
- **Pure speculative gain isolated (`nospec_fp8`):** Under identical FP8 KV and `mem=0.90`, FP8 KV alone contributes `+1.3%` (`c128`) and `+6.4%` (`c64`). Pure DSpark speculation adds **+51.9%** on `c128_2k512` (`1,572.1 → 2,387.5`), **+33.3%** on Clean `c64_8k1k` (`1,246.7 → 1,661.4`, TTFT `11.07s → 1.72s`), and **2.69×** on `c1_8k1k`.
- **Single-variable DCP=4 gain (`tp8_dcp1_longctx` vs `dcp4_longctx`):** Holding TP8 / Static DSpark / FP8 KV / `ctx=65536` strictly identical, `DCP=4` delivers **+1.8% (16K)**, **+1.9% (32K)**, and **+7.8% (64K)** while expanding logical KV capacity **3.0× (`1.10M → 3.30M`)**.
- **DSpark vs DFlash2 & TP8 vs EP8 MegaMoE:** DSpark sweeps DFlash2 **6–0 (`+6.1%` to `+19.9%`)** because DFlash2's 6-layer MLA draft runs Triton `_fwd_kernel` (`13.2 ms/step`) vs DSpark `trtllm_mha` (`0.56 ms/step`, **23× faster**). TP8 beats single-node EP8 MegaMoE by **+45% to +114%** because MegaMoE disables `K3 AR Fusion` (3,690 NCCL ops = `144.5 ms/10step`).

### 4. Audit-Grade Benchmark & Correctness Harness
- **Quantified & eliminated Profiler contamination:** Same-container comparison on `dspark_compact_ctx_sps_v3` proved mid-run 8-rank CUPTI profiling cuts throughput by **−5.5%** (`1,661.4 → 1,570.0 tok/s`) and inflates TPOT P95 by **+5.42 ms** (`57.06 → 62.48 ms`). All stage runners now isolate Clean runs from dedicated `profile_c64_8k1k` runs.
- **Anti-silent-failure validation:** [`run_profile_window.py`](benchmark/kimi_k3_b300/run_profile_window.py) enforces Exact BPE input length (`±2`), full `max_tokens` output length under `ignore_eos=True`, and total-request SLA denominators (locked by adversarial unit tests).
- **Deterministic NoSpec parity (HTTP text level):** [`verify_spec_parity.py`](benchmark/kimi_k3_b300/verify_spec_parity.py) validates 8 concurrent high-accept + ReplaySSM-rollback prompts (`temperature=0, ignore_eos=True`): Compact Ragged v3 achieves **37.5% exact / 48.61% prefix** against `nospec_fp8` (≥ official Static DSpark's **25.0% / 45.02%**, `8/8` input/output lengths exact).
- **Controlled multi-step ReplaySSM state, logits & token-ID parity (B300 SM100, 2026-12-26):** Because HTTP text parity alone cannot prove ReplaySSM rollback correctness, [`verify_ragged_replayssm_parity.py`](benchmark/kimi_k3_b300/verify_ragged_replayssm_parity.py) holds real Kimi-K3 checkpoint weights (Layers `0/1/2` KDA TP8 shard, `embed_tokens`, `lm_head` `163,840`), fixed initial KV/SSM/conv states, and multi-step schedules strictly identical across **5 paths** (No-Rollback Autoregressive, Original Triton Ragged, Official Static Dense, Optimized Ragged CuTeDSL Eager & CUDA Graph), passing **6/6 positive suites + 3/3 mutation negative controls** (`0.00e+00` bit-exact SSM/conv/KV/logits & `100.0%` token IDs vs Static Dense & CUDA Graph Eager; Layer-0 SSM `0.00e+00–2.23e-5` & `0` non-tie token mismatches across 1,700+ verified tokens vs Original Triton & No-Rollback Autoregressive; `0` canary/tail/pad violations; archived in [`verify_ragged_replayssm_parity.json`](results/kimi_k3_b300_20261224_nv18/parity_and_traces/verify_ragged_replayssm_parity.json)).

## Healthy NV18 Benchmark (14 Arms · 72 Cases)

All metrics are auto-verified from archived JSONs via [`build_nv18_report_tables.py`](benchmark/kimi_k3_b300/build_nv18_report_tables.py) (`zkln-node-214-5-5-1`, SGLang `0.5.24`, FlashInfer `0.7.3`, PyTorch `2.14.1+cu130`, 0 failures across 72 timed cases).

| Arm | Configuration | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k` tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | Autoregressive, BF16 KV, `m=0.88`, `max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4† (11.11s / 43.49ms / 100.0%) | 1,551.4 (51.6% / 799.9) | 823.0 (41.53ms / 29.7%) | — |
| **Arm 1b `nospec_fp8` (Clean)** | **Autoregressive, FP8 KV, `m=0.90`, `max_req=90`, Clean** | 116.0 (8.21ms) | 730.0 (17.66ms) | 1,246.7 (11.07s / 40.17ms / 100.0%) | 1,572.1 (59.4% / 933.5) | 831.8 (39.19ms / 31.2%) | 719.5 (32.77ms / 45.53s) |
| **Arm 5 `dflash2`** | **DFlash2** (`block=8`, MLA `triton`), FP8 KV, FP32 SSM | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4† (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**, FP8 KV, FP32 SSM, `m360`, `0.90` | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | 1,571.3† (1.47s / 30.42ms / 96.1%) | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 6b `dspark_static_fp8` (Clean)** | **Static DSpark, Clean `c64` (no Profiler)** | — | — | **1,635.3 (1.51s / 28.29ms / 98.4%)** | — | — | — |
| **Arm 8 `dspark_compact_ctx_sps`** | **Compact + CuTeDSL KDA + Auto-SPS (`22.86ns/tok`)** | 277.5 (2.94ms) | 956.6 (11.68ms) | 1,547.7† (1.50s / 29.99ms / 95.3%) | **2,387.5 (76.6% / 1,827.9)** | **1,005.5 (16.17ms / 98.4%)** | 884.1 (**19.15ms** / 36.65s) |
| **Arm 8b `dspark_compact_ctx_sps_v3` (Clean)** | **Dispersed-Page Auto-SPS (`14.15ns/tok`) + Fixed `0002`, Clean** | 274.6 (2.95ms) | 970.0 (11.37ms) | **1,661.4 (1.72s / 27.61ms / 96.9%)** | 2,342.0 (72.7% / 1,701.6) | 996.6 (16.71ms / 98.4%) | 876.1 (19.94ms / 36.94s) |
| **Arm 9 `ep8_megamoe_compact`** | **EP8 DeepGEMM `fp8_fp4_mega_moe`** + `shared-tp=8`, `ctx=65536` | 129.8 (6.24ms) | 648.9 (17.58ms) | 970.5† (2.88s / 46.65ms / 57.0%) | 1,528.5 (43.8% / 668.7) | 915.2 (24.54ms / 82.8%) | 493.2 (34.35ms / 65.69s) |

*See [full 14-arm report](results/kimi_k3_b300_20261224_nv18/README.md) for Arms 2, 3, 4, 7 and complete request-level archives. †Historical 12-24 runs with a 10-step Profiler attached.*

### Single-Variable Long-Context Scaling (`16K / 32K / 64K`, `ctx=65536`)

| Arm | Logical KV Pool | `c32_16k1k` tok/s (TPOT / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`EP8 + DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10a `tp8_dcp1_longctx`** (`TP8 + DCP=1`, Clean) | `1.10M` tokens | 868.4 (19.31ms / 84.4%) | 464.2 (16.16ms / 35.11s / 100.0%) | 253.9 (12.82ms / 32.26s / 100.0%) |
| **Arm 10b `dcp4_longctx`** (`TP8 + DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (+1.8%)** (20.27ms / 84.4%) | **473.1 (+1.9%)** (15.59ms / 34.44s / 100.0%) | **273.7 (+7.8%)** (13.34ms / 29.93s / 100.0%) |

## Upstream SGLang Contributions

- **[sgl-project/sglang#61283](https://github.com/sgl-project/sglang/pull/61283)** — `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify`
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`

## Reproduce & Audit

Re-verify all 14 arms, run 8 adversarial 0-GPU harness/classifier tests, and inspect traces without GPUs:

```bash
git clone https://github.com/xuhuan51/kimi-k3-b300-spec-serving.git
cd kimi-k3-b300-spec-serving
python3 benchmark/kimi_k3_b300/build_nv18_report_tables.py results/kimi_k3_b300_20261224_nv18
python3 -m unittest discover -s benchmark/kimi_k3_b300 -p 'test_*.py' -v
python3 benchmark/kimi_k3_b300/analyze_trace.py --json /path/to/TP-0.trace.json.gz
```

On an 8×B300 node, run strict NVLink/ECC preflight, build reproducible patched overlays, execute clean benchmarks + isolated profiling, and verify NoSpec parity:

```bash
bash benchmark/kimi_k3_b300/preflight_nv18_health.sh
bash benchmark/kimi_k3_b300/build_overlay_from_patches.sh compact_ctx_sps
bash benchmark/kimi_k3_b300/run_nv18_stage2.sh dspark_compact_ctx_sps
python3 benchmark/kimi_k3_b300/verify_spec_parity.py --model /model --save cand.jsonl --baseline nospec.jsonl
python3 benchmark/kimi_k3_b300/verify_ragged_replayssm_parity.py --model-dir /mnt/nvme/models/moonshotai/Kimi-K3 --out-json verify_ragged_replayssm_parity.json
```

## Artifacts

| Resource | Contents |
| --- | --- |
| [Healthy NV18 14-arm report (2026-12-24 / 12-25)](results/kimi_k3_b300_20261224_nv18/README.md) | 14 arms (72 cases, 0 failures), `nospec_fp8`, `tp8_dcp1_longctx`, Clean `c64`, parity reports, gzipped request logs & TP0 trace JSON ([`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)) |
| [Degraded-NVLink profiling & Mamba unlock (2026-12-08)](results/kimi_k3_b300_20261208/README.md) | Mamba state-pool concurrency unlock (`39 → 72`), Compact+SPS optimization, sync-free `_run_ragged` ([`summary.json`](results/kimi_k3_b300_20261208/summary.json)) |
| [Baseline paired experiment (2026-11-28)](results/kimi_k3_b300_20261128/README.md) | Initial C1 / C16 / C32 results and communication preflight ([`summary.json`](results/kimi_k3_b300_20261128/summary.json)) |
| [Kernel & scheduler patches](patches) | `0002-cutedsl-ragged-kda-verify.patch`, `0003-context-aware-diverse-router-autosps.patch`, upstream PR patches, B300 SPS cost table |
| [Public reference](results/kimi_k3_b300_20261108/README.md) | SGLang reference using input + output tokens/s/GPU and simulated acceptance length 4.5 |
