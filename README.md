<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Speculative decoding, CuTeDSL kernel fusion &amp; high-concurrency optimization for Kimi-K3 on NVIDIA B300</strong>
</p>

<p align="center">
  8× B300 (NV18) &nbsp;·&nbsp; Kimi-K3 MXFP4 (2.8T) &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM &nbsp;·&nbsp; CuTeDSL Ragged KDA &nbsp;·&nbsp; Auto-SPS &nbsp;·&nbsp; DCP=4
</p>

<p align="center">
  <a href="#healthy-nv18-benchmark-2026-12-24--12-25">Healthy NV18 Benchmark</a> &nbsp;·&nbsp;
  <a href="#kernel--architecture-findings">Kernel &amp; Arch Findings</a> &nbsp;·&nbsp;
  <a href="#upstream-sglang-contributions">Upstream PRs</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

A full-stack real-hardware study of **Kimi-K3 MXFP4 (2.8T, 69 KDA + 23 MLA layers)** on **8× NVIDIA B300 SXM6 AC (275 GiB/GPU)**—spanning NVLink hardware diagnostics & recovery, **14-arm controlled benchmarks (72 timed cases, Exact BPE, 0 failures)**, clean-vs-profiling isolation, deterministic greedy parity verification, **CuTeDSL Ragged KDA kernel fusion**, **Dispersed-Page Auto-SPS**, **DSpark vs DFlash2**, **TP8 vs EP8 MegaMoE**, and single-variable **DCP=1 vs DCP=4** 16K–64K scaling.

<table>
  <tr>
    <td align="center" width="25%"><h2>1,661.4 tok/s</h2>Clean C64 8K/1K<br/><sub>+33.3% pure spec vs FP8 NoSpec</sub></td>
    <td align="center" width="25%"><h2>2,387.5 tok/s</h2>C128 2K/512<br/><sub>+51.9% pure spec vs FP8 NoSpec</sub></td>
    <td align="center" width="25%"><h2>5.21× / 4.04×</h2>KDA Layer Speedup<br/><sub>CuTeDSL Ragged (0.00000 GPU err)</sub></td>
    <td align="center" width="25%"><h2>4 PRs</h2>Upstream SGLang<br/><sub>#61283 · #56290 · #56251 · #56258</sub></td>
  </tr>
</table>

> **Hardware Timeline & Audit Closure:** Earlier archived studies ([2026-11-28](results/kimi_k3_b300_20261128/README.md) and [2026-12-08](results/kimi_k3_b300_20261208/README.md)) were recorded while **GPU 1 NVLink was `inActive`** (`28.8 GB/s` P2P fallback to PCIe/NCCL). After restoring the full **8×8 `NV18` mesh** (`465–530 GB/s` P2P, `59.3 µs` 512-tok AllReduce, 0 NCCL in TP8 decode), the [2026-12-24 / 12-25 NV18 suite](results/kimi_k3_b300_20261224_nv18/README.md) established 14 controlled arms (72 timed cases, 0 failures) with strict input/output length enforcement, total-request SLA denominators, clean `c64` runs, deterministic NoSpec parity reports, compressed request-level evidence, and structured trace JSON ([`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)).

## Healthy NV18 Benchmark (2026-12-24 / 12-25)

All runs use real ShareGPT dialogues with **Exact BPE** (`decode → encode` converged), strict server `usage` and length validation, and zero request failures across all 72 timed cases (`zkln-node-214-5-5-1`, SGLang `0.5.24`, FlashInfer `0.7.3`, PyTorch `2.14.1+cu130`).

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

*See [full 14-arm report](results/kimi_k3_b300_20261224_nv18/README.md) for Arms 2, 3, 4, 7 and complete request-level archives. †Indicates historical 12-24 runs with a 10-step Profiler attached; Clean runs (`Arm 1b / 6b / 8b / 10a`) have zero Profiler overhead (`−5.5%` throughput / `+5.4ms` TPOT P95 penalty quantified on `Arm 8b`).*

### Single-Variable Long-Context Scaling (`16K / 32K / 64K`, `ctx=65536`, Identical TP8 + Static DSpark + FP8 KV)

| Arm | Logical KV Pool | `c32_16k1k` tok/s (TPOT / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`EP8 + DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10a `tp8_dcp1_longctx`** (`TP8 + DCP=1`, Clean) | `1.10M` tokens | 868.4 (19.31ms / 84.4%) | 464.2 (16.16ms / 35.11s / 100.0%) | 253.9 (12.82ms / 32.26s / 100.0%) |
| **Arm 10b `dcp4_longctx`** (`TP8 + DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (+1.8%)** (20.27ms / 84.4%) | **473.1 (+1.9%)** (15.59ms / 34.44s / 100.0%) | **273.7 (+7.8%)** (13.34ms / 29.93s / 100.0%) |

## Kernel & Architecture Findings

1. **Pure Speculative Gain Isolated via `nospec_fp8`:** Separating FP8 KV (`+1.3%` on `c128`, `+6.4%` on `c64`) proves DSpark speculative decoding delivers **+51.9% pure throughput gain** on `c128_2k512`, **+33.3% pure gain** on Clean `c64_8k1k` (`1,246.7 → 1,661.4 tok/s`), and **2.69×** on `c1_8k1k`.
2. **CuTeDSL Ragged KDA Fusion (`patches/0002-cutedsl-ragged-kda-verify.patch` / PR `#61283`):** Eliminated a **4.5×** fallback to 20+ unfused kernels across all 69 KDA layers. Hardened with full-tier `is_ragged=True` zeroing and `APPLY_ONORM` smem guard (**bit-exact `0.00000` max error** across all 4 B300 GPU regression cases). Deterministic parity against `nospec_fp8` matches or exceeds official Static DSpark (**37.5% exact / 48.6% prefix** vs Static **25.0% / 45.0%**).
3. **Dispersed-Page Auto-SPS (`patches/0003-context-aware-diverse-router-autosps.patch`):** Eliminated all-zero `input_ids` MoE routing collapse (`31.59 → 48.65 ms` at 512 tokens) and page-0 L2 aliasing (`kv_slope = 14.15 ns/tok`), pushing Clean `c64_8k1k` to **`1,661.4 tok/s`** (`27.61 ms` TPOT, overtaking Clean Static FP8).
4. **Why DSpark Sweeps DFlash2 6–0 (`+6.1%` to `+19.9%`):** DFlash2's 6-layer MLA sliding-window draft requires `triton` (`13.2 ms/step`), whereas DSpark's dense MQA runs `trtllm_mha` in **`0.56 ms/step` (23× faster)**.
5. **Single-Node 8×B300 Verdict — TP8 Beats EP8 MegaMoE (+45% to +114%) & DCP=4 Wins Free +1.8% to +7.8%:** Single-node EP8 disables `K3 AR Fusion` (3,690 NCCL calls = `144.5 ms/10step`). Use **TP8** on 1×8×B300, and enable **DCP=4** for 16K–64K long context (`3.30M` logical KV, **+7.8%** pure gain at 64K).

## Upstream SGLang Contributions

- **[sgl-project/sglang#61283](https://github.com/sgl-project/sglang/pull/61283)** — `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify`
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`

## Reproduce

Verify archived metrics, run 0-GPU adversarial harness/classifier tests, and inspect traces without GPUs:

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/build_nv18_report_tables.py results/kimi_k3_b300_20261224_nv18
python3 -m unittest discover -s benchmark/kimi_k3_b300 -p 'test_*.py' -v
python3 benchmark/kimi_k3_b300/analyze_trace.py /path/to/TP-0.trace.json.gz
```

On an 8×B300 node, run hardware preflight, reproducibly build patched overlays, execute clean benchmarks + isolated profiling, and verify NoSpec parity:

```bash
bash benchmark/kimi_k3_b300/preflight_nv18_health.sh
bash benchmark/kimi_k3_b300/build_overlay_from_patches.sh compact_ctx_sps
bash benchmark/kimi_k3_b300/run_nv18_stage2.sh dspark_compact_ctx_sps
python3 benchmark/kimi_k3_b300/verify_spec_parity.py --model /model --save cand.jsonl --baseline nospec.jsonl
```

## Artifacts

| Resource | Contents |
| --- | --- |
| [Healthy NV18 14-arm study (2026-12-24 / 12-25)](results/kimi_k3_b300_20261224_nv18/README.md) | 14 arms (72 cases, 0 failures), `nospec_fp8`, `tp8_dcp1_longctx`, Clean `c64`, parity reports, gzipped request logs & TP0 trace JSON ([`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)) |
| [High-concurrency profiling under degraded NVLink (2026-12-08)](results/kimi_k3_b300_20261208/README.md) | Mamba pool unlock (`39 → 72`), Compact+SPS optimization, sync-free `_run_ragged` ([`summary.json`](results/kimi_k3_b300_20261208/summary.json)) |
| [Baseline paired experiment (2026-11-28)](results/kimi_k3_b300_20261128/README.md) | Initial C1 / C16 / C32 results and communication preflight ([`summary.json`](results/kimi_k3_b300_20261128/summary.json)) |
| [Kernel & scheduler patches](patches) | `0002-cutedsl-ragged-kda-verify.patch`, `0003-context-aware-diverse-router-autosps.patch`, upstream PR patches, B300 SPS table |
| [Public reference](results/kimi_k3_b300_20261108/README.md) | SGLang reference using input + output tokens/s/GPU and simulated acceptance length 4.5 |
