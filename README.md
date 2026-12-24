<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Speculative decoding &amp; high-concurrency optimization for Kimi-K3 on NVIDIA B300</strong>
</p>

<p align="center">
  8× B300 &nbsp;·&nbsp; Kimi-K3 MXFP4 &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM &nbsp;·&nbsp; Compact Ragged Verify
</p>

<p align="center">
  <a href="#benchmark">Benchmark</a> &nbsp;·&nbsp;
  <a href="#high-concurrency-profiling--optimization">High-Concurrency Opt</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a> &nbsp;·&nbsp;
  <a href="results/kimi_k3_b300_20261208/README.md">Optimization log</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

A real-hardware evaluation and kernel-level optimization study of native DSpark speculative decoding for **Kimi-K3 MXFP4 (2.8T)** on 8× NVIDIA B300—covering C1–C128 concurrency scaling, Mamba/KDA state-pool bottleneck resolution, profiled SPS compact verification, and upstream SGLang patches.

<table>
  <tr>
    <td align="center" width="25%"><h2>4.16×</h2>Output throughput<br/><sub>Concurrency 1 (−82.2% TPOT)</sub></td>
    <td align="center" width="25%"><h2>1,516 tok/s</h2>Peak decode throughput<br/><sub>Concurrency 128 (+66.9% vs default)</sub></td>
    <td align="center" width="25%"><h2>−21.0%</h2>Pure-decode GPU time<br/><sub>AllReduce −23.5% · MoE −22.9%</sub></td>
    <td align="center" width="25%"><h2>2 PRs</h2>Upstream SGLang<br/><sub>#56251 · #56258</sub></td>
  </tr>
</table>

> **Hardware Scope Note (Important):** Both the `2026-11-28` and `2026-12-08` archived runs were captured while **GPU 1 NVLink was `inActive`** (falling back to PCIe/NCCL with Custom AllReduce disabled), so the 65%–67% NCCL share and absolute throughput/TPOT reflect that degraded interconnect. The 8×B300 node has since recovered a **full 8×8 `NV18` mesh**, and the benchmark harness has been hardened with exact BPE prompt sizing, strict server `usage` validation, Prometheus decode-plateau profiler gating, open-loop Poisson QPS/SLA goodput, and an NV18 health preflight ([`run_profile_window.py`](benchmark/kimi_k3_b300/run_profile_window.py), [`preflight_nv18_health.sh`](benchmark/kimi_k3_b300/preflight_nv18_health.sh)). The next round will re-establish healthy NV18 baselines and evaluate auto-SPS ([#56290](https://github.com/sgl-project/sglang/pull/56290)), DFlash2, and long-context scaling.

## Benchmark

![Paired output throughput and median TPOT at C1, C16 and C32 on 8 B300 GPUs](assets/dspark-serving-overview.svg)

| Client concurrency | Output tokens/s (off → DSpark) | Throughput speedup | Median TPOT reduction | Draft acceptance |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 45.44 → 188.90 | **4.16×** | 82.2% | 84.70% |
| 16 | 293.46 → 423.89 | **1.44×** | 19.3% | 84.94% |
| 32 | 321.50 → 507.73 | **1.58×** | 29.2% | 84.77% |

Throughput counts generated tokens across all eight GPUs; TPOT is time per output token after the first token. Draft acceptance is pooled across successful requests.

[Baseline latency and acceptance metrics](results/kimi_k3_b300_20261128/summary.json) · [Latency distribution and scheduler traces](assets/kimi-k3-b300-c32.png) · [Allocation and startup logs](results/kimi_k3_b300_20261128/deployment)

## High-Concurrency Profiling & Optimization

To resolve the C32 queueing pressure (waiting requests in 41/45 snapshots) and high-concurrency speedup decay, we captured steady-state PyTorch Profiler kernel traces on real ShareGPT workloads across C1–C128 and conducted a four-arm optimization study:

![High-concurrency pure-decode GPU kernel breakdown and C128 four-arm throughput](assets/kimi-k3-b300-high-conc-opt.svg)

1. **Kernel-level bottleneck attribution:** In pure steady-state `bs=64` decode, `NCCL AllReduce` (67.4%) and `MXFP4 MoE GEMM` (25.4%) account for **92.8%** of total GPU time, whereas `KDA + ReplaySSM` state updates take only **1.8%**. With an empirical ShareGPT acceptance length of `~3.8`, static full-window verification (`8` tokens) spends >50% of collective and MoE work on rejected draft tails.
2. **Unlocking the Mamba state-pool concurrency cap (`39 → 72`):** Under `DSPARK + ReplaySSM`, each request consumes 5 FP32 Mamba state slots, causing the default `max_mamba_cache_size=197` to silently clamp `max_running_requests` at `39`. Rebalancing `--max-mamba-cache-size 360 --mem-fraction-static 0.88` lifts active concurrency to `72` and cuts 8K/512 C64 median TTFT from `46.72 s` to `16.83 s` (**−64.0%**).
3. **Compact ragged verify + profiled B300 SPS table + sync-free `_run_ragged`:** Pairing `SGLANG_RAGGED_VERIFY_MODE=compact` with an on-node profiled [`sps_table_b300_k3.json`](patches/sps_table_b300_k3.json) dynamically contracts `cap_len` from `7.61` at low load to `2.94–4.22` at high concurrency (keeping CUDA graphs active) while eliminating the per-step `verify_lens.cpu().tolist()` D2H synchronization in `TargetVerifyExecutor._run_ragged`:

| ShareGPT workload / arm | Peak `running` | End-to-end tok/s | Peak decode tok/s | TTFT P50 (s) | TPOT P50 / P95 (ms) | E2E P95 (s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `2K/512 · C128` Speculation off (`mamba=360`) | 70 | 553.58 | 857.2 | 19.93 | 92.24 / 112.81 | 116.53 |
| `2K/512 · C128` Default DSpark (capped @ 39) | 39 | 585.44 | 908.4 | 43.05 | 52.58 / 80.02 | 108.19 |
| `2K/512 · C128` Static DSpark (`mamba=360`) | 72 | 695.96 | 1,267.8 | 20.91 | 69.79 / 119.37 | 91.89 |
| **`2K/512 · C128` Compact + SPS + sync-free patch** | **71** | **713.28 (+21.8%)** | **1,516.0 (+66.9%)** | **20.75** | **67.44 / 116.53** | **89.33** |
| `8K/512 · C64` Default DSpark (capped @ 39) | 38 | 277.81 | 962.9 | 46.72 | 105.33 / 181.66 | 164.17 |
| **`8K/512 · C64` Compact + SPS + sync-free patch** | **60** | **310.33 (+11.7%)** | **1,163.6** | **15.75 (−66.3%)** | **136.80 / 235.19** | 168.99 |

**Upstream SGLang Pull Requests:**
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens` (temporarily closed to cap active PRs)
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint` (temporarily closed to cap active PRs)
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs` (Open; auto-profiles 28 verify graph tiers at startup, retaining ~99% of manual SPS throughput)

[2026-12-08 optimization log](results/kimi_k3_b300_20261208/README.md) · [Structured summary JSON](results/kimi_k3_b300_20261208/summary.json) · [Patches & B300 SPS cost table](patches)

## Experimental setup

| Component | Configuration |
| --- | --- |
| Hardware | 1 node · 8× NVIDIA B300 SXM6 AC (275 GiB/GPU, GPU 1 NVLink inactive → NCCL) |
| Target / engine | Kimi-K3 MXFP4 (2.8T total) · SGLang v0.5.22-cu130 |
| Parallelism | TP8 / DCP1 · colocated prefill and decode |
| Speculation | Native DSpark · 7 proposed tokens · verify window 8 · ReplaySSM · Compact Ragged Verify + SPS table |
| Workloads | Fixed 8K/1K baseline (C1/C16/C32) · Real ShareGPT 2K/512 & 8K/512 scaling (C1–C128, greedy, seed 42) |

## Reproduce

Recompute the archived metrics and regenerate all figures without GPUs:

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/summarize_run.py results/kimi_k3_b300_20261128/runs
python3 assets/plot_b300_results.py
python3 assets/plot_b300_high_conc.py
```

Break down SGLang PyTorch Profiler `.trace.json.gz` captures by kernel category:

```bash
python3 benchmark/kimi_k3_b300/analyze_trace.py /path/to/TP-0.trace.json.gz
```

For fresh GPU runs, follow the [deployment and reproduction guide](reports/kimi_k3_b300_reference.md#复测步骤).

## Artifacts

| Resource | Contents |
| --- | --- |
| [High-concurrency optimization (2026-12-08)](results/kimi_k3_b300_20261208/README.md) | Kernel trace breakdown, Mamba pool unlock, four-arm Compact+SPS study and 1s monitor series |
| [Baseline paired experiment (2026-11-28)](results/kimi_k3_b300_20261128/README.md) | C1 / C16 / C32 results, measurement methodology and communication preflight |
| [Patches & SPS cost table](patches) | Profiled 8×B300 SPS cost table and sync-free ragged verify patch |
| [Public reference](results/kimi_k3_b300_20261108/README.md) | SGLang reference using input + output tokens/s/GPU and simulated acceptance length 4.5 |
