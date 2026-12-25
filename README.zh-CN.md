<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Kimi-K3 在 NVIDIA B300 上的投机解码、CuTeDSL 融合核优化与高并发/长上下文架构实测</strong>
</p>

<p align="center">
  8× B300 (NV18) &nbsp;·&nbsp; Kimi-K3 MXFP4 (2.8T) &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM &nbsp;·&nbsp; CuTeDSL Ragged KDA &nbsp;·&nbsp; Auto-SPS &nbsp;·&nbsp; DCP=4
</p>

<p align="center">
  <a href="#满血-nv18-十四臂全场景实测2026-12-24--12-25">满血 NV18 实测</a> &nbsp;·&nbsp;
  <a href="#内核优化与架构定论">内核与架构发现</a> &nbsp;·&nbsp;
  <a href="#上游-sglang-贡献">上游 PR</a> &nbsp;·&nbsp;
  <a href="#实验复现">实验复现</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

---

在单机 **8× NVIDIA B300 SXM6 AC（275 GiB/卡）** 上针对 **Kimi-K3 MXFP4（2.8T 总参，69 层 KDA + 23 层 MLA）** 开展的全栈真机工程研究：覆盖 NVLink 故障定位与 NV18 复测、**14 组全控变量基准（72 个计时用例，Exact BPE，0 失败）**、Clean 与 Profiling 严格隔离、NoSpec 确定性输出对拍、**CuTeDSL Ragged KDA 融合核优化**、**分散物理页 Auto-SPS**、**DSpark vs DFlash2**、**TP8 vs EP8 MegaMoE** 与单变量 **DCP=1 vs DCP=4** 长上下文扩展。

<table>
  <tr>
    <td align="center" width="25%"><h2>1,661.4 tok/s</h2>Clean C64 8K/1K<br/><sub>较 FP8 NoSpec 纯投机 +33.3%</sub></td>
    <td align="center" width="25%"><h2>2,387.5 tok/s</h2>C128 2K/512<br/><sub>较 FP8 NoSpec 纯投机 +51.9%</sub></td>
    <td align="center" width="25%"><h2>5.21× / 4.04×</h2>KDA 单层加速<br/><sub>CuTeDSL Ragged（GPU 误差 0.00000）</sub></td>
    <td align="center" width="25%"><h2>4 PRs</h2>上游 SGLang 贡献<br/><sub>#61283 · #56290 · #56251 · #56258</sub></td>
  </tr>
</table>

> **硬件时间线与审计闭环：** 早期归档实验（[2026-11-28](results/kimi_k3_b300_20261128/README.md) 与 [2026-12-08](results/kimi_k3_b300_20261208/README.md)）采集于 **GPU 1 NVLink 失效（`inActive`，回退 PCIe/NCCL）** 的通信降级环境。节点修复为完整 **8×8 `NV18` 互联** 后，[2026-12-24 / 12-25 NV18 全集](results/kimi_k3_b300_20261224_nv18/README.md) 完成了 14 组全控变量基准（72 用例 0 失败），并补齐 `nospec_fp8` 公平基线、`tp8_dcp1_longctx` 单变量对照、无 Profiler 干扰的 Clean `c64`、NoSpec 确定性输出对拍报告、压缩请求级证据与 TP0 Trace 归因 JSON（统一汇总于 [`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)）。

## 满血 NV18 十四臂全场景实测（2026-12-24 / 12-25）

| Arm | 核心配置 | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k` tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | 自回归基线，BF16 KV，`m=0.88`，`max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4† (11.11s / 43.49ms / 100.0%) | 1,551.4 (51.6% / 799.9) | 823.0 (41.53ms / 29.7%) | — |
| **Arm 1b `nospec_fp8` (Clean)** | **自回归公平基线，FP8 KV，`m=0.90`，`max_req=90`，Clean** | 116.0 (8.21ms) | 730.0 (17.66ms) | 1,246.7 (11.07s / 40.17ms / 100.0%) | 1,572.1 (59.4% / 933.5) | 831.8 (39.19ms / 31.2%) | 719.5 (32.77ms / 45.53s) |
| **Arm 5 `dflash2`** | **DFlash2**（`block=8`, MLA `triton`），FP8 KV，FP32 SSM | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4† (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**，FP8 KV，FP32 SSM，`m360`，`0.90` | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | 1,571.3† (1.47s / 30.42ms / 96.1%) | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 6b `dspark_static_fp8` (Clean)** | **Static DSpark，无 Profiler Clean `c64`** | — | — | **1,635.3 (1.51s / 28.29ms / 98.4%)** | — | — | — |
| **Arm 8 `dspark_compact_ctx_sps`** | **Compact + CuTeDSL KDA + Auto-SPS (`22.86ns/tok`)** | 277.5 (2.94ms) | 956.6 (11.68ms) | 1,547.7† (1.50s / 29.99ms / 95.3%) | **2,387.5 (76.6% / 1,827.9)** | **1,005.5 (16.17ms / 98.4%)** | 884.1 (**19.15ms** / 36.65s) |
| **Arm 8b `dspark_compact_ctx_sps_v3` (Clean)** | **分散物理页 Auto-SPS (`14.15ns/tok`) + 修复版 `0002`，Clean** | 274.6 (2.95ms) | 970.0 (11.37ms) | **1,661.4 (1.72s / 27.61ms / 96.9%)** | 2,342.0 (72.7% / 1,701.6) | 996.6 (16.71ms / 98.4%) | 876.1 (19.94ms / 36.94s) |
| **Arm 9 `ep8_megamoe_compact`** | **EP8 DeepGEMM `fp8_fp4_mega_moe`** + `shared-tp=8`，`ctx=65536` | 129.8 (6.24ms) | 648.9 (17.58ms) | 970.5† (2.88s / 46.65ms / 57.0%) | 1,528.5 (43.8% / 668.7) | 915.2 (24.54ms / 82.8%) | 493.2 (34.35ms / 65.69s) |

*Arms 2/3/4/7 与完整原始请求归档见 [14 臂完整报告](results/kimi_k3_b300_20261224_nv18/README.md)。†为历史 12-24 含 10 步 Profiler 的 `c64` 运行；`Arm 1b/6b/8b/10a` 为 12-25 严格 Clean 运行（同容器对照实锤 Profiler 会压低吞吐 `−5.5%`、抬高 TPOT P95 `+5.42 ms`）。*

### 单变量长上下文扫频（`16K / 32K / 64K`，`ctx=65536`，100% 同配 TP8 + Static DSpark + FP8 KV）

| 方案 | 逻辑 KV 容量 | `c32_16k1k` tok/s (TPOT / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`EP8 + DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10a `tp8_dcp1_longctx`** (`TP8 + DCP=1`, Clean) | `1.10M` tokens | 868.4 (19.31ms / 84.4%) | 464.2 (16.16ms / 35.11s / 100.0%) | 253.9 (12.82ms / 32.26s / 100.0%) |
| **Arm 10b `dcp4_longctx`** (`TP8 + DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (+1.8%)** (20.27ms / 84.4%) | **473.1 (+1.9%)** (15.59ms / 34.44s / 100.0%) | **273.7 (+7.8%)** (13.34ms / 29.93s / 100.0%) |

## 内核优化与架构定论

1. **`nospec_fp8` 严格剥离纯投机解码净收益：** FP8 KV 自身仅贡献 `+1.3%`（`c128`）与 `+6.4%`（`c64`）；DSpark 纯投机解码在 `c128_2k512` 贡献 **`+51.9%`**、Clean `c64_8k1k` 贡献 **`+33.3%`**（`1,246.7 → 1,661.4 tok/s`）、`c1_8k1k` 贡献 **`2.69×`**。
2. **CuTeDSL Ragged KDA 融合核（`patches/0002-cutedsl-ragged-kda-verify.patch` / PR `#61283`）：** 消除 69 层 KDA 全量回退至 20+ 散装 Triton/元素核（慢 4.5×）。B300 SM100 真机 4/4 回归单测（含 `T == N*8` 满档变长与 `APPLY_ONORM`）全部 **bit-exact `max_out_err = 0.00000`**；NoSpec 确定性对拍一致率优于或持平官方 Static（**37.5% exact / 48.6% prefix** vs Static **25.0% / 45.0%**）。
3. **分散物理页 Auto-SPS（`patches/0003-context-aware-diverse-router-autosps.patch`）：** 消除全零 `input_ids` 路由坍缩与 Page-0 L2 缓存失真（实测标定 `kv_slope = 14.15 ns/tok`），Clean `c64_8k1k` 刷新全场纪录 **`1,661.4 tok/s`**（TPOT `27.61 ms`），反超 Clean Static FP8（`1,635.3 tok/s`）。
4. **DSpark 6–0 全面压制 DFlash2（+6.1%～+19.9%）：** DFlash2 6 层 MLA 滑窗草稿受限于 `triton` 后端（`13.2 ms/step`），DSpark Dense MQA 走 `trtllm_mha` 仅 **`0.56 ms/step`（快 23×）**。
5. **单机 8×B300 选型铁律 — TP8 全面压制 EP8 MegaMoE，长上下文必开 DCP=4：** EP8 禁用 `K3 AR Fusion` 导致 3,690 次 NCCL 通信（`144.5 ms/10step`）；而单变量对比实锤 **TP8 + DCP=4** 在 16K→64K 带来 **+1.8% 至 +7.8%** 净收益的同时免费获得 **3.0× 逻辑 KV 容量（`3.30M`）**。

## 上游 SGLang 贡献

- **[sgl-project/sglang#61283](https://github.com/sgl-project/sglang/pull/61283)** — `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify`
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`

## 实验复现

无需 GPU 即可校验全部 14 组归档数据、运行 8 项对抗与分类器单测：

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/build_nv18_report_tables.py results/kimi_k3_b300_20261224_nv18
python3 -m unittest discover -s benchmark/kimi_k3_b300 -p 'test_*.py' -v
python3 benchmark/kimi_k3_b300/analyze_trace.py /path/to/TP-0.trace.json.gz
```

## 归档产物

| 目录 / 文档 | 内容说明 |
| --- | --- |
| [满血 NV18 14 臂完整实测与审计闭环（2026-12-24 / 12-25）](results/kimi_k3_b300_20261224_nv18/README.md) | 14 臂 72 用例 0 失败、`nospec_fp8`、`tp8_dcp1_longctx`、Clean `c64`、对拍报告、压缩请求级日志与 TP0 Trace 归因 JSON（[`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)） |
| [降级链路高并发剖析与二次优化（2026-12-08）](results/kimi_k3_b300_20261208/README.md) | Mamba 状态池并发解锁（`39 → 72`）、Compact+SPS 优化、`_run_ragged` 零同步补丁 |
| [首轮配对实验（2026-11-28）](results/kimi_k3_b300_20261128/README.md) | C1 / C16 / C32 基准与通信预检 |
| [内核与调度补丁集](patches) | `0002-cutedsl-ragged-kda-verify.patch`、`0003-context-aware-diverse-router-autosps.patch`、上游 PR 补丁与 B300 SPS 代价表 |
| [公开参考基线](results/kimi_k3_b300_20261108/README.md) | SGLang 公开口径（输入+输出 token/s/GPU，模拟接受长度 4.5） |
