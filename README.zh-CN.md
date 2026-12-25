<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Kimi-K3 在 NVIDIA B300 上的投机解码、CuTeDSL 融合核优化与高并发/长上下文架构实测</strong>
</p>

<p align="center">
  8× B300 (NV18) &nbsp;·&nbsp; Kimi-K3 MXFP4 (2.8T) &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM &nbsp;·&nbsp; CuTeDSL Ragged KDA &nbsp;·&nbsp; Auto-SPS &nbsp;·&nbsp; DCP=4
</p>

<p align="center">
  <a href="#满血-nv18-十臂全场景实测2026-12-24">满血 NV18 实测</a> &nbsp;·&nbsp;
  <a href="#内核优化与架构定论">内核与架构发现</a> &nbsp;·&nbsp;
  <a href="#上游-sglang-贡献">上游 PR</a> &nbsp;·&nbsp;
  <a href="#实验复现">实验复现</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

---

在单机 **8× NVIDIA B300 SXM6 AC（275 GiB/卡）** 上针对 **Kimi-K3 MXFP4（2.8T 总参，69 层 KDA + 23 层 MLA）** 开展的全栈真机工程研究：覆盖 NVLink 故障定位与 NV18 复测、10 组全控变量基准（Exact BPE，55 个计时用例 0 失败）、全 8-rank GPU Trace 剖析、**CuTeDSL Ragged KDA 融合核优化**、**Auto-SPS**、**DSpark vs DFlash2**、**TP8 vs EP8 MegaMoE** 与 **DCP=4 16K–64K 长上下文扩展**。

<table>
  <tr>
    <td align="center" width="25%"><h2>2,387.5 tok/s</h2>C128 2K/512 吞吐<br/><sub>Compact + CuTeDSL KDA + Ctx-SPS</sub></td>
    <td align="center" width="25%"><h2>5.21× / 4.04×</h2>KDA 单层加速<br/><sub>CuTeDSL Ragged 核（−11,690 Kernels）</sub></td>
    <td align="center" width="25%"><h2>6–0 横扫</h2>DSpark vs DFlash2<br/><sub>领先 +6.1%～+19.9%（Draft 快 23×）</sub></td>
    <td align="center" width="25%"><h2>4 PRs</h2>上游 SGLang 贡献<br/><sub>#61283 · #56290 · #56251 · #56258</sub></td>
  </tr>
</table>

> **硬件时间线与数据口径：** 早期归档实验（[2026-11-28](results/kimi_k3_b300_20261128/README.md) 与 [2026-12-08](results/kimi_k3_b300_20261208/README.md)）采集于 **GPU 1 NVLink 失效（`inActive`，P2P 降至 `28.8 GB/s` 回退 PCIe/NCCL）** 的通信降级环境。节点修复为完整 **8×8 `NV18` 互联**（P2P `465–530 GB/s`，512-tok AllReduce `59.3 µs`，TP8 Decode 0 次 NCCL）后，[2026-12-24 NV18 全集](results/kimi_k3_b300_20261224_nv18/README.md) 重建了全部 10 组 Arm 基准（所有数字由 [`build_nv18_report_tables.py`](benchmark/kimi_k3_b300/build_nv18_report_tables.py) 自动校验汇总至 [`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)）。

## 满血 NV18 十臂全场景实测（2026-12-24）

所有用例基于真实 ShareGPT 对话构造 **Exact BPE** 精确输入长度、严格校验服务端 `usage` 字段，全部 55 组计时用例 **0 失败**（`zkln-node-214-5-5-1`，SGLang `0.5.24` + FlashInfer `0.7.3` + PyTorch `2.14.1+cu130`）。

| Arm | 核心配置 | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k`† tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 `nospec`** | 自回归基线，BF16 KV，`m=0.88`，`max_req=128` | 118.4 (8.04ms) | 712.3 (18.04ms) | 1,171.4 (11.11s / 43.49ms / 100.0%) | 1,551.4 (51.6% / 799.9) | 823.0 (41.53ms / 29.7%) | — |
| **Arm 2 `dspark_static`** | Static DSpark，BF16 KV，`m360`，`max_req=72` | 304.5 (2.68ms) | 1,019.0 (10.81ms) | 1,342.3 (17.25s / 24.45ms / 81.2%) | 2,307.8 (75.0% / 1,730.8) | 989.7 (16.94ms / 98.4%) | — |
| **Arm 3 `dspark_static_bf16`** | Static DSpark，**BF16 SSM** + FP8 KV，`m640`，`max_req=128` | 276.0 (3.12ms) | 992.0 (10.65ms) | 1,466.4 (9.42s / 27.13ms / 89.1%) | **2,736.5** (100.0% / 2,736.5)* | 988.9 (16.99ms / 96.9%) | — |
| **Arm 4 `compact_old`** | Compact（Triton KDA 回退），FP8 KV，`m360`，`0.90`，`max_req=90` | 242.8 (3.61ms) | 910.4 (12.03ms) | 1,474.6 (1.46s / 31.78ms / 95.3%) | 2,185.6 (68.8% / 1,502.6) | 968.9 (19.38ms / 93.8%) | — |
| **Arm 5 `dflash2`** | **DFlash2**（`block=8`, MLA `triton`），FP8 KV，FP32 SSM | 260.5 (2.60ms) | 962.7 (11.87ms) | 1,442.4 (1.46s / 33.42ms / 92.2%) | 2,171.9 (72.7% / 1,578.0) | 974.2 (17.92ms / 96.9%) | 842.8 (22.35ms / 38.34s) |
| **Arm 6 `dspark_static_fp8`** | **Static DSpark**，FP8 KV，FP32 SSM，`m360`，`0.90`，`max_req=90` | **312.3 (2.42ms)** | **1,021.2 (10.80ms)** | **1,571.3 (1.47s / 30.42ms / 96.1%)** | 2,336.9 (73.4% / 1,716.2) | 999.3 (16.69ms / 98.4%) | **900.6 (19.25ms / 36.19s)** |
| **Arm 7 `dspark_compact_opt`** | **Compact + CuTeDSL Ragged KDA + 修复版 Auto-SPS (#56290)** | 277.6 (2.94ms) | 976.3 (11.16ms) | 1,552.5 (**1.45s / 29.71ms** / 94.5%) | 2,374.2 (75.8% / 1,799.2) | 1,001.8 (16.86ms / 98.4%) | 886.5 (21.63ms / 36.49s) |
| **Arm 8 `dspark_compact_ctx_sps`** | **Arm 7 + Diverse-Router & Context-Aware Auto-SPS** | 277.5 (2.94ms) | 956.6 (11.68ms) | 1,547.7 (1.50s / 29.99ms / 95.3%) | **2,387.5 (76.6% / 1,827.9)** | **1,005.5 (16.17ms / 98.4%)** | 884.1 (**19.15ms** / 36.65s) |
| **Arm 9 `ep8_megamoe_compact`** | **EP8 DeepGEMM `fp8_fp4_mega_moe`** + `shared-tp=8`，`ctx=65536` | 129.8 (6.24ms) | 648.9 (17.58ms) | 970.5 (2.88s / 46.65ms / 57.0%) | 1,528.5 (43.8% / 668.7) | 915.2 (24.54ms / 82.8%) | 493.2 (34.35ms / 65.69s) |
| **Arm 10 `dcp4_longctx`** | **TP8 + DCP=4（`cutedsl_mla`, `3.30M` KV）**，Static DSpark，`ctx=65536` | — | — | — | — | — | 884.4 (20.27ms / 36.58s) |

*\*Arm 3 将 `max_running_requests` 提高到 `128`（`m640`），但代价是 BF16 SSM 回退 Triton 拖慢低并发且压缩 KV 池。†12-24 归档中 `c64_8k1k` 伴随 10 步 Profiler 采集；加固后的 stage 脚本已将 Clean 基准与独立 Profiling 严格分离。*

### 长上下文扫频（`16K / 32K / 64K`，`ctx=65536`）

| 方案 | 逻辑 KV 容量 | `c32_16k1k` tok/s (TPOT / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10 `dcp4_longctx`** (`DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (20.27ms / 84.4%)** | **473.1 (15.59ms / 34.44s / 100.0%)** | **273.7 (13.34ms / 29.93s / 100.0%)** |

## 内核优化与架构定论

1. **硬件修复彻底改写瓶颈（通信占比 `67.4% → 15.9%`，TP8 0 次 NCCL）：** GPU 1 NVLink 修复后 P2P 带宽恢复 **16–18×**（`28.8 → 465–530 GB/s`），8 卡 512-tok AllReduce 提速 **8.6–11.6×**（`509.2 → 59.3 µs`），`NoSpec` `c128_2k512` 跃升 **2.80×**（`553.5 → 1,551.4 tok/s`），Decode 瓶颈回归 **MXFP4 MoE GEMM（62%–70%）** 与 **MLA Attention**。
2. **CuTeDSL Ragged KDA 融合核（`patches/0002-cutedsl-ragged-kda-verify.patch` / PR `#61283`）：** 解除 `kda_backend.py` 对 `ragged_layout` 的硬拦截及 `kda_decode_mtp.py` 的 `T % N == 0` 限制，消除 69 层 KDA 全量回退至 20+ 散装 Triton/元素核（慢 4.5×）的问题。单卡对拍 5/5 全过（**C1 5.21× / C64 4.04×**），8×B300 端到端减少 **11,690 个 Kernel**，推动 Compact 全场景提速（`c1` **+14.3%**、`c128` **+8.6%**、SLA Goodput **+19.7%**）。
3. **DSpark 6–0 全面压制 DFlash2（+6.1%～+19.9%）：** DFlash2 6 层 MLA 滑窗草稿受限于 `triton` 后端，单步 `_fwd_kernel` 耗时 `13.2 ms`；而 DSpark Dense MQA 走 `trtllm_mha` 仅 **`0.56 ms/step`（快 23×）**，且 `accept_len` 更高（`4.08` vs `3.98`）。
4. **Diverse-Router + Context-Aware Auto-SPS（`patches/0003-context-aware-diverse-router-autosps.patch`）：** 解决全零 `input_ids` 启动测速路由坍缩（512-tok 档从 `31.59 ms` 校正至 `48.57 ms`）并加入分散物理页 KV Probe 自动标定长上下文 HBM 注意力斜率，`c128_2k512` 刷新全场纪录 **`2,387.5 tok/s`**（SLA Goodput 较 Static FP8 **+6.5%**）。
5. **单机 8×B300 架构选型定论 — TP8 全面优于 EP8 MegaMoE（+45%～+114%）：** 单机上 EP8 MegaMoE 禁用 `K3 AR Fusion` 导致 10 步触发 3,690 次 NCCL ReduceScatter/AllGather（`144.5 ms`，慢 2.1×），且 `sm100_fp8_fp4_mega_moe_impl` 落后于 TP8 `flashinfer_mxfp4`。单机 8×B300 坚决选用 **TP8**，32K–64K 长上下文场景开启 **DCP=4**（`3.30M` 逻辑 KV，100% SLA）。

## 上游 SGLang 贡献

- **[sgl-project/sglang#61283](https://github.com/sgl-project/sglang/pull/61283)** — `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify`
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`

## 实验复现

无需 GPU 即可校验归档汇总表、运行压测与 Trace 分类器单测：

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/build_nv18_report_tables.py results/kimi_k3_b300_20261224_nv18
python3 -m unittest discover -s benchmark/kimi_k3_b300 -p 'test_*.py' -v
python3 benchmark/kimi_k3_b300/analyze_trace.py /path/to/TP-0.trace.json.gz
```

在 8×B300 节点上执行健康预检、可复现补丁 Overlay 构建与 Clean/Profile 分离压测：

```bash
bash benchmark/kimi_k3_b300/preflight_nv18_health.sh
bash benchmark/kimi_k3_b300/build_overlay_from_patches.sh compact_ctx_sps
bash benchmark/kimi_k3_b300/run_nv18_stage2.sh dspark_compact_ctx_sps
```

## 归档产物

| 目录 / 文档 | 内容说明 |
| --- | --- |
| [满血 NV18 十臂实测与内核优化（2026-12-24）](results/kimi_k3_b300_20261224_nv18/README.md) | 10 组 Arm 完整矩阵、CuTeDSL Ragged KDA 融合核、DSpark vs DFlash2、EP8 vs TP8、DCP=4 64K 扫频（[`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)） |
| [降级链路高并发剖析与二次优化（2026-12-08）](results/kimi_k3_b300_20261208/README.md) | Mamba 状态池并发解锁（`39 → 72`）、Compact+SPS 优化、`_run_ragged` 零同步补丁（[`summary.json`](results/kimi_k3_b300_20261208/summary.json)） |
| [首轮配对实验（2026-11-28）](results/kimi_k3_b300_20261128/README.md) | C1 / C16 / C32 基准与通信预检（[`summary.json`](results/kimi_k3_b300_20261128/summary.json)） |
| [内核与调度补丁集](patches) | `0002-cutedsl-ragged-kda-verify.patch`、`0003-context-aware-diverse-router-autosps.patch`、上游 PR 补丁与 B300 SPS 代价表 |
| [公开参考基线](results/kimi_k3_b300_20261108/README.md) | SGLang 公开口径（输入+输出 token/s/GPU，模拟接受长度 4.5） |
