<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Kimi-K3 在 NVIDIA B300 上的投机解码性能实测与高并发优化</strong>
</p>

<p align="center">
  8× B300 &nbsp;·&nbsp; Kimi-K3 MXFP4 &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM &nbsp;·&nbsp; Compact Ragged Verify
</p>

<p align="center">
  <a href="#性能对照">性能对照</a> &nbsp;·&nbsp;
  <a href="#高并发剖析与二次优化">高并发优化</a> &nbsp;·&nbsp;
  <a href="#实验复现">实验复现</a> &nbsp;·&nbsp;
  <a href="results/kimi_k3_b300_20261208/README.md">优化记录</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

---

在相同模型、节点与负载下，对比原生 DSpark 与自回归解码，并通过逐 Kernel Trace 剖析解决高并发下的 Mamba 状态池并发锁死、无效草稿验证开销及 Ragged Verify 热路径同步阻塞。

<table>
  <tr>
    <td align="center" width="25%"><h2>4.16×</h2>输出吞吐<br/><sub>并发 1（−82.2% TPOT）</sub></td>
    <td align="center" width="25%"><h2>1,516 tok/s</h2>稳态解码峰值<br/><sub>并发 128（较默认 +66.9%）</sub></td>
    <td align="center" width="25%"><h2>−21.0%</h2>纯解码 GPU 耗时<br/><sub>AllReduce −23.5% · MoE −22.9%</sub></td>
    <td align="center" width="25%"><h2>2 PRs</h2>上游贡献<br/><sub>SGLang #56251 · #56258</sub></td>
  </tr>
</table>

> **硬件口径说明（重要）：** `2026-11-28` 与 `2026-12-08` 两组归档结果均采集于 **GPU 1 NVLink 失效（`inActive`，回退 PCIe/NCCL 且关闭 Custom AllReduce）** 的通信降级环境，因此 `NCCL AllReduce` 占 65%–67% 与绝对吞吐/TPOT 数值仅反映该降级链路条件。当前 8×B300 节点已修复恢复 **全网格 8×8 `NV18`**，且压测工具已升级为精确 BPE 构造、严格服务端 `usage` 校验、稳态 Decode 平台期门控 Profiler 与开放式 QPS/SLA Goodput（见 [`benchmark/kimi_k3_b300/run_profile_window.py`](benchmark/kimi_k3_b300/run_profile_window.py) 与 [`preflight_nv18_health.sh`](benchmark/kimi_k3_b300/preflight_nv18_health.sh)），下一轮将基于满血 `NV18` 重建基线并推进自动 SPS（[#56290](https://github.com/sgl-project/sglang/pull/56290)）、`DFlash2` 对照与长上下文优化。

## 性能对照

![8×B300 上三种并发的整机输出吞吐与 TPOT P50 对照](assets/dspark-serving-overview.svg)

| 客户端并发 | 整机输出 token/s（关 → 开） | 吞吐倍率 | TPOT P50 降幅 | 草稿接受率 |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 45.44 → 188.90 | **4.16×** | 82.2% | 84.70% |
| 16 | 293.46 → 423.89 | **1.44×** | 19.3% | 84.94% |
| 32 | 321.50 → 507.73 | **1.58×** | 29.2% | 84.77% |

吞吐按 8 卡整机实际输出 token 计算；TPOT 为首 token 之后每个输出 token 的平均耗时；草稿接受率按成功请求的实际接受数与提议数之和计算。

[首轮延迟及接受率数据](results/kimi_k3_b300_20261128/summary.json) · [C32 延迟分布与调度曲线](assets/kimi-k3-b300-c32.png) · [显存分配与启动日志](results/kimi_k3_b300_20261128/deployment)

## 高并发剖析与二次优化

针对首轮 C32 出现的排队积压（41/45 采样存在等待请求）与高并发加速衰减，在真实 ShareGPT 对话负载上采集 PyTorch Profiler 逐 Kernel Trace 并完成四臂对照优化：

![高并发纯解码 GPU 耗时拆解与 C128 四臂吞吐对照](assets/kimi-k3-b300-high-conc-opt.svg)

1. **逐 Kernel 瓶颈归因：** 纯稳态 Decode（`bs=64`）下，`NCCL AllReduce`（67.4%）与 `MXFP4 MoE GEMM`（25.4%）合计占 GPU 时间的 **92.8%**，而 `KDA + ReplaySSM` 状态更新仅占 **1.8%**。真实文本平均接受长度 `accept_len ≈ 3.8`，固定验证窗口（8 token）使过半通信与 MoE 计算消耗在被拒草稿上。
2. **解除 Mamba 状态池并发锁（`39 → 72`）：** `DSPARK + ReplaySSM` 下单请求占用 5 个 FP32 Mamba 状态槽位，默认 `max_mamba_cache_size=197` 将实际运行并发硬截断为 `39`。调整显存池配比（`--max-mamba-cache-size 360 --mem-fraction-static 0.88`）后，运行上限提升至 `72`，8K/512 C64 的 TTFT P50 从 `46.72 s` 降至 `16.83 s`（**−64.0%**）。
3. **Compact Ragged Verify + 本机 SPS 表 + 零同步修复：** 标定 8×B300 步耗代价表（[`sps_table_b300_k3.json`](patches/sps_table_b300_k3.json)），开启 `SGLANG_RAGGED_VERIFY_MODE=compact` 动态收缩高并发验证长度（`cap_len` 从低并发 `7.61` 自适应收缩至高并发 `2.94–4.22`，全程保持 CUDA Graph），并消除 `TargetVerifyExecutor._run_ragged` 每步误触发的 `verify_lens.cpu().tolist()` D2H 同步：

| ShareGPT 负载 / 配置 | 峰值 `running` | 整机输出 token/s | 稳态峰值 token/s | TTFT P50 (s) | TPOT P50 / P95 (ms) | E2E P95 (s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `2K/512 · C128` 关投机（`mamba=360`） | 70 | 553.58 | 857.2 | 19.93 | 92.24 / 112.81 | 116.53 |
| `2K/512 · C128` 默认 DSpark（锁 39 并发） | 39 | 585.44 | 908.4 | 43.05 | 52.58 / 80.02 | 108.19 |
| `2K/512 · C128` Static DSpark（`mamba=360`） | 72 | 695.96 | 1,267.8 | 20.91 | 69.79 / 119.37 | 91.89 |
| **`2K/512 · C128` Compact + SPS + 零同步补丁** | **71** | **713.28 (+21.8%)** | **1,516.0 (+66.9%)** | **20.75** | **67.44 / 116.53** | **89.33** |
| `8K/512 · C64` 默认 DSpark（锁 39 并发） | 38 | 277.81 | 962.9 | 46.72 | 105.33 / 181.66 | 164.17 |
| **`8K/512 · C64` Compact + SPS + 零同步补丁** | **60** | **310.33 (+11.7%)** | **1,163.6** | **15.75 (−66.3%)** | **136.80 / 235.19** | 168.99 |

**上游贡献：**
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`（为控制活跃 PR 数暂关，待后续重开推进）
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`（为控制活跃 PR 数暂关，待后续重开推进）
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`（Open，启动自动标定 28 档 Verify Graph，保留手工表 ~99% 吞吐）

[完整二次优化记录与 Trace 拆解](results/kimi_k3_b300_20261208/README.md) · [结构化汇总 JSON](results/kimi_k3_b300_20261208/summary.json) · [补丁与 B300 SPS 代价表](patches)

## 实验配置

| 项目 | 配置 |
| --- | --- |
| 硬件 | 单机 8× NVIDIA B300 SXM6 AC（275 GiB/卡，GPU 1 NVLink inactive → NCCL） |
| 模型 / 引擎 | Kimi-K3 MXFP4（2.8T 总参） · SGLang v0.5.22-cu130 |
| 并行方式 | TP8 / DCP1 · Prefill 与 Decode 共置 |
| 投机解码 | 原生 DSpark · 7 个草稿 token · 验证窗口 8 · ReplaySSM · Compact Ragged Verify + SPS 代价表 |
| 负载 | 首轮固定 8K/1K（C1/C16/C32） · 二轮真实 ShareGPT 2K/512 与 8K/512（C1–C128，贪心采样，种子 42） |

## 实验复现

无需 GPU 即可复算归档指标与生成全部分析图：

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/summarize_run.py results/kimi_k3_b300_20261128/runs
python3 assets/plot_b300_results.py
python3 assets/plot_b300_high_conc.py
```

对 SGLang 导出的 PyTorch Profiler `.trace.json.gz` 执行逐 Kernel 类别拆解：

```bash
python3 benchmark/kimi_k3_b300/analyze_trace.py /path/to/TP-0.trace.json.gz
```

真机复跑参见[部署与复测步骤](reports/kimi_k3_b300_reference.md#复测步骤)。

## 实验资料

| 资料 | 内容 |
| --- | --- |
| [高并发剖析与二次优化（2026-12-08）](results/kimi_k3_b300_20261208/README.md) | 逐 Kernel Trace 拆解、Mamba 池解锁、Compact + SPS 四臂对照与 1s 监控时间序列 |
| [首轮固定负载配对基线（2026-11-28）](results/kimi_k3_b300_20261128/README.md) | C1 / C16 / C32 完整结果、测量口径、拓扑及通信预检 |
| [补丁与标定参数](patches) | B300 实测 SPS 步耗代价表与 Ragged Verify 零同步补丁 |
| [公开参考](results/kimi_k3_b300_20261108/README.md) | SGLang 公开数据采用输入＋输出 token/s/GPU 及模拟接受长度 4.5，不能直接与实测整机输出吞吐比较 |
