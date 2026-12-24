# Kimi-K3 / B300 高并发剖析与二次优化记录（2026-12-08）

> **环境与后续复测说明：** 本轮全部实验与 Trace 采集时，8×B300 节点 **GPU 1 的 18 条 NVLink 处于 `inActive` 状态**（退回 PCIe/NCCL 且关闭 Custom AllReduce），且端到端增量中大部分来自 Mamba 状态池解锁（`39 → 72`），长上下文 `8K/512 · C64` 下 E2E P95 相对无投机仍有约 +49% 倒挂。目前节点已恢复全网格 **8×8 `NV18`**，仓库内的压测脚本与 NV18 通信预检套件已完成重构，下一轮将在健康 NV18 链路上重建基线并重点攻关长上下文尾延迟与动态降级策略。

针对首轮（[2026-11-28](../kimi_k3_b300_20261128/README.md)）在 C32 观察到的排队积压、尾延迟未随 TPOT 同步下降以及高并发加速衰减问题，在同一台 8× NVIDIA B300 节点上完成 PyTorch Profiler 逐 Kernel 耗时拆解、8 卡 NCCL 微基准、KDA/Mamba 状态池并发解锁，以及 `Compact Verify + 本机 SPS 代价表 + SGLang Ragged Verify 零同步补丁` 的四臂对照验证。

## 1. 逐 Kernel 瓶颈实锤（PyTorch Profiler）

采用真实 ShareGPT 对话负载（`ShareGPT_V3_unfiltered_cleaned_split.json`, `seed=42`, `temperature=0`），在稳态窗口通过 `/start_profile` 抓取 `CPU + GPU` Trace 并按算子类别汇总：

| 场景与模式 | `NCCL_Comm` | `MoE_GEMM_MXFP4` | `Target_MLA` | `KDA + ReplaySSM` | 其他 Kernel | GPU Busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1（8K/512, 含 1 步 Prefill） | 73.5% | 19.8% | 1.5% | 0.7% | 4.5% | 75.9% |
| C16（8K/512, P+D 混杂） | 78.3% | 16.5% | 1.0% | 0.4% | 3.9% | 90.4% |
| C32（8K/512, P+D 混杂） | 77.6% | 16.8% | 1.5% | 0.5% | 3.6% | 91.7% |
| C64 纯稳态 Decode（`bs=38`, Static） | **65.4%** (`108.6 ms/步`) | **24.1%** (`39.9 ms/步`) | **5.9%** (`9.8 ms/步`) | **1.6%** (`2.7 ms/步`) | 3.0% | **99.4%** |
| 真 `bs=64` 纯 Decode（`m360`, Static, 11 步） | **67.4%** (`1,674.2 ms`) | **25.4%** (`630.2 ms`) | **2.1%** (`52.4 ms`) | **1.8%** (`45.9 ms`) | 3.3% | 90.4% |
| 真 `bs=64` 纯 Decode（`m360`, **Compact+SPS+Patch**, 11 步） | **65.2%** (**`1,281.0 ms`, −23.5%**) | **24.7%** (**`485.6 ms`, −22.9%**) | **2.7%** (`52.2 ms`) | **2.5%** (`48.8 ms`) | 4.9% | 75.2% |

**核心发现：**

1. **通信与 MoE 主导（> 91%），KDA 状态更新并非瓶颈（< 2%）：** 纯稳态 Decode 下，`ncclDevKernel_AllReduce_Sum_bf16_TREE_LL` 与 FlashInfer `MXFP4 MoE` 合计占 GPU 算子时间的 91%–93%，而 `kernel_cutlass_kda_decode_mtp_kernel` 与 `kda_replayssm_exact_fold_kernel` 合计仅占 1.6%–1.8%。
2. **固定验证窗口浪费过半通信与 MoE 算力：** 在真实 ShareGPT 文本上实测平均接受长度 `accept_len ≈ 3.5–4.0`，默认 `static` 模式每步对所有请求固定验证 8 个 token，超过一半的 `AllReduce` 字节数与 MoE GEMM 行数消耗在最终被拒绝的草稿后缀上。
3. **KDA/Mamba 状态池隐式锁死并发上限为 39：** 开启 `DSPARK + --enable-linear-replayssm-spec` 后，单请求占用 5 个 FP32 Mamba 状态槽位；默认 `max_mamba_cache_size=197`（仅 10.01 GB）将实际 `max_running_requests` 硬截断在 `197 // 5 = 39`（即便设置 `--max-running-requests 128` 且 MLA KV 池仍有大量余量），直接导致 C32/C64/C128 下持续排队。

## 2. 四臂优化对照结果

### 2.1 短上下文高并发（`2,048` 输入 / `512` 输出，128 请求）

| 配置 | 客户端并发 | 峰值 `running` | 全程输出吞吐 (`tok/s`) | 稳态峰值吞吐 (`tok/s`) | TTFT P50 (`s`) | TPOT P50 / P95 (`ms`) | E2E P95 (`s`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `nospec` 对照（`mamba=360`） | 64 | 64 | 544.01 | 837.4 | 14.06 | 90.98 / 105.66 | 63.06 |
| `nospec` 对照（`mamba=360`） | 128 | 70 | 553.58 | 857.2 | 19.93 | 92.24 / 112.81 | 116.53 |
| 原默认 DSpark（`mamba=197` 锁 39） | 64 | 39 | 584.12 | 904.8 | 22.11 | 53.14 / 80.03 | 71.12 |
| 原默认 DSpark（`mamba=197` 锁 39） | 128 | 39 | 585.44 | 908.4 | 43.05 | 52.58 / 80.02 | 108.19 |
| 优化 ①：Static DSpark + `mamba=360` | 128 | **72** | **695.96** (+18.9%) | **1,267.8** (+39.6%) | **20.91** (−51.4%) | 69.79 / 119.37 | **91.89** (−15.1%) |
| **优化 ②：Compact + B300 SPS 表 + 零同步补丁 + `mamba=360`** | 128 | **71** | **713.28** (**+21.8% vs 默认 / +28.9% vs nospec**) | **1,516.0** (**+66.9% vs 默认 / +76.9% vs nospec**) | **20.75** | **67.44 / 116.53** | **89.33** (**−23.3% vs nospec**) |

### 2.2 长上下文高并发（`8,192` 输入 / `512` 输出，128 请求，并发 64）

| 配置 | 峰值 `running` | 全程输出吞吐 (`tok/s`) | 稳态峰值吞吐 (`tok/s`) | TTFT P50 / P95 (`s`) | TPOT P50 / P95 (`ms`) | E2E P50 / P95 (`s`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `nospec` 对照（`mamba=360`） | 64 | 290.11 | 817.4 | 40.36 / 70.49 | 143.03 / 204.34 | 111.84 / 113.47 |
| 原默认 DSpark（`mamba=197` 锁 39） | 38 | 277.81 | 962.9 | 46.72 / 98.82 | 105.33 / 181.66 | 99.12 / 164.17 |
| 优化 ①：Static DSpark + `mamba=360` | 58 | 303.48 (+9.2%) | 1,312.3 | 16.83 / 64.52 | 138.68 / 276.62 | 95.70 / 164.85 |
| **优化 ②：Compact + B300 SPS 表 + 零同步补丁 + `mamba=360`** | **60** | **310.33** (**+11.7% vs 默认 / +7.0% vs nospec**) | 1,163.6 | **15.75** / 64.77 | **136.80 / 235.19** (**−15.0% vs Static**) | **94.72** / 168.99 |

在 `Compact + B300 SPS 表` 下，服务端日志确认全程保持 `cuda graph: True`，且单请求验证预算 `cap_len` 随运行负载自动从低并发的 `7.61` 动态收缩至高并发的 `2.94–4.22`。

## 3. 关联上游 SGLang PR

- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`：修复 `TargetVerifyExecutor._run_ragged` 缺失 `_needs_verify_seq_lens_cpu()` 守卫而在 device-only ragged CUDA Graph 热路径每步触发 `layout.verify_lens.cpu().tolist()` 同步的问题（当前暂关待重开）。
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`：修复 `KVCacheConfigurator._profile_available_bytes` 在 Mamba / ReplaySSM 状态池超出静态预算时漏计 `mamba_reservation_gb` 导致给出自相矛盾 `--mem-fraction-static` 建议值的问题（当前暂关待重开）。
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`（Open）：在启动捕获 28 档 ragged target-verify CUDA Graph 后自动测量并广播构造 SPS 代价表（额外耗时 ~1.2 s），零配置保留离线手工表约 99% 吞吐。
