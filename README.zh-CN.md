<h1 align="center">8×B300 Kimi-K3 投机解码与 CuTeDSL 内核优化</h1>

<p align="center">
  <strong>Kimi-K3 (2.8T) 在 8× NVIDIA B300 上的全栈投机解码、SM100 CuTeDSL 融合核优化与架构选型实证</strong>
</p>

<p align="center">
  8× B300 (NV18) &nbsp;·&nbsp; Kimi-K3 MXFP4 (69 KDA + 23 MLA) &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; CuTeDSL Ragged KDA &nbsp;·&nbsp; Auto-SPS &nbsp;·&nbsp; DCP=4
</p>

<p align="center">
  <a href="#单机-8b300-生产部署选型指南">部署选型指南</a> &nbsp;·&nbsp;
  <a href="#四大核心工程突破">核心工程突破</a> &nbsp;·&nbsp;
  <a href="#满血-nv18-十四臂实测72-用例">14 臂全量实测</a> &nbsp;·&nbsp;
  <a href="#上游-sglang-贡献">上游 PR</a> &nbsp;·&nbsp;
  <a href="#实验复现与审计校验">复现与审计</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

---

在单机 **8× NVIDIA B300 SXM6 AC（275 GiB/卡）** 上针对 **Kimi-K3 MXFP4（2.8T 总参，69 层 KDA 线性注意力 + 23 层 MLA 混合架构）** 开展的全栈真机工程研究：覆盖 NVLink 故障排障与恢复、**14 组全控变量实验（72 个计时用例，Exact BPE，0 失败）**、Clean 与 Profiling 严格隔离、NoSpec 确定性输出对拍、**SM100 CuTeDSL Ragged KDA 融合核优化**与 **分散物理页 Auto-SPS**。

<table>
  <tr>
    <td align="center" width="25%"><h2>1,661.4 tok/s</h2>Clean C64 8K/1K<br/><sub>较 FP8 NoSpec 纯投机 +33.3%</sub></td>
    <td align="center" width="25%"><h2>2,387.5 tok/s</h2>C128 2K/512<br/><sub>较 FP8 NoSpec 纯投机 +51.9%</sub></td>
    <td align="center" width="25%"><h2>5.21× / 4.04×</h2>KDA 单层加速<br/><sub>CuTeDSL Ragged（GPU 误差 0.00000）</sub></td>
    <td align="center" width="25%"><h2>4 PRs</h2>上游 SGLang 贡献<br/><sub>#61283 · #56290 · #56251 · #56258</sub></td>
  </tr>
</table>

> **硬件时间线与审计闭环：** 早期归档实验（[2026-11-28](results/kimi_k3_b300_20261128/README.md)、[2026-12-08](results/kimi_k3_b300_20261208/README.md)）采集于 **GPU 1 NVLink 失效（`inActive`，P2P 降至 `28.8 GB/s` 回退 PCIe/NCCL）** 的通信降级环境。节点恢复完整 **8×8 `NV18` 互联**（P2P `465–530 GB/s`，512-tok AllReduce `59.3 µs`，TP8 Decode 0 次 NCCL）后，[2026-12-24 / 12-25 NV18 全集](results/kimi_k3_b300_20261224_nv18/README.md) 完成 14 组全控变量实验，补齐输入输出强校验、总请求 SLA 分母、无 Profiler Clean `c64`、确定性对拍报告、压缩请求级日志（`*_requests.json.gz`）与结构化 TP0 Trace 归因（统一汇总于 [`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)）。

## 单机 8×B300 生产部署选型指南

| 目标业务场景 | 推荐配置 | 硬件实测定论 |
| :--- | :--- | :--- |
| **低延迟交互（`C1–C16`，`8K–16K`）** | **TP8 + Static DSpark**（`FP8 KV`, `FP32 SSM`, `m360`, `mem=0.90`） | C1 达 **312.3 tok/s（`2.42 ms` TPOT）**，较 `nospec_fp8` 提速 **2.69×**，避免极小 batch 下 ragged 调度开销 |
| **中高并发吞吐（`C64–C128`，`2K–8K`）** | **TP8 + Compact Ragged DSpark + CuTeDSL KDA（`#61283`）+ 分散页 Auto-SPS（`0003`）** | Clean `c64_8k1k` 创全场纪录 **1,661.4 tok/s（`27.61 ms` TPOT）**（纯投机 **+33.3%**，反超 Clean Static `1,635.3`）；`c128_2k512` 达 **2,387.5 tok/s**（纯投机 **+51.9%**） |
| **长上下文服务（`16K–64K`，`ctx=65536`）** | **TP8 + DCP=4（`cutedsl_mla`）+ DSpark** | 逻辑 KV 池扩大 **3.0× 至 3.30M tokens** 且**零通信负税**——严格单变量对比 `TP8+DCP=1` 净增 **+1.8% → +1.9% → +7.8%**，32K/64K 100% SLA |
| **单机 8×B300 避坑项** | **EP8 DeepGEMM MegaMoE** & **DFlash2（MLA Triton 草稿）** | 单机 EP8 禁用 `K3 AR Fusion`（触发 3,690 次 NCCL，比 TP8 慢 **35%–53%**）；DFlash2 Triton 草稿耗 `13.2 ms/step`（比 DSpark `trtllm_mha` 慢 **23×**） |

## 四大核心工程突破

### 1. SM100 CuTeDSL Ragged KDA 融合核优化（[PR #61283](https://github.com/sgl-project/sglang/pull/61283) · [`0002` 补丁](patches/0002-cutedsl-ragged-kda-verify.patch)）
- **击破“通信暴涨 8.5×”假警报**：全 8-rank 逐调用拆解 Arm 4 Trace，证明 `twoshotAllreduceKernel` 的 41–122ms 尖峰仅为 Profiler 启动首步跨卡对齐（稳态仅 `24–39 µs`），果断排除通信嫌疑。
- **锁定 69 层 KDA 隐形回退（慢 4.5×）**：定位 `kda_backend.py` 硬拒 `ragged_layout` 且 `kda_decode_mtp.py` 强制 `T % N == 0`，导致 Compact 模式下 69 层 KDA 全量退化为 20+ 散装 Triton/元素核（`~126 µs/层`）。
- **CuTeDSL 内核源码改造与边界加固**：支持原生变长 `cu_seqlens`，补全 `slot < 0` 边界截断、`n_tok <= 0` 先 `cp_async_wait_group(0)` 防 PDL 死锁、Phase 1 conv 滑窗越界读修复（`T_LOOP - 1 → n_tok - 1`）、Phase 3 `APPLY_ONORM` 防未初始化共享内存读取，以及满档 `T == N*(1+num_spec)` 变长尾段清零保护。
- **实测收益**：B300 单卡回归 **4/4 bit-exact（`max_out_err = 0.00000`）**，单层加速 **5.21×（C1）/ 4.04×（C64）**；8 卡端到端砍掉 **11,690 个 Kernel**（GPU Busy `99.19%`，0 Triton 回退），Compact 全场景提速 **+5.3%～+14.3%**。

### 2. Auto-SPS 软硬协同破案：路由坍缩 + Page-0 L2 缓存失真（[PR #56290](https://github.com/sgl-project/sglang/pull/56290) · [`0003` 补丁](patches/0003-context-aware-diverse-router-autosps.patch)）
- **零配置自动标定（PR `#56290`）**：启动阶段直接复放已捕获的 28 档 ragged verify CUDA Graph，由 TP0 广播延迟给全卡构造 bit-identical SPS 代价表。
- **修复全零输入路由坍缩**：发现全零 dummy `input_ids` 将 512 token 全路由进 896 专家中的同一组 16 个专家（把 512-tok 图低估为 `31.59 ms`）；注入确定性多样化 `input_ids` 后立刻校正至真实多专家 HBM 负载 **`48.65 ms`**。
- **修复 Page-0 L2 缓存失真**：初版复写 `req_to_token=0` 测 KV 斜率全部命中 B300 大容量 L2 Cache（失真标定 `22.86 ns/tok` 导致长上下文过度裁切）；改为**跨 `[1, kv_pool_size)` 物理页分散映射**（`finally:` 严格恢复状态 + 零 D2H 同步 CPU `seq_lens_sum`）后，标定出真实 HBM **`kv_slope = 14.15 ns/tok`**，推动 Clean `c64_8k1k` 创下 **`1,661.4 tok/s`**（TPOT `27.61 ms`），首次反超 Clean Static DSpark（`1,635.3 tok/s`）。

### 3. 严格单变量对照实锤（`nospec_fp8` 与 `TP8+DCP=1 vs DCP=4`）
- **剥离纯投机解码净增益（`nospec_fp8`）**：在同等 FP8 KV + `mem=0.90` 下，FP8 KV 自身仅贡献 `+1.3%`（`c128`）与 `+6.4%`（`c64`）；DSpark 纯投机解码实打实贡献 **`+51.9%`**（`c128_2k512`: `1,572.1 → 2,387.5`）、**`+33.3%`**（Clean `c64_8k1k`: `1,246.7 → 1,661.4`，TTFT `11.07s → 1.72s`）与 **`2.69×`**（`c1_8k1k`）。
- **单变量验证 DCP=4（`tp8_dcp1_longctx` vs `dcp4_longctx`）**：保持 TP8 / Static DSpark / FP8 KV / `ctx=65536` 100% 一致，开启 `DCP=4` 在 16K/32K/64K 净增 **`+1.8% → +1.9% → +7.8%`**，同时免费获得 **3.0× 逻辑 KV 容量（`1.10M → 3.30M`）**。
- **路线横评硬核归因**：DSpark **6–0 横扫 DFlash2（+6.1%～+19.9%）**（DFlash2 Triton 草稿 `13.2 ms/step` vs DSpark `trtllm_mha` `0.56 ms/step` 快 **23×**）；TP8 胜单机 EP8 MegaMoE **+45%～+114%**（EP8 禁用 `K3 AR Fusion` 触发 3,690 次 NCCL = `144.5 ms/10step`）。

### 4. 可审计、防作弊、防污染的评测与正确性验证体系
- **量化并彻底消除 Profiler 干扰**：同一容器下对比 `dspark_compact_ctx_sps_v3` 的 Clean `c64`（`1,661.4 tok/s`, TPOT P95 `57.06 ms`）与独立 `profile_c64`（`1,570.0 tok/s`, TPOT P95 `62.48 ms`），实锤中插 10 步 Profiler 压低吞吐 **`−5.5%`**、抬高 TPOT P95 **`+5.42 ms`**（正好把延迟推过 60ms SLA 红线）。所有 stage 脚本现已严格隔离 Clean 与 Profile。
- **堵死静默失败与指标作弊口**：[`run_profile_window.py`](benchmark/kimi_k3_b300/run_profile_window.py) 强制 Exact BPE 输入长度校验（`±2`）、`ignore_eos=True` 输出长度校验及总请求 SLA 分母（全部由对抗单测锁定）。
- **NoSpec 确定性输出对拍（HTTP 文本层）**：[`verify_spec_parity.py`](benchmark/kimi_k3_b300/verify_spec_parity.py) 并发验证 8 路高接受率 + 高频 ReplaySSM 回滚负载（`temperature=0, ignore_eos=True`）：Compact Ragged v3 对 `nospec_fp8` 达成 **37.5% exact / 48.61% prefix**（≥ 官方 Static DSpark 的 **25.0% / 45.02%**，`8/8` 输入输出长度 100% 匹配）。
- **受控多步 ReplaySSM 状态回滚、Logits 与 Token ID 严格对拍（B300 SM100，2026-12-26）**：为彻底补齐“纯文本对拍无法证明状态回滚无错”的证据缺口，[`verify_ragged_replayssm_parity.py`](benchmark/kimi_k3_b300/verify_ragged_replayssm_parity.py) 加载真实 Kimi-K3 权重（Layers `0/1/2` KDA TP8 分片、`embed_tokens`、`lm_head`）并固定输入与初始 KV/SSM/Conv 状态，横向对照 **5 条生产路径**（无回滚逐 Token 自回归、原始 Triton Ragged、官方 Static Dense、优化 Ragged CuTeDSL Eager 与 CUDA Graph 复放），覆盖 `verify_len=0..8`、全拒绝回滚（`8→1`）、Stale-Ring、Padding、`NaN` 尾部、`T==N×8` 与 Radix 追踪，**6/6 正测试全过 + 3/3 注入 Bug 负对照全捕获**（对 Static Dense 与 CUDA Graph Eager 实现 SSM/Conv/KV/Logits **`0.00e+00` 比特级一致**、Token ID **100%**；对原始 Triton 与无回滚自回归 Layer-0 SSM 误差 `0.00e+00–2.23e-5`、**`0` 非平局 Token ID 错配**、哨兵/尾部/Padding 零越界；归档于 [`verify_ragged_replayssm_parity.json`](results/kimi_k3_b300_20261224_nv18/parity_and_traces/verify_ragged_replayssm_parity.json)）。

## 满血 NV18 十四臂实测（72 用例）

所有表格均由 [`build_nv18_report_tables.py`](benchmark/kimi_k3_b300/build_nv18_report_tables.py) 从原始归档 JSON 自动核验生成（`zkln-node-214-5-5-1`，SGLang `0.5.24` + FlashInfer `0.7.3` + PyTorch `2.14.1+cu130`，72 用例 0 失败）。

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

*Arms 2/3/4/7 与完整原始请求归档见 [14 臂完整报告](results/kimi_k3_b300_20261224_nv18/README.md)。†为历史 12-24 含 10 步 Profiler 的 `c64` 运行。*

### 单变量长上下文扫频（`16K / 32K / 64K`，`ctx=65536`）

| 方案 | 逻辑 KV 容量 | `c32_16k1k` tok/s (TPOT / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 9 `ep8_megamoe_compact`** (`EP8 + DCP=1`) | `1.30M` tokens | 493.2 (34.35ms / 12.5%) | 263.7 (29.89ms / 61.95s / 37.5%) | 133.1 (25.09ms / 61.54s / 50.0%) |
| **Arm 10a `tp8_dcp1_longctx`** (`TP8 + DCP=1`, Clean) | `1.10M` tokens | 868.4 (19.31ms / 84.4%) | 464.2 (16.16ms / 35.11s / 100.0%) | 253.9 (12.82ms / 32.26s / 100.0%) |
| **Arm 10b `dcp4_longctx`** (`TP8 + DCP=4`) | **`3.30M` tokens (3.0×)** | **884.4 (+1.8%)** (20.27ms / 84.4%) | **473.1 (+1.9%)** (15.59ms / 34.44s / 100.0%) | **273.7 (+7.8%)** (13.34ms / 29.93s / 100.0%) |

## 上游 SGLang 贡献

- **[sgl-project/sglang#61283](https://github.com/sgl-project/sglang/pull/61283)** — `[Perf] kda: Enable fused CuTeDSL verify kernel for compact ragged verify`
- **[sgl-project/sglang#56290](https://github.com/sgl-project/sglang/pull/56290)** — `[Feat] speculative: Auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs`
- **[sgl-project/sglang#56251](https://github.com/sgl-project/sglang/pull/56251)** — `[Perf] speculative: Avoid D2H sync in DSpark _run_ragged when backend skips CPU seq_lens`
- **[sgl-project/sglang#56258](https://github.com/sgl-project/sglang/pull/56258)** — `[Fix] mem_cache: Count Mamba state cache reservation in the KV budget hint`

## 实验复现与审计校验

无需 GPU 即可校验全部 14 组归档数据、运行 8 项对抗与分类器单测：

```bash
git clone https://github.com/xuhuan51/kimi-k3-b300-spec-serving.git
cd kimi-k3-b300-spec-serving
python3 benchmark/kimi_k3_b300/build_nv18_report_tables.py results/kimi_k3_b300_20261224_nv18
python3 -m unittest discover -s benchmark/kimi_k3_b300 -p 'test_*.py' -v
python3 benchmark/kimi_k3_b300/analyze_trace.py --json /path/to/TP-0.trace.json.gz
```

在 8×B300 节点上执行健康强预检、可复现补丁构建、Clean/Profile 分离压测与确定性对拍：

```bash
bash benchmark/kimi_k3_b300/preflight_nv18_health.sh
bash benchmark/kimi_k3_b300/build_overlay_from_patches.sh compact_ctx_sps
bash benchmark/kimi_k3_b300/run_nv18_stage2.sh dspark_compact_ctx_sps
python3 benchmark/kimi_k3_b300/verify_spec_parity.py --model /model --save cand.jsonl --baseline nospec.jsonl
python3 benchmark/kimi_k3_b300/verify_ragged_replayssm_parity.py --model-dir /mnt/nvme/models/moonshotai/Kimi-K3 --out-json verify_ragged_replayssm_parity.json
```

## 归档产物

| 目录 / 文档 | 内容说明 |
| --- | --- |
| [满血 NV18 14 臂完整报告（2026-12-24 / 12-25）](results/kimi_k3_b300_20261224_nv18/README.md) | 14 臂 72 用例 0 失败、`nospec_fp8`、`tp8_dcp1_longctx`、Clean `c64`、对拍报告、压缩请求级日志与 TP0 Trace 归因 JSON（[`summary.json`](results/kimi_k3_b300_20261224_nv18/summary.json)） |
| [降级链路高并发剖析与 Mamba 解锁（2026-12-08）](results/kimi_k3_b300_20261208/README.md) | Mamba 状态池并发解锁（`39 → 72`）、Compact+SPS 优化、`_run_ragged` 零同步补丁 |
| [首轮配对实验（2026-11-28）](results/kimi_k3_b300_20261128/README.md) | C1 / C16 / C32 基准与通信预检 |
| [内核与调度补丁集](patches) | `0002-cutedsl-ragged-kda-verify.patch`、`0003-context-aware-diverse-router-autosps.patch`、上游 PR 补丁与 B300 SPS 代价表 |
| [公开参考基线](results/kimi_k3_b300_20261108/README.md) | SGLang 公开口径（输入+输出 token/s/GPU，模拟接受长度 4.5） |
