#!/usr/bin/env python3
"""Parse SGLang PyTorch Profiler .trace.json.gz and break down GPU kernel & CPU time
into DSpark-relevant buckets with collision-free precedence:
  - NCCL_Comm (NCCL collectives + FlashInfer/MNNVL/K3 AllReduce fusion)
  - KDA_LinearAttn_ReplaySSM (CuTeDSL KDA / Triton delta-rule / Mamba / conv1d / ReplaySSM)
  - MoE_GEMM_MXFP4 (FlashInfer MXFP4 / DeepGEMM MegaMoE / Cutlass / cuBLAS GEMMs)
  - Target_MLA_Attn (CuTeDSL MLA / TRT-LLM MLA / FlashInfer MLA / FMHA / Paged KV)
  - DSpark_Draft_Verify_Sample (DSpark draft/verify/sample + DFlash2 Triton draft _fwd_kernel)
  - Norm_Quant_Elementwise (RMSNorm / Quant / RoPE / Elementwise / Memcpy / Memset)
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ordered rules: more specific compound patterns MUST precede generic vendor/DSL tokens
# (e.g., cutedsl_mla -> Target_MLA_Attn, not KDA; flashinfer_mxfp4_moe -> MoE, not MLA).
BUCKET_PATTERNS: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        "NCCL_Comm",
        [
            re.compile(r"nccl", re.I),
            re.compile(r"all_?reduce", re.I),
            re.compile(r"all_?gather", re.I),
            re.compile(r"reduce_?scatter", re.I),
            re.compile(r"all_?to_?all", re.I),
            re.compile(r"twoshot|oneshot|mnnvl|cross_device|p2p|comm_fusion", re.I),
        ],
    ),
    (
        "KDA_LinearAttn_ReplaySSM",
        [
            re.compile(r"kda", re.I),
            re.compile(r"mamba|ssm|replay_?ssm|replayssm", re.I),
            re.compile(r"delta_?rule|gated_?delta", re.I),
            re.compile(r"causal_?conv|conv1d", re.I),
        ],
    ),
    (
        "Target_MLA_Attn",
        [
            re.compile(r"cutedsl.*mla|mla.*cutedsl|trtllm_?mla|flash_?mla|\bmla\b|_mla_", re.I),
            re.compile(r"fmha|trtllm_?mha|flash_?fwd|paged_?kv|batch_?decode|batch_?prefill", re.I),
            re.compile(r"flashinfer.*(mla|attn|attention|decode|prefill|mha|fmha)", re.I),
            re.compile(r"(mla|attn|attention|decode|prefill|mha|fmha).*flashinfer", re.I),
        ],
    ),
    (
        "MoE_GEMM_MXFP4",
        [
            re.compile(r"mega_?moe|mxfp4|fp8_fp4|fp4_gemm|\bmoe\b|_moe_|moe_", re.I),
            re.compile(r"deep_?gemm|cutlass.*gemm|gemm|nvjet|cublas|\bbmm\b|situ|grouped_?gemm", re.I),
            re.compile(r"topk|routing|moe_?permute|moe_?unpermute|align_block_size", re.I),
            re.compile(r"cutlass", re.I),
        ],
    ),
    (
        "DSpark_Draft_Verify_Sample",
        [
            re.compile(r"dspark|dflash|draft|verify|accept|markov|rejection", re.I),
            re.compile(r"\bsample\b|argmax|top_?k|top_?p|^_fwd_kernel$", re.I),
        ],
    ),
    (
        "Norm_Quant_Elementwise",
        [
            re.compile(r"rms_?norm|layer_?norm|attn_res|quant|dequant|silu|gelu|rope|rotary", re.I),
            re.compile(r"elementwise|vectorized_elementwise|copy|cat|slice|scatter|gather|index|searchsorted|memset|memcpy", re.I),
        ],
    ),
]


def classify(name: str) -> str:
    for bucket, patterns in BUCKET_PATTERNS:
        for pat in patterns:
            if pat.search(name):
                return bucket
    return "Other_Kernel"


def load_trace(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)


def analyze(path: Path, as_json: bool = False) -> dict[str, Any] | None:
    data = load_trace(path)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data

    gpu_events: list[tuple[float, float, float, str]] = []
    cpu_ops: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # count, dur_us
    bucket_dur: dict[str, float] = defaultdict(float)
    bucket_cnt: dict[str, int] = defaultdict(int)
    kernel_dur: dict[str, float] = defaultdict(float)
    kernel_cnt: dict[str, int] = defaultdict(int)

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        dur = float(ev.get("dur", 0.0))
        ts = float(ev.get("ts", 0.0))
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_events.append((ts, ts + dur, dur, name))
            b = classify(name)
            bucket_dur[b] += dur
            bucket_cnt[b] += 1
            kernel_dur[name] += dur
            kernel_cnt[name] += 1
        elif cat in ("cpu_op", "user_annotation"):
            cpu_ops[name][0] += 1.0
            cpu_ops[name][1] += dur

    if not gpu_events:
        print(f"[WARN] No GPU kernel events found in {path}", file=sys.stderr)
        return None

    gpu_events.sort(key=lambda x: x[0])
    t_min = gpu_events[0][0]
    t_max = max(e[1] for e in gpu_events)
    wall_us = max(t_max - t_min, 1.0)

    # Merge intervals to compute true GPU busy time vs idle bubble time
    merged: list[list[float]] = []
    for s, e, _, _ in gpu_events:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        elif e > merged[-1][1]:
            merged[-1][1] = e
    busy_us = sum(e - s for s, e in merged)
    idle_us = max(wall_us - busy_us, 0.0)
    total_kernel_us = sum(bucket_dur.values())

    report = {
        "file": path.name,
        "wall_ms": round(wall_us / 1000.0, 3),
        "gpu_busy_ms": round(busy_us / 1000.0, 3),
        "gpu_busy_pct": round(100.0 * busy_us / wall_us, 2),
        "gpu_idle_ms": round(idle_us / 1000.0, 3),
        "gpu_idle_pct": round(100.0 * idle_us / wall_us, 2),
        "total_kernel_events": len(gpu_events),
        "sum_kernel_ms": round(total_kernel_us / 1000.0, 3),
        "buckets": {
            b: {
                "calls": bucket_cnt[b],
                "total_ms": round(dur / 1000.0, 3),
                "share_pct": round(100.0 * dur / max(total_kernel_us, 1.0), 2),
            }
            for b, dur in sorted(bucket_dur.items(), key=lambda x: -x[1])
        },
        "top_kernels": [
            {
                "name": name,
                "bucket": classify(name),
                "calls": kernel_cnt[name],
                "total_ms": round(dur / 1000.0, 3),
                "avg_us": round(dur / kernel_cnt[name], 2),
                "share_pct": round(100.0 * dur / max(total_kernel_us, 1.0), 2),
            }
            for name, dur in sorted(kernel_dur.items(), key=lambda x: -x[1])[:20]
        ],
        "top_cpu_ops": [
            {
                "name": name,
                "calls": int(cnt_dur[0]),
                "total_ms": round(cnt_dur[1] / 1000.0, 3),
            }
            for name, cnt_dur in sorted(cpu_ops.items(), key=lambda x: -x[1][1])[:10]
        ],
    }

    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return report

    print(f"=== TRACE SUMMARY: {path.name} ===")
    print(
        f"Wall window: {wall_us/1000:.2f} ms | GPU busy: {busy_us/1000:.2f} ms "
        f"({100*busy_us/wall_us:.1f}%) | GPU idle bubble: {idle_us/1000:.2f} ms "
        f"({100*idle_us/wall_us:.1f}%)"
    )
    print(f"Total kernel events: {len(gpu_events)} | Sum kernel dur: {total_kernel_us/1000:.2f} ms\n")

    print(f"{'Bucket':<28} {'Calls':>8} {'Total(ms)':>10} {'Share(%)':>9}")
    print("-" * 60)
    for b, dur in sorted(bucket_dur.items(), key=lambda x: -x[1]):
        print(f"{b:<28} {bucket_cnt[b]:>8} {dur/1000:>10.2f} {100*dur/max(total_kernel_us,1):>8.1f}%")

    print("\nTop 20 Kernels by Total Duration:")
    print(f"{'Calls':>7} {'Total(ms)':>10} {'Avg(us)':>9} {'Share(%)':>8}  {'Bucket':<24}  Kernel")
    print("-" * 115)
    for name, dur in sorted(kernel_dur.items(), key=lambda x: -x[1])[:20]:
        cnt = kernel_cnt[name]
        b = classify(name)
        short = name if len(name) <= 80 else name[:77] + "..."
        print(f"{cnt:>7} {dur/1000:>10.2f} {dur/cnt:>9.1f} {100*dur/max(total_kernel_us,1):>7.1f}%  {b:<24}  {short}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", nargs="+", help="One or more .trace.json or .trace.json.gz files")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON report")
    args = ap.parse_args()
    for p in args.traces:
        analyze(Path(p), as_json=args.json)


if __name__ == "__main__":
    main()
