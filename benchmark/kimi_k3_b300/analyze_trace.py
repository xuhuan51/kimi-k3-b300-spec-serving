#!/usr/bin/env python3
"""Parse SGLang PyTorch Profiler .trace.json.gz and break down GPU kernel & CPU time
into DSpark-relevant buckets:
  - NCCL / Communication
  - MoE (MXFP4 / FlashInfer / Cutlass GEMM)
  - Target Attention (TRT-LLM MLA / FlashInfer MLA)
  - KDA / Linear Attention & ReplaySSM Commit (CuTeDSL / Triton / Mamba)
  - Draft Attention & Sampling (trtllm_mha / markov / dspark)
  - Elementwise / Norm / Quant / Other GPU kernels
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

BUCKETS = [
    ("NCCL_Comm", ["nccl", "allreduce", "allgather", "reducescatter", "alltoall", "all_to_all", "p2p"]),
    ("KDA_LinearAttn_ReplaySSM", ["kda", "mamba", "ssm", "delta", "gated_delta", "replay", "conv1d", "cutedsl", "causal_conv"]),
    ("Target_MLA_Attn", ["mla", "fmha", "flash_fwd", "paged_kv", "batch_decode", "trtllm_mla", "flashinfer"]),
    ("MoE_GEMM_MXFP4", ["moe", "mxfp4", "fp4", "cutlass", "gemm", "nvjet", "cublas", "bmm", "situ", "grouped", "topk", "routing", "permute"]),
    ("DSpark_Draft_Verify_Sample", ["dspark", "draft", "verify", "accept", "markov", "sample", "argmax", "top_k", "top_p", "rejection"]),
    ("Norm_Quant_Elementwise", ["rmsnorm", "layernorm", "quant", "dequant", "silu", "gelu", "rope", "rotary", "elementwise", "copy", "cat", "slice", "scatter", "gather", "index", "memset", "memcpy"]),
]

def classify(name: str) -> str:
    low = name.lower()
    for bucket, kws in BUCKETS:
        for kw in kws:
            if kw in low:
                return bucket
    return "Other_Kernel"

def load_trace(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)

def analyze(path: Path):
    data = load_trace(path)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data

    gpu_events = []
    cpu_ops = defaultdict(lambda: [0, 0.0])  # count, dur_us
    bucket_dur = defaultdict(float)
    bucket_cnt = defaultdict(int)
    kernel_dur = defaultdict(float)
    kernel_cnt = defaultdict(int)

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
            cpu_ops[name][0] += 1
            cpu_ops[name][1] += dur

    if not gpu_events:
        print(f"[WARN] No GPU kernel events found in {path}")
        return

    gpu_events.sort(key=lambda x: x[0])
    t_min = gpu_events[0][0]
    t_max = max(e[1] for e in gpu_events)
    wall_us = max(t_max - t_min, 1.0)

    # Merge intervals to compute true GPU busy time vs idle bubble time
    merged = []
    for s, e, _, _ in gpu_events:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            if e > merged[-1][1]:
                merged[-1][1] = e
    busy_us = sum(e - s for s, e in merged)
    idle_us = max(wall_us - busy_us, 0.0)
    total_kernel_us = sum(bucket_dur.values())

    print(f"=== TRACE SUMMARY: {path.name} ===")
    print(f"Wall window: {wall_us/1000:.2f} ms | GPU busy: {busy_us/1000:.2f} ms ({100*busy_us/wall_us:.1f}%) | GPU idle bubble: {idle_us/1000:.2f} ms ({100*idle_us/wall_us:.1f}%)")
    print(f"Total kernel events: {len(gpu_events)} | Sum kernel dur: {total_kernel_us/1000:.2f} ms\n")

    print(f"{'Bucket':<28} {'Calls':>8} {'Total(ms)':>10} {'Share(%)':>9}")
    print("-" * 60)
    for b, dur in sorted(bucket_dur.items(), key=lambda x: -x[1]):
        print(f"{b:<28} {bucket_cnt[b]:>8} {dur/1000:>10.2f} {100*dur/max(total_kernel_us,1):>8.1f}%")

    print("\nTop 20 Kernels by Total Duration:")
    print(f"{'Calls':>7} {'Total(ms)':>10} {'Avg(us)':>9} {'Share(%)':>8}  Kernel")
    print("-" * 90)
    for name, dur in sorted(kernel_dur.items(), key=lambda x: -x[1])[:20]:
        cnt = kernel_cnt[name]
        short = name if len(name) <= 95 else name[:92] + "..."
        print(f"{cnt:>7} {dur/1000:>10.2f} {dur/cnt:>9.1f} {100*dur/max(total_kernel_us,1):>7.1f}%  {short}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: analyze_trace.py <trace.json.gz> [...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        analyze(Path(p))
