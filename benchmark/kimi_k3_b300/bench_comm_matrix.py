#!/usr/bin/env python3
"""8-GPU B300 communication health & Kimi-K3 collective microbenchmark.

Measures:
  1. Full 8x8 GPU P2P unidirectional copy bandwidth matrix (catches any single
     degraded NVLink/PCIe link immediately).
  2. 8-GPU NCCL AllReduce latency & bus bandwidth across Kimi-K3 BF16
     hidden=7168 token counts (8..4096).
  3. 8-GPU NCCL AllGather latency & bus bandwidth matching Draft/LM-head sizes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def sync_time_ms(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def measure_p2p_matrix(world_size: int, rank: int, size_mb: int = 64) -> list[list[float]] | None:
    """Measure pairwise NCCL send/recv bandwidth across all GPU pairs."""
    numel = (size_mb * 1024 * 1024) // 2  # bf16
    buf = torch.empty(numel, dtype=torch.bfloat16, device="cuda")
    matrix = [[0.0 for _ in range(world_size)] for _ in range(world_size)]

    for src in range(world_size):
        for dst in range(world_size):
            if src == dst:
                continue
            dist.barrier()
            if rank == src:
                for _ in range(2):
                    dist.send(buf, dst=dst)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                iters = 10
                for _ in range(iters):
                    dist.send(buf, dst=dst)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / iters
                gb_s = (size_mb / 1024.0) / max(dt, 1e-9)
                t_val = torch.tensor([gb_s], device="cuda", dtype=torch.float32)
            elif rank == dst:
                for _ in range(2):
                    dist.recv(buf, src=src)
                torch.cuda.synchronize()
                for _ in range(10):
                    dist.recv(buf, src=src)
                torch.cuda.synchronize()
                t_val = torch.zeros(1, device="cuda", dtype=torch.float32)
            else:
                t_val = torch.zeros(1, device="cuda", dtype=torch.float32)
            dist.broadcast(t_val, src=src)
            matrix[src][dst] = round(float(t_val.item()), 1)
    return matrix if rank == 0 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--hidden-size", type=int, default=7168)
    ap.add_argument("--p2p-mb", type=int, default=64)
    ap.add_argument("--skip-p2p", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)

    report: dict = {
        "tag": args.tag,
        "world_size": world_size,
        "nccl_proto": os.environ.get("NCCL_PROTO", "AUTO"),
        "nccl_algo": os.environ.get("NCCL_ALGO", "AUTO"),
        "device_name": torch.cuda.get_device_name(rank),
        "allreduce": [],
        "allgather": [],
        "p2p_gb_s": None,
    }

    if not args.skip_p2p:
        p2p = measure_p2p_matrix(world_size, rank, size_mb=args.p2p_mb)
        if rank == 0:
            report["p2p_gb_s"] = p2p
            print(f"\n=== 8x8 P2P Send/Recv Bandwidth (GB/s, {args.p2p_mb} MiB) [{args.tag}] ===")
            hdr = "     " + " ".join(f"GPU{j:>4d}" for j in range(world_size))
            print(hdr)
            for i, row in enumerate(p2p):
                vals = " ".join(f"{v:7.1f}" if i != j else "      -" for j, v in enumerate(row))
                print(f"GPU{i}: {vals}")

    # Kimi-K3 AllReduce shapes: BF16 [tokens, hidden=7168]
    if rank == 0:
        print(f"\n=== {world_size}-GPU AllReduce (BF16, hidden={args.hidden_size}) [{args.tag}] ===")
    for ntok in (8, 32, 64, 128, 256, 384, 512, 1024, 4096):
        x = torch.randn((ntok, args.hidden_size), dtype=torch.bfloat16, device="cuda")
        dist.barrier()
        ms = sync_time_ms(lambda: dist.all_reduce(x), warmup=5, iters=30)
        mib = x.numel() * 2 / (1024.0 * 1024.0)
        algbw = (mib / 1024.0) / (ms / 1000.0)
        busbw = algbw * (2.0 * (world_size - 1) / world_size)
        if rank == 0:
            rec = {
                "tokens": ntok,
                "mib": round(mib, 3),
                "latency_us": round(ms * 1000.0, 2),
                "algbw_gb_s": round(algbw, 2),
                "busbw_gb_s": round(busbw, 2),
            }
            report["allreduce"].append(rec)
            print(
                f"tokens={ntok:5d} ({mib:6.2f} MiB) -> {ms*1000:8.1f} us | "
                f"algbw={algbw:6.1f} GB/s | busbw={busbw:6.1f} GB/s",
                flush=True,
            )

    # AllGather shapes: Draft / LM-head logits (total 16..160 MiB across 8 ranks)
    if rank == 0:
        print(f"\n=== {world_size}-GPU AllGather (BF16) [{args.tag}] ===")
    for total_mib in (2, 16, 64, 160):
        shard_bytes = (total_mib * 1024 * 1024) // world_size
        shard = torch.empty(shard_bytes // 2, dtype=torch.bfloat16, device="cuda")
        out = torch.empty((world_size, shard.numel()), dtype=torch.bfloat16, device="cuda")
        dist.barrier()
        ms = sync_time_ms(lambda: dist.all_gather_into_tensor(out, shard), warmup=5, iters=20)
        algbw = (total_mib / 1024.0) / (ms / 1000.0)
        busbw = algbw * ((world_size - 1) / world_size)
        if rank == 0:
            rec = {
                "total_mib": total_mib,
                "latency_us": round(ms * 1000.0, 2),
                "algbw_gb_s": round(algbw, 2),
                "busbw_gb_s": round(busbw, 2),
            }
            report["allgather"].append(rec)
            print(
                f"total={total_mib:4d} MiB -> {ms*1000:8.1f} us | "
                f"algbw={algbw:6.1f} GB/s | busbw={busbw:6.1f} GB/s",
                flush=True,
            )

    if rank == 0 and args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
