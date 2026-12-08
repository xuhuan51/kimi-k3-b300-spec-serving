#!/usr/bin/env python3
"""Drive steady-state concurrency against SGLang Kimi-K3 DSpark, trigger PyTorch
Profiler cleanly during the decode plateau, and record full client + server metrics."""
import argparse
import asyncio
import json
import os
import random
import subprocess
import time
from pathlib import Path
import urllib.request

import aiohttp


def http_post_json(url: str, payload: dict, timeout: float = 15.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="ignore")


def http_get_text(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def load_prompts(dataset_path: str, n: int, approx_input_tokens: int, seed: int = 42):
    rng = random.Random(seed)
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = []
    for item in data:
        for turn in item.get("conversations", []):
            txt = turn.get("value", "")
            if len(txt) > 120:
                chunks.append(txt)
        if len(chunks) >= 2000:
            break
    # Build deterministic prompts around approx_input_tokens (~4 chars/token)
    target_chars = approx_input_tokens * 4
    prompts = []
    for i in range(n):
        buf = [f"Request #{i} seed={seed}. Summarize and analyze the following text in detail:\n"]
        cur = len(buf[0])
        while cur < target_chars:
            c = rng.choice(chunks)
            buf.append(c)
            cur += len(c) + 1
        prompts.append("\n".join(buf)[:target_chars])
    return prompts


async def send_one(session: aiohttp.ClientSession, url: str, model: str, prompt: str, max_tokens: int, req_id: int):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = 0
    usage = None
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                txt = await resp.text()
                return {"id": req_id, "ok": False, "status": resp.status, "err": txt[:200]}
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices and choices[0].get("text"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
    except Exception as e:
        return {"id": req_id, "ok": False, "err": str(e)}

    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t1 - t0)
    e2e = t1 - t0
    out_toks = (usage or {}).get("completion_tokens", chunks)
    in_toks = (usage or {}).get("prompt_tokens", 0)
    tpot = ((t1 - first_tok_t) / max(out_toks - 1, 1)) if (first_tok_t and out_toks > 1) else 0.0
    return {
        "id": req_id,
        "ok": True,
        "in_tokens": in_toks,
        "out_tokens": out_toks,
        "ttft_s": ttft,
        "tpot_ms": tpot * 1000.0,
        "e2e_s": e2e,
    }


async def run_load(args):
    base_url = f"http://127.0.0.1:{args.port}"
    # Flush cache first for clean apples-to-apples load
    try:
        http_post_json(f"{base_url}/flush_cache", {})
    except Exception:
        pass

    prompts = load_prompts(args.dataset, args.num_requests, args.input_tokens, args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Start 1s hardware + Prometheus monitor daemon
    mon_proc = subprocess.Popen(
        ["bash", "/data/lgl_dspark/scripts/monitor_daemon.sh", args.tag, str(args.port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    sem = asyncio.Semaphore(args.concurrency)
    prof_triggered = {"done": False, "resp": None}

    async def worker(session, i, prompt):
        async with sem:
            return await send_one(session, f"{base_url}/v1/completions", args.model, prompt, args.output_tokens, i)

    async def profile_trigger():
        if not args.profile:
            return
        await asyncio.sleep(args.profile_delay_s)
        prof_dir = f"/work/profiles/{args.tag}"
        payload = {
            "output_dir": prof_dir,
            "num_steps": args.profile_steps,
            "activities": ["CPU", "GPU"],
            "profile_by_stage": False,
        }
        try:
            st, body = http_post_json(f"{base_url}/start_profile", payload, timeout=30.0)
            prof_triggered["done"] = True
            prof_triggered["resp"] = f"{st}: {body[:200]}"
            print(f"[PROFILE] Triggered /start_profile -> {prof_triggered['resp']}", flush=True)
        except Exception as e:
            prof_triggered["resp"] = f"ERR: {e}"
            print(f"[PROFILE] Failed: {e}", flush=True)

    t_start = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=3600)
    connector = aiohttp.TCPConnector(limit=max(args.concurrency * 2, 64))
    try:
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            tasks = [asyncio.create_task(worker(session, i, p)) for i, p in enumerate(prompts)]
            ptask = asyncio.create_task(profile_trigger())
            results = await asyncio.gather(*tasks)
            await ptask
    finally:
        mon_proc.terminate()
        try:
            mon_proc.wait(timeout=5)
        except Exception:
            mon_proc.kill()

    wall_s = time.perf_counter() - t_start
    ok = [r for r in results if r.get("ok")]
    total_out = sum(r["out_tokens"] for r in ok)
    total_in = sum(r["in_tokens"] for r in ok)
    ttfts = sorted(r["ttft_s"] for r in ok)
    tpots = sorted(r["tpot_ms"] for r in ok)
    e2es = sorted(r["e2e_s"] for r in ok)

    def pct(arr, p):
        if not arr:
            return 0.0
        idx = min(int(len(arr) * p), len(arr) - 1)
        return arr[idx]

    summary = {
        "tag": args.tag,
        "concurrency": args.concurrency,
        "num_requests": args.num_requests,
        "ok_requests": len(ok),
        "wall_s": round(wall_s, 3),
        "total_in_tokens": total_in,
        "total_out_tokens": total_out,
        "out_tok_s": round(total_out / max(wall_s, 1e-6), 2),
        "ttft_p50_s": round(pct(ttfts, 0.50), 3),
        "ttft_p95_s": round(pct(ttfts, 0.95), 3),
        "tpot_p50_ms": round(pct(tpots, 0.50), 2),
        "tpot_p95_ms": round(pct(tpots, 0.95), 2),
        "e2e_p50_s": round(pct(e2es, 0.50), 3),
        "e2e_p95_s": round(pct(e2es, 0.95), 3),
        "profile_triggered": prof_triggered,
    }
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"{args.tag}_requests.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=30087)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--dataset", default="/mnt/nvme/datasets/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--input-tokens", type=int, default=4096)
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-delay-s", type=float, default=8.0)
    ap.add_argument("--profile-steps", type=int, default=12)
    ap.add_argument("--out-dir", default="/data/lgl_dspark/logs")
    asyncio.run(run_load(ap.parse_args()))
