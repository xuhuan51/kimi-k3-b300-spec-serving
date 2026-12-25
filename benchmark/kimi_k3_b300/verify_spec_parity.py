#!/usr/bin/env python3
"""Deterministic greedy parity verifier between NoSpec (baseline) and SpecDec
(DSpark Static / Compact Ragged Verify) endpoints.

Covers:
  - Mixed prompt lengths & predictability regimes (repetitive/code high-accept
    vs open-ended/technical low-accept) sent concurrently so ReplaySSM rollback
    and varying ragged verify lengths (1..8) are actively exercised in one batch.
  - Strict greedy decoding (temperature=0, ignore_eos=True) with exact token count
    validation and per-request SHA-256 + common-prefix comparison.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import aiohttp

PARITY_PROMPTS: list[dict[str, Any]] = [
    # High-predictability prompts (exercise long draft acceptance, verify_len ~ 6-8)
    {
        "id": 0,
        "regime": "high_accept_code",
        "prompt": (
            "Write a clean Python function `binary_search(nums: list[int], target: int) -> int` "
            "with type hints, docstring, edge-case handling, and 5 unit test assertions:\n```python\n"
        ),
    },
    {
        "id": 1,
        "regime": "high_accept_repeat",
        "prompt": (
            "Count strictly from 1 to 120 in comma-separated integers with no extra commentary: "
            "1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
        ),
    },
    {
        "id": 2,
        "regime": "high_accept_json",
        "prompt": (
            "Continue the following JSON array of 15 sequential GPU telemetry records "
            "(gpu_id 0..14, mem_gib 275, link NV18):\n"
            '[{"gpu_id": 0, "mem_gib": 275, "link": "NV18"}, '
            '{"gpu_id": 1, "mem_gib": 275, "link": "NV18"}, '
        ),
    },
    # Medium/low-predictability prompts (exercise frequent ReplaySSM rollbacks & ragged lengths 1..4)
    {
        "id": 3,
        "regime": "rollback_reasoning",
        "prompt": (
            "Explain step by step why a hybrid KDA linear-attention + MLA transformer experiences "
            "different HBM bandwidth vs NVLink communication bottlenecks across batch sizes 1, 16, and 64."
        ),
    },
    {
        "id": 4,
        "regime": "rollback_mixed_lang",
        "prompt": (
            "请从底层 GPU 硬件视角对比 NVIDIA B300 上 TP8 与 EP8 MegaMoE 在单机 8 卡场景下的 "
            "AllReduce/AllToAll 通信路径、L2 Cache 局部性以及小 batch 延迟地板差异："
        ),
    },
    {
        "id": 5,
        "regime": "rollback_dense_facts",
        "prompt": (
            "List twelve distinct, non-overlapping failure modes of CUDA Graph capture in LLM serving "
            "engines, naming the exact trigger and mitigation for each item."
        ),
    },
    # Longer context prompts (exercise multi-block KDA recurrence + MLA KV cache)
    {
        "id": 6,
        "regime": "long_prefix_rollback",
        "prompt": (
            "System audit transcript:\n"
            + "\n".join(
                f"[entry-{i:03d}] rank={i % 8} tier={8 * ((i % 8) + 1)} kv_pages={128 + i * 7} "
                f"accept_len={2.5 + (i % 5) * 0.4:.2f} status=ok"
                for i in range(120)
            )
            + "\nSummarize the exact min/max kv_pages, average accept_len, and anomalies above:"
        ),
    },
    {
        "id": 7,
        "regime": "short_prompt_mixed",
        "prompt": "Derive the recurrence for gated delta rule state update S_t from S_{t-1}, k_t, v_t, beta_t, and g_t:",
    },
]


async def _query_one(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    item: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": item["prompt"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": False,
    }
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"req {item['id']} HTTP {resp.status}: {body[:200]}")
        obj = await resp.json()
    choices = obj.get("choices") or []
    text = str(choices[0].get("text", "")) if choices else ""
    usage = obj.get("usage") or {}
    out_tokens = int(usage.get("completion_tokens", 0))
    in_tokens = int(usage.get("prompt_tokens", 0))
    if out_tokens < max_tokens:
        raise RuntimeError(
            f"req {item['id']} truncated under ignore_eos=True: got {out_tokens} < {max_tokens}"
        )
    return {
        "id": int(item["id"]),
        "regime": item["regime"],
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "output_text": text,
    }


async def collect_outputs(
    base_url: str,
    model: str,
    max_tokens: int,
    concurrency: int,
    prompts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    items = prompts if prompts is not None else PARITY_PROMPTS
    sem = asyncio.Semaphore(max(1, concurrency))
    timeout = aiohttp.ClientTimeout(total=600.0)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _run(it: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                return await _query_one(
                    session, f"{base_url.rstrip('/')}/v1/completions", model, it, max_tokens
                )

        rows = await asyncio.gather(*(_run(it) for it in items))
    return sorted(rows, key=lambda r: r["id"])


def compare_parity(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    min_exact_ratio: float = 0.0,
    min_prefix_ratio: float = 0.90,
) -> dict[str, Any]:
    ref_map = {int(r["id"]): r for r in baseline_rows}
    details: list[dict[str, Any]] = []
    exact = 0
    prefix_ratios: list[float] = []

    for cur in candidate_rows:
        rid = int(cur["id"])
        ref = ref_map.get(rid)
        if ref is None:
            continue
        is_exact = cur["output_sha256"] == ref["output_sha256"]
        if is_exact:
            exact += 1
            pr = 1.0
            common = len(cur["output_text"])
        else:
            a_txt, b_txt = cur["output_text"], ref["output_text"]
            common = 0
            for a, b in zip(a_txt, b_txt):
                if a != b:
                    break
                common += 1
            pr = common / max(len(a_txt), len(b_txt), 1)
        prefix_ratios.append(pr)
        details.append(
            {
                "id": rid,
                "regime": cur.get("regime"),
                "exact_match": is_exact,
                "common_prefix_chars": common,
                "prefix_ratio": round(pr, 4),
                "in_tokens_match": cur.get("in_tokens") == ref.get("in_tokens"),
                "out_tokens": cur.get("out_tokens"),
            }
        )

    checked = len(details)
    exact_ratio = round(exact / max(checked, 1), 4)
    mean_prefix = round(sum(prefix_ratios) / max(len(prefix_ratios), 1), 4)
    passed = (
        checked > 0
        and exact_ratio >= min_exact_ratio
        and mean_prefix >= min_prefix_ratio
        and all(d["in_tokens_match"] for d in details)
    )
    return {
        "passed": passed,
        "checked_requests": checked,
        "exact_match_requests": exact,
        "exact_match_ratio": exact_ratio,
        "mean_common_prefix_ratio": mean_prefix,
        "thresholds": {
            "min_exact_ratio": min_exact_ratio,
            "min_prefix_ratio": min_prefix_ratio,
        },
        "details": details,
    }


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:30087")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--save", required=True, help="Output JSONL path for captured greedy outputs")
    ap.add_argument("--baseline", default=None, help="Optional NoSpec baseline JSONL to verify against")
    ap.add_argument("--report", default=None, help="Optional parity report JSON path")
    ap.add_argument("--min-exact-ratio", type=float, default=0.50)
    ap.add_argument("--min-prefix-ratio", type=float, default=0.85)
    args = ap.parse_args()

    rows = asyncio.run(
        collect_outputs(
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
        )
    )
    _save_jsonl(Path(args.save), rows)
    print(f"[parity] Captured {len(rows)} deterministic outputs -> {args.save}")

    if args.baseline:
        base_rows = _load_jsonl(Path(args.baseline))
        rep = compare_parity(
            base_rows,
            rows,
            min_exact_ratio=args.min_exact_ratio,
            min_prefix_ratio=args.min_prefix_ratio,
        )
        if args.report:
            Path(args.report).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep["passed"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
