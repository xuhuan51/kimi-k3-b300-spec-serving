#!/usr/bin/env python3
"""Drive reproducible closed-loop or open-loop (Poisson QPS) workloads against
SGLang Kimi-K3 serving endpoints, validate strict server token accounting,
compute SLA goodput, and trigger PyTorch Profiler only after confirming a
steady-state decode plateau via Prometheus metrics."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import aiohttp


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 15.0) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="ignore")


def http_get_text(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def parse_prometheus_gauges(prom_text: str) -> dict[str, float]:
    """Extract key SGLang scheduler gauges and speculative counters from Prometheus text exposition."""
    wanted = {
        "sglang:num_running_reqs": "running",
        "sglang:num_queue_reqs": "waiting",
        "sglang:token_usage": "token_usage",
        "sglang:gen_throughput": "gen_tok_s",
        "sglang:spec_accept_length": "accept_len",
        "sglang:spec_accept_rate": "spec_acc_rate",
        "sglang:spec_num_accepted_tokens_total": "spec_accepted_total",
        "sglang:spec_num_draft_tokens_total": "spec_draft_total",
        "sglang:spec_verify_ct_total": "spec_verify_ct_total",
    }
    out: dict[str, float] = {}
    for line in prom_text.splitlines():
        if not line or line.startswith("#"):
            continue
        for metric_name, key in wanted.items():
            if key in out:
                continue
            if line.startswith(metric_name) and (
                len(line) == len(metric_name)
                or line[len(metric_name)] in ("{", " ", "\t")
            ):
                parts = line.rsplit(None, 1)
                if len(parts) == 2:
                    try:
                        out[key] = float(parts[1])
                    except ValueError:
                        pass
    return out


class TokenizerAdapter:
    """Thin wrapper over HF AutoTokenizer with optional explicit fallback."""

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        source: str,
        is_exact_bpe: bool = True,
    ):
        self._encode = encode_fn
        self._decode = decode_fn
        self.source = source
        self.is_exact_bpe = is_exact_bpe

    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def decode(self, token_ids: list[int]) -> str:
        return self._decode(token_ids)

    @classmethod
    def load(
        cls,
        tokenizer_path: str | None,
        allow_char_fallback: bool = False,
        trust_remote_code: bool = True,
    ) -> "TokenizerAdapter":
        if tokenizer_path and (Path(tokenizer_path).exists() or not allow_char_fallback):
            try:
                from transformers import AutoTokenizer

                local_only = Path(tokenizer_path).exists() or os.environ.get("HF_HUB_OFFLINE") == "1"
                tok = AutoTokenizer.from_pretrained(
                    tokenizer_path,
                    trust_remote_code=trust_remote_code,
                    local_files_only=local_only,
                )
                return cls(
                    encode_fn=lambda s: tok.encode(s, add_special_tokens=False),
                    decode_fn=lambda ids: tok.decode(ids, skip_special_tokens=False),
                    source=str(tokenizer_path),
                    is_exact_bpe=True,
                )
            except Exception as exc:
                if not allow_char_fallback:
                    raise RuntimeError(
                        f"Failed to load tokenizer from {tokenizer_path!r}: {exc}. "
                        "Pass a valid --tokenizer path or explicitly opt in to "
                        "--allow-char-fallback for approximate offline testing."
                    ) from exc
        if not allow_char_fallback:
            raise RuntimeError(
                "Exact BPE tokenization is required. Provide --tokenizer <model_or_tokenizer_dir> "
                "(or pass --allow-char-fallback explicitly for approximate mode)."
            )
        # Explicit approximate fallback (~4 chars/token) for dry-runs without HF weights.
        chunk_vocab: dict[str, int] = {}
        inv_vocab: dict[int, str] = {}

        def _approx_encode(text: str) -> list[int]:
            ids: list[int] = []
            for chunk in re.findall(r".{1,4}", text, flags=re.S):
                tid = chunk_vocab.get(chunk)
                if tid is None:
                    tid = len(chunk_vocab) + 1
                    chunk_vocab[chunk] = tid
                    inv_vocab[tid] = chunk
                ids.append(tid)
            return ids

        def _approx_decode(ids: list[int]) -> str:
            return "".join(inv_vocab.get(tid, "    ") for tid in ids)

        return cls(
            encode_fn=_approx_encode,
            decode_fn=_approx_decode,
            source="approx_4chars_fallback",
            is_exact_bpe=False,
        )


def _extract_native_conversations(dataset_path: Path) -> list[str]:
    """Load real documents/dialogues from ShareGPT JSON or custom JSONL."""
    if dataset_path.suffix == ".jsonl":
        docs: list[str] = []
        with dataset_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj.get("prompt"), str):
                    docs.append(obj["prompt"])
                elif isinstance(obj.get("text"), str):
                    docs.append(obj["text"])
                elif isinstance(obj.get("messages"), list):
                    turns = [
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in obj["messages"]
                        if m.get("content")
                    ]
                    if turns:
                        docs.append("\n".join(turns))
        return docs

    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    docs = []
    for item in data:
        convs = item.get("conversations") or []
        if not convs:
            continue
        turns = []
        for turn in convs:
            role = turn.get("from", "user")
            val = str(turn.get("value", "")).strip()
            if val:
                turns.append(f"{role}: {val}")
        if turns:
            docs.append("\n\n".join(turns))
    return docs


def build_prompts(
    dataset_path: str,
    n: int,
    input_tokens: int,
    tokenizer: TokenizerAdapter,
    seed: int = 42,
    prompt_mode: str = "exact_bpe",
    min_input_tokens: int | None = None,
    max_input_tokens: int | None = None,
    allow_prefix_sharing: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic prompts with verified BPE token counts.

    Modes:
      - exact_bpe: preserves contiguous real dialogue passages (preferring single
        native documents >= target length; only concatenating sequential native
        documents when individual conversations are shorter than input_tokens)
        and slices strictly to `input_tokens` BPE tokens.
      - native: selects real unconcatenated dialogues whose native BPE length
        falls in [min_input_tokens, max_input_tokens] (truncating only if
        exceeding max_input_tokens).
    """
    rng = random.Random(seed)
    docs = _extract_native_conversations(Path(dataset_path))
    if not docs:
        raise ValueError(f"No valid conversations/documents found in {dataset_path}")

    order = list(range(len(docs)))
    rng.shuffle(order)
    prompts: list[dict[str, Any]] = []

    if prompt_mode == "native":
        lo = min_input_tokens if min_input_tokens is not None else max(32, input_tokens // 2)
        hi = max_input_tokens if max_input_tokens is not None else input_tokens
        eligible: list[tuple[int, str, int]] = []
        for idx in order:
            text = docs[idx]
            ids = tokenizer.encode(text)
            if len(ids) < lo:
                continue
            if len(ids) > hi:
                ids = ids[:hi]
                text = tokenizer.decode(ids)
                ids = tokenizer.encode(text)
            eligible.append((idx, text, len(ids)))
            if len(eligible) >= n:
                break
        if not eligible:
            raise ValueError(
                f"No native documents matched token range [{lo}, {hi}] in {dataset_path}. "
                "Use --prompt-mode exact_bpe or widen --min-input-tokens/--max-input-tokens."
            )
        for i in range(n):
            doc_idx, text, tok_len = eligible[i % len(eligible)]
            prefix = "" if allow_prefix_sharing else f"[req={i} seed={seed}]\n"
            full_text = prefix + text
            full_ids = tokenizer.encode(full_text)
            if len(full_ids) > hi:
                full_ids = full_ids[:hi]
                full_text = tokenizer.decode(full_ids)
                full_ids = tokenizer.encode(full_text)
            prompts.append(
                {
                    "req_index": i,
                    "prompt": full_text,
                    "target_bpe_tokens": len(full_ids),
                    "source_doc_idx": doc_idx,
                    "concatenated_docs": 1,
                }
            )
        return prompts

    if prompt_mode != "exact_bpe":
        raise ValueError(f"Unsupported prompt_mode={prompt_mode!r}; expected 'exact_bpe' or 'native'")

    # Prefer single native documents long enough on their own; otherwise stitch
    # contiguous documents deterministically until reaching exact `input_tokens`.
    cursor = 0
    for i in range(n):
        header = (
            ""
            if allow_prefix_sharing
            else f"[req={i} seed={seed}] Continue analyzing the following dialogue:\n"
        )
        token_buf = list(tokenizer.encode(header))
        concat_cnt = 0
        start_doc = order[cursor % len(order)]
        while len(token_buf) < input_tokens + 16:
            doc = docs[order[cursor % len(order)]]
            cursor += 1
            concat_cnt += 1
            doc_ids = tokenizer.encode(("\n\n---\n\n" if concat_cnt > 1 else "") + doc)
            token_buf.extend(doc_ids)
        slice_end = input_tokens
        text = tokenizer.decode(token_buf[:slice_end])
        verified_ids = tokenizer.encode(text)
        # Converge decode->encode roundtrip to exact `input_tokens` BPE tokens.
        for _ in range(16):
            diff = len(verified_ids) - input_tokens
            if diff == 0:
                break
            if diff > 0:
                slice_end = max(1, slice_end - diff)
                text = tokenizer.decode(token_buf[:slice_end])
            else:
                if slice_end - diff <= len(token_buf):
                    slice_end -= diff
                    text = tokenizer.decode(token_buf[:slice_end])
                else:
                    text = text + (" ." * (-diff))
            verified_ids = tokenizer.encode(text)
        prompts.append(
            {
                "req_index": i,
                "prompt": text,
                "target_bpe_tokens": len(verified_ids),
                "source_doc_idx": start_doc,
                "concatenated_docs": concat_cnt,
            }
        )
    return prompts


async def send_one(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt_item: dict[str, Any],
    max_tokens: int,
    temperature: float,
    ignore_eos: bool,
    require_usage: bool,
    capture_output_text: bool = False,
    enforce_exact_input_len: bool = False,
    prompt_len_tolerance: int = 2,
    enforce_ignore_eos_len: bool = True,
) -> dict[str, Any]:
    req_id = prompt_item["req_index"]
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt_item["prompt"],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    chunks = 0
    non_empty_chars = 0
    output_pieces: list[str] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    spec_meta: dict[str, Any] = {}

    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                txt = await resp.text()
                return {
                    "id": req_id,
                    "ok": False,
                    "status": resp.status,
                    "err": f"http_{resp.status}: {txt[:200]}",
                }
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
                if isinstance(obj.get("meta_info"), dict):
                    for k in (
                        "spec_accept_length",
                        "spec_accept_rate",
                        "spec_num_correct_drafts",
                        "spec_num_proposed_drafts",
                        "spec_verify_ct",
                    ):
                        if k in obj["meta_info"]:
                            spec_meta[k] = obj["meta_info"][k]
                choices = obj.get("choices") or []
                if choices:
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    text_piece = choice.get("text")
                    if text_piece:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        elif last_tok_t is not None:
                            itls_ms.append((now - last_tok_t) * 1000.0)
                        last_tok_t = now
                        chunks += 1
                        non_empty_chars += len(text_piece)
                        output_pieces.append(text_piece)
    except Exception as exc:
        return {"id": req_id, "ok": False, "err": f"exception: {exc}"}

    t1 = time.perf_counter()
    e2e = t1 - t0

    # Strict validation: never accept empty outputs or silent chunk-as-token substitution.
    if first_tok_t is None or non_empty_chars == 0:
        return {
            "id": req_id,
            "ok": False,
            "status": 200,
            "err": "empty_output",
            "sse_chunks": chunks,
            "e2e_s": e2e,
            "finish_reason": finish_reason,
        }

    if usage is None or "completion_tokens" not in usage or "prompt_tokens" not in usage:
        if require_usage:
            return {
                "id": req_id,
                "ok": False,
                "status": 200,
                "err": "missing_server_usage",
                "sse_chunks": chunks,
                "e2e_s": e2e,
                "finish_reason": finish_reason,
            }
        in_toks = int(prompt_item["target_bpe_tokens"])
        out_toks = chunks
        usage_source = "sse_chunks_unsafe_fallback"
    else:
        in_toks = int(usage["prompt_tokens"])
        out_toks = int(usage["completion_tokens"])
        usage_source = "server_usage"

    if out_toks <= 0:
        return {
            "id": req_id,
            "ok": False,
            "status": 200,
            "err": "zero_completion_tokens",
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "sse_chunks": chunks,
            "e2e_s": e2e,
            "finish_reason": finish_reason,
        }

    # Strict input length validation under exact_bpe mode (allow tiny BOS/template delta <= tolerance).
    expected_in = int(prompt_item["target_bpe_tokens"])
    if (
        enforce_exact_input_len
        and usage_source == "server_usage"
        and abs(in_toks - expected_in) > prompt_len_tolerance
    ):
        return {
            "id": req_id,
            "ok": False,
            "status": 200,
            "err": f"prompt_tokens_mismatch: expected={expected_in}±{prompt_len_tolerance}, got={in_toks}",
            "target_bpe_tokens": expected_in,
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "sse_chunks": chunks,
            "e2e_s": e2e,
            "finish_reason": finish_reason,
        }

    # Strict output length validation when ignore_eos=True: early truncation must fail.
    if ignore_eos and enforce_ignore_eos_len and out_toks < max_tokens:
        return {
            "id": req_id,
            "ok": False,
            "status": 200,
            "err": f"truncated_output_under_ignore_eos: expected>={max_tokens}, got={out_toks}",
            "target_bpe_tokens": expected_in,
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "sse_chunks": chunks,
            "e2e_s": e2e,
            "finish_reason": finish_reason,
        }

    ttft = first_tok_t - t0
    decode_end_t = last_tok_t if (last_tok_t is not None and last_tok_t > first_tok_t) else t1
    tpot_s = ((decode_end_t - first_tok_t) / (out_toks - 1)) if out_toks > 1 else 0.0
    itls_sorted = sorted(itls_ms)
    full_output = "".join(output_pieces)
    output_sha256 = hashlib.sha256(full_output.encode("utf-8")).hexdigest()
    rec: dict[str, Any] = {
        "id": req_id,
        "ok": True,
        "target_bpe_tokens": prompt_item["target_bpe_tokens"],
        "concatenated_docs": prompt_item["concatenated_docs"],
        "in_tokens": in_toks,
        "out_tokens": out_toks,
        "sse_chunks": chunks,
        "usage_source": usage_source,
        "finish_reason": finish_reason,
        "output_sha256": output_sha256,
        "ttft_s": ttft,
        "tpot_ms": tpot_s * 1000.0,
        "itl_p50_ms": percentile(itls_sorted, 0.50) if itls_sorted else 0.0,
        "itl_p95_ms": percentile(itls_sorted, 0.95) if itls_sorted else 0.0,
        "e2e_s": e2e,
        "spec_meta": spec_meta or None,
    }
    if capture_output_text:
        rec["output_text"] = full_output
    return rec


def compare_outputs_against_baseline(
    ok_results: list[dict[str, Any]], baseline_path: Path
) -> dict[str, Any]:
    """Compare greedy output hashes/texts against a baseline *_outputs.jsonl file."""
    baseline: dict[int, dict[str, Any]] = {}
    with baseline_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            baseline[int(obj["id"])] = obj

    checked = 0
    exact_matches = 0
    prefix_ratios: list[float] = []
    mismatches: list[dict[str, Any]] = []
    for r in ok_results:
        rid = int(r["id"])
        ref = baseline.get(rid)
        if ref is None:
            continue
        checked += 1
        if r.get("output_sha256") == ref.get("output_sha256"):
            exact_matches += 1
            prefix_ratios.append(1.0)
            continue
        cur_txt = str(r.get("output_text", ""))
        ref_txt = str(ref.get("output_text", ""))
        common = 0
        for a, b in zip(cur_txt, ref_txt):
            if a != b:
                break
            common += 1
        denom = max(len(cur_txt), len(ref_txt), 1)
        prefix_ratios.append(common / denom)
        if len(mismatches) < 5:
            mismatches.append(
                {
                    "id": rid,
                    "common_prefix_chars": common,
                    "cur_len": len(cur_txt),
                    "ref_len": len(ref_txt),
                }
            )
    return {
        "baseline_path": str(baseline_path),
        "checked_requests": checked,
        "exact_match_requests": exact_matches,
        "exact_match_ratio": round(exact_matches / max(checked, 1), 4),
        "mean_common_prefix_ratio": round(
            sum(prefix_ratios) / max(len(prefix_ratios), 1), 4
        ),
        "mismatch_samples": mismatches,
    }


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = min(max(int(math.ceil(len(sorted_vals) * p)) - 1, 0), len(sorted_vals) - 1)
    return float(sorted_vals[idx])


def compute_sla_goodput(
    ok_results: list[dict[str, Any]],
    total_requests: int,
    wall_s: float,
    sla_ttft_s: float | None,
    sla_tpot_ms: float | None,
    sla_e2e_s: float | None,
) -> dict[str, Any] | None:
    if sla_ttft_s is None and sla_tpot_ms is None and sla_e2e_s is None:
        return None
    good = []
    for r in ok_results:
        if sla_ttft_s is not None and r["ttft_s"] > sla_ttft_s:
            continue
        if sla_tpot_ms is not None and r["tpot_ms"] > sla_tpot_ms:
            continue
        if sla_e2e_s is not None and r["e2e_s"] > sla_e2e_s:
            continue
        good.append(r)
    good_out_toks = sum(r["out_tokens"] for r in good)
    denom = max(wall_s, 1e-6)
    total_denom = max(int(total_requests), 1)
    return {
        "thresholds": {
            "ttft_s": sla_ttft_s,
            "tpot_ms": sla_tpot_ms,
            "e2e_s": sla_e2e_s,
        },
        "total_requests": int(total_requests),
        "good_requests": len(good),
        "good_ratio": round(len(good) / total_denom, 4),
        "good_ratio_of_ok": round(len(good) / max(len(ok_results), 1), 4),
        "good_req_s": round(len(good) / denom, 4),
        "good_out_tok_s": round(good_out_toks / denom, 2),
    }


async def wait_for_decode_plateau(
    base_url: str,
    min_running: int,
    max_waiting: int | None,
    consecutive_hits: int,
    min_elapsed_s: float,
    timeout_s: float,
    poll_interval_s: float = 0.5,
) -> dict[str, Any]:
    """Poll /metrics until the engine stays in steady-state decode for K samples."""
    t_start = time.perf_counter()
    hits = 0
    last_snap: dict[str, float] = {}
    while True:
        elapsed = time.perf_counter() - t_start
        try:
            text = await asyncio.to_thread(http_get_text, f"{base_url}/metrics", 3.0)
            snap = parse_prometheus_gauges(text)
            last_snap = snap
            running = snap.get("running", 0.0)
            waiting = snap.get("waiting", 0.0)
            gen_tps = snap.get("gen_tok_s", 0.0)
            waiting_ok = max_waiting is None or waiting <= max_waiting
            if elapsed >= min_elapsed_s and running >= min_running and gen_tps > 0.0 and waiting_ok:
                hits += 1
            else:
                hits = 0
            if hits >= consecutive_hits:
                return {
                    "matched": True,
                    "reason": "decode_plateau_confirmed",
                    "elapsed_s": round(elapsed, 3),
                    "snapshot": snap,
                }
        except Exception as exc:
            last_snap = {"poll_error": str(exc)}  # type: ignore[dict-item]
            hits = 0
        if elapsed >= timeout_s:
            return {
                "matched": False,
                "reason": "plateau_timeout_fallback",
                "elapsed_s": round(elapsed, 3),
                "snapshot": last_snap,
            }
        await asyncio.sleep(poll_interval_s)


def resolve_monitor_script(cli_path: str | None) -> Path | None:
    if cli_path:
        p = Path(cli_path)
        return p if p.is_file() else None
    local = Path(__file__).resolve().parent / "monitor_daemon.sh"
    return local if local.is_file() else None


async def run_load(args: argparse.Namespace) -> dict[str, Any]:
    base_url = f"http://{args.host}:{args.port}"
    if not args.no_flush_cache:
        try:
            await asyncio.to_thread(http_post_json, f"{base_url}/flush_cache", {}, 15.0)
        except Exception:
            pass

    tok_path = args.tokenizer or args.model
    tokenizer = TokenizerAdapter.load(
        tok_path,
        allow_char_fallback=args.allow_char_fallback,
        trust_remote_code=True,
    )
    prompts = build_prompts(
        dataset_path=args.dataset,
        n=args.num_requests,
        input_tokens=args.input_tokens,
        tokenizer=tokenizer,
        seed=args.seed,
        prompt_mode=args.prompt_mode,
        min_input_tokens=args.min_input_tokens,
        max_input_tokens=args.max_input_tokens,
        allow_prefix_sharing=args.allow_prefix_sharing,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(args.metrics_dir) if args.metrics_dir else (out_dir / "metrics" / args.tag)
    profile_dir = (
        Path(args.profile_output_dir) if args.profile_output_dir else (out_dir / "profiles" / args.tag)
    )

    mon_proc: subprocess.Popen[bytes] | None = None
    if not args.no_monitor:
        mon_script = resolve_monitor_script(args.monitor_script)
        if mon_script is not None:
            metrics_dir.mkdir(parents=True, exist_ok=True)
            mon_proc = subprocess.Popen(
                [
                    "bash",
                    str(mon_script),
                    args.tag,
                    str(args.port),
                    str(metrics_dir),
                    str(args.monitor_interval_s),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    async def _scrape_prom() -> dict[str, float] | None:
        try:
            text = await asyncio.to_thread(http_get_text, f"{base_url}/metrics", 3.0)
            return parse_prometheus_gauges(text)
        except Exception:
            return None

    prom_before = await _scrape_prom()
    if args.profile:
        print(
            "[WARN] --profile is enabled on this run: CUPTI trace dump adds host/GPU "
            "pauses. Treat throughput/TPOT/SLA as profile-attached, not a clean benchmark.",
            file=sys.stderr,
            flush=True,
        )

    capture_text = bool(args.save_outputs or args.compare_outputs)
    sem = asyncio.Semaphore(args.concurrency)
    prof_triggered: dict[str, Any] = {"done": False, "resp": None, "gate": None}
    stop_event = asyncio.Event()

    enforce_exact_in = bool(
        args.prompt_mode == "exact_bpe"
        and tokenizer.is_exact_bpe
        and not args.allow_prompt_len_mismatch
    )
    enforce_ignore_eos_len = not bool(args.allow_short_output)

    async def worker(session: aiohttp.ClientSession, item: dict[str, Any], delay_s: float = 0.0):
        if delay_s > 0.0:
            await asyncio.sleep(delay_s)
        async with sem:
            return await send_one(
                session=session,
                url=f"{base_url}/v1/completions",
                model=args.model,
                prompt_item=item,
                max_tokens=args.output_tokens,
                temperature=args.temperature,
                ignore_eos=args.ignore_eos,
                require_usage=not args.allow_missing_usage,
                capture_output_text=capture_text,
                enforce_exact_input_len=enforce_exact_in,
                prompt_len_tolerance=args.prompt_len_tolerance,
                enforce_ignore_eos_len=enforce_ignore_eos_len,
            )

    async def profile_trigger():
        if not args.profile:
            return
        if args.profile_trigger_mode == "delay":
            await asyncio.sleep(args.profile_delay_s)
            gate = {"matched": True, "reason": "fixed_delay", "elapsed_s": args.profile_delay_s}
        else:
            min_running = (
                args.profile_min_running
                if args.profile_min_running is not None
                else max(1, int(args.concurrency * 0.75))
            )
            gate = await wait_for_decode_plateau(
                base_url=base_url,
                min_running=min_running,
                max_waiting=args.profile_max_waiting,
                consecutive_hits=args.profile_plateau_hits,
                min_elapsed_s=args.profile_min_elapsed_s,
                timeout_s=args.profile_timeout_s,
                poll_interval_s=args.profile_poll_interval_s,
            )
        prof_triggered["gate"] = gate
        if stop_event.is_set():
            prof_triggered["resp"] = "skipped_load_finished_before_trigger"
            return
        payload = {
            "output_dir": str(profile_dir),
            "num_steps": args.profile_steps,
            "activities": ["CPU", "GPU"],
            "profile_by_stage": False,
        }
        try:
            st, body = await asyncio.to_thread(
                http_post_json, f"{base_url}/start_profile", payload, 30.0
            )
            prof_triggered["done"] = True
            prof_triggered["resp"] = f"{st}: {body[:200]}"
            print(f"[PROFILE] Triggered /start_profile ({gate['reason']}) -> {prof_triggered['resp']}", flush=True)
        except Exception as exc:
            prof_triggered["resp"] = f"ERR: {exc}"
            print(f"[PROFILE] Failed: {exc}", flush=True)

    # Pre-generate deterministic Poisson arrival offsets if open-loop QPS is enabled.
    arrival_delays = [0.0] * len(prompts)
    if args.request_rate is not None and args.request_rate > 0:
        rng_arr = random.Random(args.seed + 10007)
        t_acc = 0.0
        for idx in range(1, len(prompts)):
            t_acc += rng_arr.expovariate(args.request_rate)
            arrival_delays[idx] = t_acc

    t_start = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=args.request_timeout_s)
    connector = aiohttp.TCPConnector(limit=max(args.concurrency * 2, 64))
    try:
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            ptask = asyncio.create_task(profile_trigger())
            tasks = [
                asyncio.create_task(worker(session, item, arrival_delays[idx]))
                for idx, item in enumerate(prompts)
            ]
            results = await asyncio.gather(*tasks)
            stop_event.set()
            if not ptask.done():
                ptask.cancel()
                try:
                    await ptask
                except asyncio.CancelledError:
                    pass
    finally:
        if mon_proc is not None:
            mon_proc.terminate()
            try:
                mon_proc.wait(timeout=5)
            except Exception:
                mon_proc.kill()

    wall_s = time.perf_counter() - t_start
    prom_after = await _scrape_prom()
    ok = [r for r in results if r.get("ok")]
    failed = [r for r in results if not r.get("ok")]
    err_counts: dict[str, int] = {}
    for r in failed:
        key = str(r.get("err", "unknown")).split(":", 1)[0]
        err_counts[key] = err_counts.get(key, 0) + 1

    total_out = sum(r["out_tokens"] for r in ok)
    total_in = sum(r["in_tokens"] for r in ok)
    out_lens = [r["out_tokens"] for r in ok]
    eos_early = sum(
        1
        for r in ok
        if r.get("finish_reason") == "stop" and r["out_tokens"] < args.output_tokens
    )
    ttfts = sorted(r["ttft_s"] for r in ok)
    tpots = sorted(r["tpot_ms"] for r in ok)
    e2es = sorted(r["e2e_s"] for r in ok)

    # Pooled speculative stats: prefer per-request meta_info, then fall back to
    # Prometheus counter delta or end-of-run gauges so spec_pooled is not silently null.
    proposed = sum((r.get("spec_meta") or {}).get("spec_num_proposed_drafts", 0) for r in ok)
    accepted = sum((r.get("spec_meta") or {}).get("spec_num_correct_drafts", 0) for r in ok)
    spec_pooled: dict[str, Any] | None = None
    if proposed > 0:
        spec_pooled = {
            "source": "response_meta_info",
            "accepted_drafts": accepted,
            "proposed_drafts": proposed,
            "accept_rate": round(accepted / proposed, 4),
        }
    elif prom_before and prom_after:
        d_acc = prom_after.get("spec_accepted_total", 0.0) - prom_before.get("spec_accepted_total", 0.0)
        d_draft = prom_after.get("spec_draft_total", 0.0) - prom_before.get("spec_draft_total", 0.0)
        d_ver = prom_after.get("spec_verify_ct_total", 0.0) - prom_before.get("spec_verify_ct_total", 0.0)
        if d_draft > 0:
            spec_pooled = {
                "source": "prometheus_counter_delta",
                "accepted_drafts": int(round(d_acc)),
                "proposed_drafts": int(round(d_draft)),
                "accept_rate": round(d_acc / d_draft, 4),
                "accept_len": round((d_acc + d_ver) / d_ver, 4) if d_ver > 0 else None,
            }
        elif "accept_len" in prom_after or "spec_acc_rate" in prom_after:
            spec_pooled = {
                "source": "prometheus_end_gauge",
                "accept_len": prom_after.get("accept_len"),
                "accept_rate": prom_after.get("spec_acc_rate"),
            }

    if args.save_outputs:
        outputs_file = out_dir / f"{args.tag}_outputs.jsonl"
        with outputs_file.open("w", encoding="utf-8") as f:
            for r in ok:
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "in_tokens": r["in_tokens"],
                            "out_tokens": r["out_tokens"],
                            "finish_reason": r["finish_reason"],
                            "output_sha256": r["output_sha256"],
                            "output_text": r.get("output_text", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    correctness_check = (
        compare_outputs_against_baseline(ok, Path(args.compare_outputs))
        if args.compare_outputs
        else None
    )

    # Strip bulky output_text from *_requests.json so log files remain compact.
    results_for_log = [
        {k: v for k, v in r.items() if k != "output_text"} for r in results
    ]

    summary: dict[str, Any] = {
        "tag": args.tag,
        "benchmark_clean": not bool(args.profile),
        "ignore_eos": bool(args.ignore_eos),
        "arrival_mode": "poisson_open_loop" if (args.request_rate and args.request_rate > 0) else "closed_loop",
        "request_rate_qps": args.request_rate,
        "concurrency": args.concurrency,
        "prompt_mode": args.prompt_mode,
        "tokenizer_source": tokenizer.source,
        "exact_bpe": tokenizer.is_exact_bpe,
        "num_requests": args.num_requests,
        "ok_requests": len(ok),
        "failed_requests": len(failed),
        "error_breakdown": err_counts,
        "wall_s": round(wall_s, 3),
        "total_in_tokens": total_in,
        "total_out_tokens": total_out,
        "min_out_tokens": min(out_lens) if out_lens else 0,
        "max_out_tokens": max(out_lens) if out_lens else 0,
        "eos_early_stop_requests": eos_early,
        "req_s": round(len(ok) / max(wall_s, 1e-6), 4),
        "out_tok_s": round(total_out / max(wall_s, 1e-6), 2),
        "total_tok_s": round((total_in + total_out) / max(wall_s, 1e-6), 2),
        "ttft_p50_s": round(percentile(ttfts, 0.50), 3),
        "ttft_p90_s": round(percentile(ttfts, 0.90), 3),
        "ttft_p95_s": round(percentile(ttfts, 0.95), 3),
        "ttft_p99_s": round(percentile(ttfts, 0.99), 3),
        "tpot_p50_ms": round(percentile(tpots, 0.50), 2),
        "tpot_p90_ms": round(percentile(tpots, 0.90), 2),
        "tpot_p95_ms": round(percentile(tpots, 0.95), 2),
        "tpot_p99_ms": round(percentile(tpots, 0.99), 2),
        "e2e_p50_s": round(percentile(e2es, 0.50), 3),
        "e2e_p90_s": round(percentile(e2es, 0.90), 3),
        "e2e_p95_s": round(percentile(e2es, 0.95), 3),
        "e2e_p99_s": round(percentile(e2es, 0.99), 3),
        "sla_goodput": compute_sla_goodput(
            ok, len(results), wall_s, args.sla_ttft_s, args.sla_tpot_ms, args.sla_e2e_s
        ),
        "spec_pooled": spec_pooled,
        "correctness_check": correctness_check,
        "profile_triggered": prof_triggered,
    }
    (out_dir / f"{args.tag}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"{args.tag}_requests.json").write_text(
        json.dumps(results_for_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30087)
    ap.add_argument("--model", required=True, help="Served model name or path")
    ap.add_argument(
        "--tokenizer",
        default=None,
        help="HF tokenizer path for exact BPE length control (defaults to --model)",
    )
    ap.add_argument(
        "--allow-char-fallback",
        action="store_true",
        help="Explicitly allow approximate 4-char/token fallback when no HF tokenizer is available",
    )
    ap.add_argument("--dataset", required=True, help="ShareGPT JSON or custom JSONL dataset path")
    ap.add_argument("--prompt-mode", choices=("exact_bpe", "native"), default="exact_bpe")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument(
        "--request-rate",
        type=float,
        default=None,
        help="Optional open-loop Poisson arrival rate (requests/sec); omit for closed-loop concurrency",
    )
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--input-tokens", type=int, default=4096)
    ap.add_argument("--min-input-tokens", type=int, default=None)
    ap.add_argument("--max-input-tokens", type=int, default=None)
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument(
        "--save-outputs",
        action="store_true",
        help="Write per-request output texts and SHA-256 hashes to <tag>_outputs.jsonl for correctness gating",
    )
    ap.add_argument(
        "--compare-outputs",
        default=None,
        help="Path to a baseline *_outputs.jsonl file to verify greedy output parity",
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated runs to quantify mean/std variance (default: 1)",
    )
    ap.add_argument("--allow-prefix-sharing", action="store_true")
    ap.add_argument("--allow-missing-usage", action="store_true")
    ap.add_argument(
        "--prompt-len-tolerance",
        type=int,
        default=2,
        help="Max allowed |server_prompt_tokens - target_bpe_tokens| in exact_bpe mode (default: 2 for optional BOS)",
    )
    ap.add_argument(
        "--allow-prompt-len-mismatch",
        action="store_true",
        help="Disable strict prompt_tokens validation against target_bpe_tokens",
    )
    ap.add_argument(
        "--allow-short-output",
        action="store_true",
        help="Disable strict output_tokens == max_tokens validation when --ignore-eos is set",
    )
    ap.add_argument("--no-flush-cache", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--request-timeout-s", type=float, default=3600.0)
    # SLA goodput thresholds
    ap.add_argument("--sla-ttft-s", type=float, default=None)
    ap.add_argument("--sla-tpot-ms", type=float, default=None)
    ap.add_argument("--sla-e2e-s", type=float, default=None)
    # Profiler gating
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-trigger-mode", choices=("plateau", "delay"), default="plateau")
    ap.add_argument("--profile-delay-s", type=float, default=8.0)
    ap.add_argument("--profile-min-running", type=int, default=None)
    ap.add_argument("--profile-max-waiting", type=int, default=None)
    ap.add_argument("--profile-plateau-hits", type=int, default=3)
    ap.add_argument("--profile-poll-interval-s", type=float, default=0.5)
    ap.add_argument("--profile-min-elapsed-s", type=float, default=2.0)
    ap.add_argument("--profile-timeout-s", type=float, default=120.0)
    ap.add_argument("--profile-steps", type=int, default=12)
    ap.add_argument("--profile-output-dir", default=None)
    # Portable output & monitor paths
    ap.add_argument("--out-dir", default="./outputs/profile_runs")
    ap.add_argument("--metrics-dir", default=None)
    ap.add_argument("--monitor-script", default=None)
    ap.add_argument("--monitor-interval-s", type=float, default=1.0)
    ap.add_argument("--no-monitor", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    repeats = max(1, int(args.repeats))
    if repeats == 1:
        asyncio.run(run_load(args))
        return
    base_tag = args.tag
    summaries: list[dict[str, Any]] = []
    for rep in range(1, repeats + 1):
        args.tag = f"{base_tag}_r{rep}"
        summaries.append(asyncio.run(run_load(args)))
    out_vals = [float(s["out_tok_s"]) for s in summaries]
    tpot_vals = [float(s["tpot_p50_ms"]) for s in summaries]
    ttft_vals = [float(s["ttft_p50_s"]) for s in summaries]
    agg = {
        "tag": base_tag,
        "repeats": repeats,
        "benchmark_clean": all(bool(s.get("benchmark_clean", True)) for s in summaries),
        "out_tok_s_mean": round(statistics.mean(out_vals), 2),
        "out_tok_s_std": round(statistics.stdev(out_vals), 2) if len(out_vals) > 1 else 0.0,
        "tpot_p50_ms_mean": round(statistics.mean(tpot_vals), 2),
        "tpot_p50_ms_std": round(statistics.stdev(tpot_vals), 2) if len(tpot_vals) > 1 else 0.0,
        "ttft_p50_s_mean": round(statistics.mean(ttft_vals), 3),
        "ttft_p50_s_std": round(statistics.stdev(ttft_vals), 3) if len(ttft_vals) > 1 else 0.0,
        "runs": [s["tag"] for s in summaries],
    }
    out_dir = Path(args.out_dir)
    (out_dir / f"{base_tag}_repeats_summary.json").write_text(
        json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(agg, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
