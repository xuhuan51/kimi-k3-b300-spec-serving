#!/usr/bin/env python3
"""Offline 0-GPU unit tests for run_profile_window.py (P0-2 hardening)."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_trace as at  # noqa: E402
import build_nv18_report_tables as brt  # noqa: E402
import run_profile_window as rpw  # noqa: E402
import verify_spec_parity as vsp  # noqa: E402


class MockWordTokenizer(rpw.TokenizerAdapter):
    """Deterministic whitespace BPE-like tokenizer for 0-GPU tests."""

    def __init__(self):
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}
        super().__init__(
            encode_fn=self._enc,
            decode_fn=self._dec,
            source="mock_exact_bpe",
            is_exact_bpe=True,
        )

    def _enc(self, text: str) -> list[int]:
        ids = []
        for tok in text.split():
            if tok not in self._vocab:
                idx = len(self._vocab) + 1
                self._vocab[tok] = idx
                self._inv[idx] = tok
            ids.append(self._vocab[tok])
        return ids

    def _dec(self, ids: list[int]) -> str:
        return " ".join(self._inv[i] for i in ids)


class TestRunProfileWindow(unittest.TestCase):
    def test_exact_bpe_and_native_prompt_modes(self):
        tok = MockWordTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "sharegpt.json"
            sample = [
                {
                    "conversations": [
                        {"from": "human", "value": " ".join(f"w{i}" for i in range(60))},
                        {"from": "gpt", "value": " ".join(f"a{i}" for i in range(60))},
                    ]
                },
                {
                    "conversations": [
                        {"from": "human", "value": " ".join(f"x{i}" for i in range(80))},
                        {"from": "gpt", "value": " ".join(f"b{i}" for i in range(80))},
                    ]
                },
            ]
            ds.write_text(json.dumps(sample), encoding="utf-8")

            exact = rpw.build_prompts(str(ds), n=4, input_tokens=150, tokenizer=tok, prompt_mode="exact_bpe")
            self.assertEqual(len(exact), 4)
            for item in exact:
                self.assertEqual(item["target_bpe_tokens"], 150)
                self.assertEqual(len(tok.encode(item["prompt"])), 150)

            native = rpw.build_prompts(
                str(ds),
                n=3,
                input_tokens=160,
                min_input_tokens=100,
                max_input_tokens=140,
                tokenizer=tok,
                prompt_mode="native",
            )
            self.assertEqual(len(native), 3)
            for item in native:
                self.assertEqual(item["concatenated_docs"], 1)
                self.assertGreaterEqual(item["target_bpe_tokens"], 100)
                self.assertLessEqual(item["target_bpe_tokens"], 140)

    def test_require_tokenizer_without_explicit_fallback(self):
        with self.assertRaises(RuntimeError):
            rpw.TokenizerAdapter.load(None, allow_char_fallback=False)

    def test_strict_usage_empty_output_and_plateau_profiler_gate(self):
        async def _run():
            state = {"calls": 0, "metrics_polls": 0, "profile_payload": None}

            async def handle_flush(_req):
                return web.json_response({"ok": True})

            async def handle_metrics(_req):
                state["metrics_polls"] += 1
                # First poll is still prefill (gen_throughput=0); subsequent polls are decode plateau.
                gen_tps = 0.0 if state["metrics_polls"] == 1 else 850.5
                running = 4 if state["metrics_polls"] >= 2 else 1
                body = (
                    f'sglang:num_running_reqs{{tp_rank="0"}} {running}\n'
                    f'sglang:num_queue_reqs{{tp_rank="0"}} 0\n'
                    f'sglang:token_usage{{tp_rank="0"}} 0.42\n'
                    f'sglang:gen_throughput{{tp_rank="0"}} {gen_tps}\n'
                )
                return web.Response(text=body)

            async def handle_start_profile(req):
                state["profile_payload"] = await req.json()
                return web.json_response({"status": "started"})

            async def handle_completions(req):
                _ = await req.json()
                idx = state["calls"]
                state["calls"] += 1
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(req)
                if idx == 0:
                    # HTTP 200 with empty output -> MUST be rejected as failed (empty_output).
                    await resp.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}]}\n\n')
                    await resp.write(b"data: [DONE]\n\n")
                elif idx == 1:
                    # HTTP 200 with text but missing usage -> MUST be rejected (missing_server_usage).
                    await resp.write(b'data: {"choices":[{"text":"hello"}]}\n\n')
                    await resp.write(b"data: [DONE]\n\n")
                else:
                    # Valid streamed response with authoritative usage & spec meta_info.
                    for chunk in ("tok1 ", "tok2 ", "tok3"):
                        await asyncio.sleep(0.08)
                        await resp.write(
                            f'data: {{"choices":[{{"text":"{chunk}"}}]}}\n\n'.encode("utf-8")
                        )
                    final_obj = {
                        "choices": [{"text": "", "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 32, "completion_tokens": 12},
                        "meta_info": {
                            "spec_num_proposed_drafts": 14,
                            "spec_num_correct_drafts": 10,
                        },
                    }
                    await resp.write(f"data: {json.dumps(final_obj)}\n\n".encode("utf-8"))
                    await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            app = web.Application()
            app.router.add_post("/flush_cache", handle_flush)
            app.router.add_get("/metrics", handle_metrics)
            app.router.add_post("/start_profile", handle_start_profile)
            app.router.add_post("/v1/completions", handle_completions)

            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

            try:
                with tempfile.TemporaryDirectory() as tmp:
                    ds = Path(tmp) / "docs.jsonl"
                    ds.write_text(
                        "\n".join(
                            json.dumps({"prompt": " ".join(f"word{i}" for i in range(60))})
                            for _ in range(6)
                        ),
                        encoding="utf-8",
                    )
                    out_dir = Path(tmp) / "out"
                    args = rpw.build_arg_parser().parse_args(
                        [
                            "--tag",
                            "unit_test",
                            "--port",
                            str(port),
                            "--model",
                            "mock-model",
                            "--allow-char-fallback",
                            "--dataset",
                            str(ds),
                            "--concurrency",
                            "4",
                            "--num-requests",
                            "6",
                            "--input-tokens",
                            "32",
                            "--output-tokens",
                            "12",
                            "--sla-ttft-s",
                            "2.0",
                            "--sla-tpot-ms",
                            "500.0",
                            "--profile",
                            "--profile-trigger-mode",
                            "plateau",
                            "--profile-min-running",
                            "3",
                            "--profile-plateau-hits",
                            "2",
                            "--profile-poll-interval-s",
                            "0.05",
                            "--profile-min-elapsed-s",
                            "0.05",
                            "--profile-timeout-s",
                            "5.0",
                            "--out-dir",
                            str(out_dir),
                            "--no-monitor",
                        ]
                    )
                    summary = await rpw.run_load(args)
                    self.assertEqual(summary["ok_requests"], 4)
                    self.assertEqual(summary["failed_requests"], 2)
                    self.assertEqual(summary["error_breakdown"].get("empty_output"), 1)
                    self.assertEqual(summary["error_breakdown"].get("missing_server_usage"), 1)
                    self.assertEqual(summary["total_out_tokens"], 48)
                    self.assertIsNotNone(summary["sla_goodput"])
                    self.assertEqual(summary["sla_goodput"]["good_requests"], 4)
                    # SLA denominator MUST be total_requests (6), not ok_requests (4).
                    self.assertEqual(summary["sla_goodput"]["total_requests"], 6)
                    self.assertAlmostEqual(summary["sla_goodput"]["good_ratio"], round(4 / 6, 4), places=4)
                    self.assertAlmostEqual(summary["sla_goodput"]["good_ratio_of_ok"], 1.0, places=4)
                    self.assertEqual(summary["spec_pooled"]["accepted_drafts"], 40)
                    self.assertEqual(summary["spec_pooled"]["proposed_drafts"], 56)
                    self.assertTrue(summary["profile_triggered"]["done"])
                    self.assertEqual(
                        summary["profile_triggered"]["gate"]["reason"],
                        "decode_plateau_confirmed",
                    )
                    self.assertIsNotNone(state["profile_payload"])

                    # Open-loop Poisson arrival mode check
                    args_poisson = rpw.build_arg_parser().parse_args(
                        [
                            "--tag",
                            "unit_poisson",
                            "--port",
                            str(port),
                            "--model",
                            "mock-model",
                            "--allow-char-fallback",
                            "--dataset",
                            str(ds),
                            "--concurrency",
                            "4",
                            "--request-rate",
                            "20.0",
                            "--num-requests",
                            "4",
                            "--input-tokens",
                            "32",
                            "--output-tokens",
                            "12",
                            "--out-dir",
                            str(out_dir),
                            "--no-monitor",
                        ]
                    )
                    summary_p = await rpw.run_load(args_poisson)
                    self.assertEqual(summary_p["arrival_mode"], "poisson_open_loop")
                    self.assertEqual(summary_p["request_rate_qps"], 20.0)
                    self.assertEqual(summary_p["ok_requests"], 4)
                    self.assertTrue(summary_p["benchmark_clean"])
                    self.assertFalse(summary["benchmark_clean"])

                    # Correctness gate: save baseline outputs and compare a second run against it
                    args_base = rpw.build_arg_parser().parse_args(
                        [
                            "--tag",
                            "corr_base",
                            "--port",
                            str(port),
                            "--model",
                            "mock-model",
                            "--allow-char-fallback",
                            "--dataset",
                            str(ds),
                            "--concurrency",
                            "2",
                            "--num-requests",
                            "2",
                            "--input-tokens",
                            "32",
                            "--output-tokens",
                            "12",
                            "--save-outputs",
                            "--out-dir",
                            str(out_dir),
                            "--no-monitor",
                        ]
                    )
                    base_sum = await rpw.run_load(args_base)
                    self.assertEqual(base_sum["ok_requests"], 2)
                    self.assertTrue((out_dir / "corr_base_outputs.jsonl").is_file())

                    args_cmp = rpw.build_arg_parser().parse_args(
                        [
                            "--tag",
                            "corr_cmp",
                            "--port",
                            str(port),
                            "--model",
                            "mock-model",
                            "--allow-char-fallback",
                            "--dataset",
                            str(ds),
                            "--concurrency",
                            "2",
                            "--num-requests",
                            "2",
                            "--input-tokens",
                            "32",
                            "--output-tokens",
                            "12",
                            "--compare-outputs",
                            str(out_dir / "corr_base_outputs.jsonl"),
                            "--out-dir",
                            str(out_dir),
                            "--no-monitor",
                        ]
                    )
                    cmp_sum = await rpw.run_load(args_cmp)
                    self.assertEqual(cmp_sum["correctness_check"]["checked_requests"], 2)
                    self.assertEqual(cmp_sum["correctness_check"]["exact_match_ratio"], 1.0)
            finally:
                await runner.cleanup()

        asyncio.run(_run())

    def test_analyze_trace_b300_kernel_classification(self):
        cases = {
            "kernel_cutlass_kda_decode_mtp_kernel": "KDA_LinearAttn_ReplaySSM",
            "fused_sigmoid_gating_delta_rule_update_kernel": "KDA_LinearAttn_ReplaySSM",
            "cutedsl_mla_decode_sm100": "Target_MLA_Attn",
            "flashinfer_batch_decode_mla_fp8": "Target_MLA_Attn",
            "trtllm_mha_decode_kernel": "Target_MLA_Attn",
            "flashinfer_mxfp4_moe_gemm_sm100": "MoE_GEMM_MXFP4",
            "deep_gemm::sm100_fp8_fp4_mega_moe_impl": "MoE_GEMM_MXFP4",
            "twoshotAllreduceKernel": "NCCL_Comm",
            "all_reduce_pull_res_rmsnorm": "NCCL_Comm",
            "ncclDevKernel_ReduceScatter_SUM_bf16": "NCCL_Comm",
            "_fwd_kernel": "DSpark_Draft_Verify_Sample",
            "dspark_verify_accept_kernel": "DSpark_Draft_Verify_Sample",
            "layer_norm_gated_fwd": "Norm_Quant_Elementwise",
        }
        for kernel_name, expected in cases.items():
            self.assertEqual(
                at.classify(kernel_name),
                expected,
                msg=f"Misclassified {kernel_name}",
            )

    def test_prometheus_spec_pooled_fallback_and_report_builder(self):
        # Verify Prometheus gauge + counter parsing and report table consistency
        prom_before = (
            'sglang:spec_num_accepted_tokens_total{tp_rank="0"} 100\n'
            'sglang:spec_num_draft_tokens_total{tp_rank="0"} 200\n'
            'sglang:spec_verify_ct_total{tp_rank="0"} 40\n'
            'sglang:spec_accept_length{tp_rank="0"} 3.5\n'
        )
        prom_after = (
            'sglang:spec_num_accepted_tokens_total{tp_rank="0"} 240\n'
            'sglang:spec_num_draft_tokens_total{tp_rank="0"} 480\n'
            'sglang:spec_verify_ct_total{tp_rank="0"} 80\n'
            'sglang:spec_accept_length{tp_rank="0"} 4.5\n'
        )
        g0 = rpw.parse_prometheus_gauges(prom_before)
        g1 = rpw.parse_prometheus_gauges(prom_after)
        self.assertEqual(g1["spec_accepted_total"] - g0["spec_accepted_total"], 140.0)
        self.assertEqual(g1["spec_draft_total"] - g0["spec_draft_total"], 280.0)
        self.assertEqual(g1["spec_verify_ct_total"] - g0["spec_verify_ct_total"], 40.0)

        nv18_dir = Path(__file__).resolve().parents[2] / "results" / "kimi_k3_b300_20261224_nv18"
        if nv18_dir.is_dir():
            data = brt.load_arm_summaries(nv18_dir)
            payload = brt.build_summary_payload(data)
            self.assertEqual(payload["totals"]["arms"], 14)
            self.assertEqual(payload["totals"]["failed_requests"], 0)
            self.assertAlmostEqual(payload["arms"]["dspark_static_bf16"]["c1_8k1k"]["out_tok_s"], 276.0, places=1)
            self.assertAlmostEqual(payload["arms"]["nospec"]["c64_8k1k"]["tpot_p50_ms"], 43.49, places=2)
            self.assertAlmostEqual(payload["arms"]["nospec_fp8"]["c64_8k1k"]["out_tok_s"], 1246.7, places=1)
            self.assertAlmostEqual(payload["arms"]["tp8_dcp1_longctx"]["c8_64k1k"]["out_tok_s"], 253.9, places=1)
            self.assertAlmostEqual(payload["arms"]["dspark_compact_ctx_sps_v3"]["c64_8k1k"]["out_tok_s"], 1661.4, places=1)

    def test_p0_1_adversarial_length_validation_and_sla_denominator(self):
        """Reproduce the audit attack: expected 2048/512 with ignore_eos=True,
        server returns prompt_tokens=10 / completion_tokens=1 -> MUST FAIL,
        and SLA good_ratio MUST divide by total_requests (not ok_requests)."""

        async def _run():
            call_idx = {"n": 0}

            async def handle_completions(req):
                _ = await req.json()
                idx = call_idx["n"]
                call_idx["n"] += 1
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(req)
                await resp.write(b'data: {"choices":[{"text":"x"}]}\n\n')
                if idx == 0:
                    # Case A: prompt_tokens truncated (10 vs expected 2048), completion_tokens=1, stop
                    final_obj = {
                        "choices": [{"text": "", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                    }
                elif idx == 1:
                    # Case B: prompt_tokens valid (2048), but output truncated (1 vs 512 under ignore_eos)
                    final_obj = {
                        "choices": [{"text": "", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 2048, "completion_tokens": 1},
                    }
                elif idx == 2:
                    # Case C: prompt_tokens valid (2048+1 BOS within tol), output full (512) -> PASS
                    final_obj = {
                        "choices": [{"text": "", "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 2049, "completion_tokens": 512},
                    }
                else:
                    # Case D: prompt_tokens valid (2048), output full (512) -> PASS
                    final_obj = {
                        "choices": [{"text": "", "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 2048, "completion_tokens": 512},
                    }
                await resp.write(f"data: {json.dumps(final_obj)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            app = web.Application()
            app.router.add_post("/v1/completions", handle_completions)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

            try:
                async with aiohttp.ClientSession() as session:
                    url = f"http://127.0.0.1:{port}/v1/completions"
                    results = []
                    for i in range(4):
                        r = await rpw.send_one(
                            session=session,
                            url=url,
                            model="mock",
                            prompt_item={"req_index": i, "prompt": "p", "target_bpe_tokens": 2048, "concatenated_docs": 1},
                            max_tokens=512,
                            temperature=0.0,
                            ignore_eos=True,
                            require_usage=True,
                            enforce_exact_input_len=True,
                            prompt_len_tolerance=2,
                            enforce_ignore_eos_len=True,
                        )
                        results.append(r)

                self.assertFalse(results[0]["ok"])
                self.assertTrue(results[0]["err"].startswith("prompt_tokens_mismatch"))
                self.assertFalse(results[1]["ok"])
                self.assertTrue(results[1]["err"].startswith("truncated_output_under_ignore_eos"))
                self.assertTrue(results[2]["ok"])
                self.assertTrue(results[3]["ok"])

                ok = [r for r in results if r["ok"]]
                sla = rpw.compute_sla_goodput(ok, len(results), wall_s=1.0, sla_ttft_s=5.0, sla_tpot_ms=50.0, sla_e2e_s=None)
                self.assertEqual(sla["total_requests"], 4)
                self.assertEqual(sla["good_requests"], 2)
                self.assertAlmostEqual(sla["good_ratio"], 0.5, places=4)
                self.assertAlmostEqual(sla["good_ratio_of_ok"], 1.0, places=4)
            finally:
                await runner.cleanup()

        import aiohttp
        asyncio.run(_run())

    def test_verify_spec_parity_compare(self):
        base = [
            {"id": 0, "regime": "code", "in_tokens": 20, "out_tokens": 128, "output_sha256": "aaa", "output_text": "hello world"},
            {"id": 1, "regime": "rollback", "in_tokens": 30, "out_tokens": 128, "output_sha256": "bbb", "output_text": "abcdefghij"},
        ]
        cand_ok = [
            {"id": 0, "regime": "code", "in_tokens": 20, "out_tokens": 128, "output_sha256": "aaa", "output_text": "hello world"},
            {"id": 1, "regime": "rollback", "in_tokens": 30, "out_tokens": 128, "output_sha256": "ccc", "output_text": "abcdefghiX"},
        ]
        rep = vsp.compare_parity(base, cand_ok, min_exact_ratio=0.5, min_prefix_ratio=0.9)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["exact_match_ratio"], 0.5)
        self.assertAlmostEqual(rep["mean_common_prefix_ratio"], 0.95, places=4)

        cand_bad = [
            {"id": 0, "regime": "code", "in_tokens": 20, "out_tokens": 128, "output_sha256": "zzz", "output_text": "completely wrong"},
            {"id": 1, "regime": "rollback", "in_tokens": 30, "out_tokens": 128, "output_sha256": "yyy", "output_text": "wrong too"},
        ]
        rep_bad = vsp.compare_parity(base, cand_bad, min_exact_ratio=0.5, min_prefix_ratio=0.9)
        self.assertFalse(rep_bad["passed"])

    def test_real_kimi_k3_tokenizer_if_present(self):
        model_dir = Path("/model")
        dataset = Path("/datasets/ShareGPT_V3_unfiltered_cleaned_split.json")
        if not (model_dir.is_dir() and dataset.is_file()):
            self.skipTest("Kimi-K3 model or ShareGPT dataset not mounted")
        tok = rpw.TokenizerAdapter.load(str(model_dir), allow_char_fallback=False)
        self.assertTrue(tok.is_exact_bpe)
        exact = rpw.build_prompts(
            str(dataset), n=4, input_tokens=2048, tokenizer=tok, prompt_mode="exact_bpe"
        )
        for item in exact:
            self.assertEqual(item["target_bpe_tokens"], 2048)
            self.assertEqual(len(tok.encode(item["prompt"])), 2048)
        native = rpw.build_prompts(
            str(dataset),
            n=4,
            input_tokens=4096,
            min_input_tokens=512,
            max_input_tokens=4096,
            tokenizer=tok,
            prompt_mode="native",
        )
        self.assertEqual(len(native), 4)
        for item in native:
            self.assertEqual(item["concatenated_docs"], 1)
            self.assertGreaterEqual(item["target_bpe_tokens"], 512)
            self.assertLessEqual(item["target_bpe_tokens"], 4096)


if __name__ == "__main__":
    unittest.main()
