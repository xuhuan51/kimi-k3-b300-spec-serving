#!/usr/bin/env python3
"""Auto-generate verified benchmark summary JSON and Markdown tables from archived
2026-12-24 NV18 *_summary.json files, eliminating manual transcription errors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ARMS_ORDER = [
    ("nospec", "Arm 1 `nospec`", "Autoregressive, BF16 KV, `m=0.88`, `max_req=128`"),
    ("nospec_fp8", "Arm 1b `nospec_fp8` (Clean)", "**Autoregressive, FP8 KV, `m=0.90`, `max_req=90`, Clean**"),
    ("dspark_static", "Arm 2 `dspark_static`", "Static DSpark, BF16 KV, `m360`, `max_req=72`"),
    ("dspark_static_bf16", "Arm 3 `dspark_static_bf16`", "Static DSpark, **BF16 SSM** + FP8 KV, `m640`, `max_req=128`"),
    ("dspark_compact_autosps", "Arm 4 `dspark_compact_autosps` (Old)", "Compact (Triton KDA fallback, Auto-SPS unapplied), FP8 KV, `m360`, `0.90`, `max_req=90`"),
    ("dflash2", "Arm 5 `dflash2`", "**DFlash2** (`block=8`, MLA `triton`), FP8 KV, FP32 SSM, `m360`, `0.90`, `max_req=90`"),
    ("dspark_static_fp8", "Arm 6 `dspark_static_fp8`", "**Static DSpark**, FP8 KV, FP32 SSM, `m360`, `0.90`, `max_req=90`"),
    ("dspark_static_fp8_clean", "Arm 6b `dspark_static_fp8` (Clean)", "**Static DSpark, Clean `c64` (no Profiler)**, FP8 KV, `m360`, `0.90`"),
    ("dspark_compact_opt", "Arm 7 `dspark_compact_opt`", "**Compact + CuTeDSL Ragged KDA + Fixed Auto-SPS (#56290)**, FP8 KV, `m360`, `0.90`"),
    ("dspark_compact_ctx_sps", "Arm 8 `dspark_compact_ctx_sps`", "**Arm 7 + Diverse-Router & Context-Aware Auto-SPS** (`kv_slope=22.86ns/tok`)"),
    ("dspark_compact_ctx_sps_v3", "Arm 8b `dspark_compact_ctx_sps_v3` (Clean)", "**Dispersed-Page Auto-SPS (`14.15ns/tok`) + Fixed `0002`, Clean (no Profiler)**"),
    ("ep8_megamoe_compact", "Arm 9 `ep8_megamoe_compact`", "**EP8 DeepGEMM `fp8_fp4_mega_moe` + `shared-tp=8`**, `ctx=65536` (`1.30M` KV)"),
    ("tp8_dcp1_longctx", "Arm 10a `tp8_dcp1_longctx` (Clean)", "**TP8 + DCP=1 (`1.10M` KV)**, Static DSpark, FP8 KV, `ctx=65536`"),
    ("dcp4_longctx", "Arm 10b `dcp4_longctx`", "**TP8 + DCP=4 (`cutedsl_mla`, `3.30M` KV)**, Static DSpark, FP8 KV, `ctx=65536`"),
]

CASES = [
    "c1_8k1k",
    "c16_8k1k",
    "c64_8k1k",
    "c128_2k512",
    "qps2_2k512",
    "c32_16k1k",
    "c16_32k1k",
    "c8_64k1k",
]


def load_arm_summaries(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    data: dict[str, dict[str, dict[str, Any]]] = {}
    for arm_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        arm_cases: dict[str, dict[str, Any]] = {}
        for jf in sorted(arm_dir.glob("*_summary.json")):
            case_name = jf.name[: -len("_summary.json")]
            arm_cases[case_name] = json.loads(jf.read_text(encoding="utf-8"))
        if arm_cases:
            data[arm_dir.name] = arm_cases
    return data


def _fmt_tok_tpot(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    return f"{d['out_tok_s']:,.1f} ({d['tpot_p50_ms']:.2f}ms)"


def _fmt_c64(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    sla = d.get("sla_goodput") or {}
    sla_pct = f"{sla.get('good_ratio', 0.0) * 100:.1f}%" if sla else "—"
    return f"{d['out_tok_s']:,.1f} ({d['ttft_p50_s']:.2f}s / {d['tpot_p50_ms']:.2f}ms / {sla_pct})"


def _fmt_c128(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    sla = d.get("sla_goodput") or {}
    if sla:
        return f"{d['out_tok_s']:,.1f} ({sla['good_ratio']*100:.1f}% / {sla['good_out_tok_s']:,.1f})"
    return f"{d['out_tok_s']:,.1f}"


def _fmt_qps2(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    sla = d.get("sla_goodput") or {}
    sla_pct = f"{sla.get('good_ratio', 0.0) * 100:.1f}%" if sla else "—"
    return f"{d['out_tok_s']:,.1f} ({d['tpot_p50_ms']:.2f}ms / {sla_pct})"


def _fmt_long(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    return f"{d['out_tok_s']:,.1f} ({d['tpot_p50_ms']:.2f}ms / {d['e2e_p95_s']:.2f}s)"


def _fmt_long_sla(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    sla = d.get("sla_goodput") or {}
    sla_pct = f"{sla.get('good_ratio', 0.0) * 100:.1f}%" if sla else "—"
    return f"{d['out_tok_s']:,.1f} ({d['tpot_p50_ms']:.2f}ms / {d['e2e_p95_s']:.2f}s / {sla_pct})"


def build_summary_payload(data: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    total_cases = 0
    total_ok_reqs = 0
    total_failed_reqs = 0
    profile_attached_cases: list[str] = []
    compact_arms: dict[str, dict[str, Any]] = {}

    for arm_key, cases in data.items():
        compact_arms[arm_key] = {}
        for cname, obj in cases.items():
            if cname == "warmup_c4":
                continue
            total_cases += 1
            total_ok_reqs += int(obj.get("ok_requests", 0))
            total_failed_reqs += int(obj.get("failed_requests", 0))
            prof = obj.get("profile_triggered") or {}
            if prof.get("done"):
                profile_attached_cases.append(f"{arm_key}/{cname}")
            compact_arms[arm_key][cname] = {
                "ok_requests": obj.get("ok_requests"),
                "failed_requests": obj.get("failed_requests"),
                "wall_s": obj.get("wall_s"),
                "out_tok_s": obj.get("out_tok_s"),
                "ttft_p50_s": obj.get("ttft_p50_s"),
                "ttft_p95_s": obj.get("ttft_p95_s"),
                "tpot_p50_ms": obj.get("tpot_p50_ms"),
                "tpot_p95_ms": obj.get("tpot_p95_ms"),
                "e2e_p95_s": obj.get("e2e_p95_s"),
                "sla_goodput": obj.get("sla_goodput"),
                "profile_attached": bool(prof.get("done")),
                "accept_len_snapshot": (prof.get("gate") or {}).get("snapshot", {}).get("accept_len"),
            }
    return {
        "schema_version": 1,
        "generated_by": "benchmark/kimi_k3_b300/build_nv18_report_tables.py",
        "totals": {
            "arms": len(data),
            "timed_cases": total_cases,
            "ok_requests": total_ok_reqs,
            "failed_requests": total_failed_reqs,
        },
        "caveats": {
            "profile_attached_cases": sorted(profile_attached_cases),
            "note": (
                "Cases listed in profile_attached_cases triggered 10-step 8-rank PyTorch Profiler "
                "mid-run; future runs via hardened run_nv18_stage*.sh separate clean benchmark runs "
                "from dedicated profiling runs."
            ),
        },
        "arms": compact_arms,
    }


def render_markdown_tables(data: dict[str, dict[str, dict[str, Any]]]) -> str:
    lines = [
        "| Arm | Key Configuration | `c1_8k1k` tok/s (TPOT) | `c16_8k1k` tok/s (TPOT) | `c64_8k1k`* tok/s (TTFT / TPOT / SLA) | `c128_2k512` tok/s (SLA Goodput) | `qps2_2k512` tok/s (TPOT / SLA) | `c32_16k1k` tok/s (TPOT / E2E P95) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_key, label, cfg in ARMS_ORDER:
        cases = data.get(arm_key, {})
        lines.append(
            f"| **{label}** | {cfg} | "
            f"{_fmt_tok_tpot(cases.get('c1_8k1k'))} | "
            f"{_fmt_tok_tpot(cases.get('c16_8k1k'))} | "
            f"{_fmt_c64(cases.get('c64_8k1k'))} | "
            f"{_fmt_c128(cases.get('c128_2k512'))} | "
            f"{_fmt_qps2(cases.get('qps2_2k512'))} | "
            f"{_fmt_long(cases.get('c32_16k1k'))} |"
        )
    lines.append("")
    lines.append("### Extended Long-Context Sweep (`16K / 32K / 64K`, `ctx=65536`)")
    lines.append("")
    lines.append("| Arm | `c32_16k1k` tok/s (TPOT / E2E P95 / SLA) | `c16_32k1k` tok/s (TPOT / E2E P95 / SLA) | `c8_64k1k` tok/s (TPOT / E2E P95 / SLA) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for arm_key, label in (
        ("ep8_megamoe_compact", "Arm 9 `ep8_megamoe_compact` (`DCP=1`, `1.30M` KV)"),
        ("tp8_dcp1_longctx", "Arm 10a `tp8_dcp1_longctx` (`TP8 + DCP=1`, `1.10M` KV, Clean)"),
        ("dcp4_longctx", "Arm 10b `dcp4_longctx` (`TP8 + DCP=4`, `3.30M` KV)"),
    ):
        cases = data.get(arm_key, {})
        lines.append(
            f"| **{label}** | "
            f"{_fmt_long_sla(cases.get('c32_16k1k'))} | "
            f"{_fmt_long_sla(cases.get('c16_32k1k'))} | "
            f"{_fmt_long_sla(cases.get('c8_64k1k'))} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "results_dir",
        nargs="?",
        default="results/kimi_k3_b300_20261224_nv18",
        help="Path to kimi_k3_b300_20261224_nv18 directory",
    )
    ap.add_argument("--write-summary-json", action="store_true", help="Write summary.json into results_dir")
    args = ap.parse_args()

    root = Path(args.results_dir)
    if not root.is_dir():
        print(f"[ERROR] Directory not found: {root}", file=sys.stderr)
        sys.exit(1)

    data = load_arm_summaries(root)
    payload = build_summary_payload(data)
    if args.write_summary_json:
        out = root / "summary.json"
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {out} ({payload['totals']['arms']} arms, {payload['totals']['timed_cases']} cases, {payload['totals']['failed_requests']} failures)")

    print(render_markdown_tables(data))


if __name__ == "__main__":
    main()
