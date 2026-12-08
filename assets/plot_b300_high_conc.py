"""Generate the 2026-12-08 high-concurrency optimization & trace breakdown figure."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ASSETS = Path(__file__).resolve().parent
SUMMARY = ASSETS.parent / "results" / "kimi_k3_b300_20261208" / "summary.json"

INK = "#14292f"
MUTED = "#50646c"
GRID = "#e1e8e9"
NOSPEC = "#536677"
DEFAULT_DS = "#8a9ba8"
STATIC_M360 = "#2b8cbe"
OPT_COMPACT = "#087b73"
ACCENT_WARN = "#b65e20"


def style_ax(ax, grid_axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6, colors=INK, labelsize=9.5)


def main():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(12.2, 4.9), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=(1.02, 1.15), left=0.148, right=0.972, bottom=0.16, top=0.73, wspace=0.26
    )

    fig.text(
        0.045,
        0.91,
        "High-Concurrency Profiling & Compact-Verify Optimization (8× B300)",
        fontsize=18.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.84,
        "Kimi-K3 MXFP4  /  TP8  /  ShareGPT real-text workload  /  Mamba pool unlock (39→72) + Compact SPS + Sync-free Verify",
        fontsize=10.2,
        color=MUTED,
    )
    fig.add_artist(Line2D([0.045, 0.972], [0.79, 0.79], color=GRID, linewidth=0.9))

    # Left subplot: True bs=64 11-step pure-decode GPU kernel time breakdown (ms)
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, grid_axis="x")
    tb = data["trace_breakdown_true_bs64_11steps_ms"]
    cats = ["NCCL AllReduce", "MXFP4 MoE GEMM", "MLA + KDA + Other"]
    static_vals = [
        tb["static_m360"]["nccl_comm_ms"],
        tb["static_m360"]["moe_mxfp4_ms"],
        tb["static_m360"]["other_total_ms"],
    ]
    compact_vals = [
        tb["compact_opt_m360"]["nccl_comm_ms"],
        tb["compact_opt_m360"]["moe_mxfp4_ms"],
        tb["compact_opt_m360"]["other_total_ms"],
    ]
    y = [2, 1, 0]
    h = 0.34
    b1 = ax1.barh([i + h / 2 for i in y], static_vals, height=h, color=STATIC_M360, label="Static DSpark (bs=64)")
    b2 = ax1.barh([i - h / 2 for i in y], compact_vals, height=h, color=OPT_COMPACT, label="Compact + SPS + PR #56251")
    ax1.set_yticks(y, cats)
    ax1.set_xlim(0, 1980)
    ax1.set_xlabel("11-step pure-decode GPU kernel time (ms, lower is better)", color=MUTED, fontsize=9.5)
    ax1.set_title("Pure-Decode GPU Time (−21.0% total)", loc="left", fontsize=11.5, weight="bold", color=INK, pad=10)

    for rect, val in zip(b1, static_vals):
        ax1.text(val + 25, rect.get_y() + rect.get_height() / 2, f"{val:.0f} ms", va="center", fontsize=8.8, color=MUTED)
    deltas = ["−23.5%", "−22.9%", ""]
    for rect, val, d in zip(b2, compact_vals, deltas):
        lbl = f"{val:.0f} ms ({d})" if d else f"{val:.0f} ms"
        ax1.text(val + 25, rect.get_y() + rect.get_height() / 2, lbl, va="center", fontsize=8.8, weight="bold", color=OPT_COMPACT)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.8)

    # Right subplot: C128 (2K/512) 4-arm throughput & steady-state decode peak
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, grid_axis="y")
    arms = ["Spec off\n(mamba=360)", "Default DSpark\n(capped @ 39)", "Static DSpark\n(mamba=360)", "Compact + SPS\n+ PR #56251"]
    c128 = data["c128_2k512_four_arm"]
    e2e_tps = [r["out_tok_s"] for r in c128]
    peak_tps = [r["peak_decode_tok_s"] for r in c128]
    x = list(range(len(arms)))
    w = 0.35

    bars_e2e = ax2.bar([i - w / 2 for i in x], e2e_tps, width=w, color=[NOSPEC, DEFAULT_DS, STATIC_M360, OPT_COMPACT], label="End-to-end output tok/s")
    bars_pk = ax2.bar([i + w / 2 for i in x], peak_tps, width=w, color=[NOSPEC, DEFAULT_DS, STATIC_M360, OPT_COMPACT], alpha=0.38, label="Steady-state peak decode tok/s")
    ax2.set_xticks(x, arms)
    ax2.set_ylim(0, 1730)
    ax2.set_ylabel("8-GPU output tokens / s", color=MUTED, fontsize=9.5)
    ax2.set_title("C128 Throughput (2K in / 512 out, 128 reqs)", loc="left", fontsize=11.5, weight="bold", color=INK, pad=10)

    for rect, val in zip(bars_e2e, e2e_tps):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 24, f"{val:.0f}", ha="center", fontsize=8.8, weight="bold", color=INK)
    for rect, val in zip(bars_pk, peak_tps):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 24, f"{val:.0f}", ha="center", fontsize=8.6, color=MUTED)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.8)

    fig.savefig(ASSETS / "kimi-k3-b300-high-conc-opt.svg", facecolor="white")
    fig.savefig(ASSETS / "kimi-k3-b300-high-conc-opt.png", dpi=180, facecolor="white")
    plt.close(fig)
    print("FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
