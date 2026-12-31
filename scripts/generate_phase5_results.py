"""Generate Phase 5 traffic/energy CSV and publication plots from model/baseline_traffic.py."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.baseline_traffic import (
    ALL_MODES,
    ALL_SCHEMES,
    HOROWITZ_45NM_ENERGY,
    TrafficMetrics,
    compute_sram_working_set_bytes,
    sweep_context_lengths,
)
from model.config import DEFAULT_CONFIG, DEFAULT_CONTEXT_LENGTHS


SCHEME_LABELS: dict[str, str] = {
    "naive_fp16": "Naive FP16 (DRAM S/P)",
    "naive_int8": "Naive Un-tiled INT8 (DRAM S/P)",
    "edgedecode_tiled_int8": "EdgeDecode Tiled INT8 (On-Chip S/P)",
}

SCHEME_COLORS: dict[str, str] = {
    "naive_fp16": "#DC2626",
    "naive_int8": "#D97706",
    "edgedecode_tiled_int8": "#0F766E",
}

SCHEME_MARKERS: dict[str, str] = {
    "naive_fp16": "s",
    "naive_int8": "^",
    "edgedecode_tiled_int8": "o",
}


def write_bytes_per_token_csv(
    metrics: list[TrafficMetrics],
    out_csv: Path,
) -> None:
    """Write all 42 (mode, T, scheme) rows plus reduction ratios to CSV."""
    by_key = {(m.mode, m.context_len, m.scheme): m for m in metrics}
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "mode",
        "context_len",
        "scheme",
        "n_heads",
        "head_dim",
        "d_model",
        "tile_br",
        "tile_bc",
        "dram_bytes_total",
        "dram_bytes_per_token",
        "sram_bytes_total",
        "sram_bytes_per_token",
        "macs_total",
        "ops_total",
        "ops_per_token",
        "arithmetic_intensity",
        "mac_energy_pj",
        "sram_energy_pj",
        "dram_energy_pj",
        "total_energy_pj",
        "energy_per_token_pj",
        "dram_reduction_vs_naive_fp16",
        "dram_reduction_vs_naive_int8",
        "energy_reduction_vs_naive_fp16",
        "energy_reduction_vs_naive_int8",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics:
            fp16 = by_key[(m.mode, m.context_len, "naive_fp16")]
            nint8 = by_key[(m.mode, m.context_len, "naive_int8")]
            row = m.to_dict()
            row["dram_reduction_vs_naive_fp16"] = round(
                fp16.dram_bytes_per_token / m.dram_bytes_per_token, 6
            )
            row["dram_reduction_vs_naive_int8"] = round(
                nint8.dram_bytes_per_token / m.dram_bytes_per_token, 6
            )
            row["energy_reduction_vs_naive_fp16"] = round(
                fp16.energy_per_token_pj / m.energy_per_token_pj, 6
            )
            row["energy_reduction_vs_naive_int8"] = round(
                nint8.energy_per_token_pj / m.energy_per_token_pj, 6
            )
            writer.writerow(row)


def plot_bytes_per_token(
    metrics: list[TrafficMetrics],
    out_png: Path,
) -> None:
    """Render Decode and Prefill off-chip DRAM bytes/token comparison plot."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    by_key = {(m.mode, m.context_len, m.scheme): m for m in metrics}
    t_vals = list(DEFAULT_CONTEXT_LENGTHS)

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=220)
    cfg = DEFAULT_CONFIG
    ws_dec = compute_sram_working_set_bytes(cfg, is_decode=True)
    ws_pre = compute_sram_working_set_bytes(cfg, is_decode=False)

    titles = {
        "decode": f"Decode (B_r = 1, B_c = {cfg.tile_bc}) — Off-Chip DRAM / Token",
        "prefill": f"Prefill (B_r = {cfg.tile_br}, B_c = {cfg.tile_bc}) — Off-Chip DRAM / Token",
    }

    for ax, mode in zip(axes, ALL_MODES):
        for scheme in ALL_SCHEMES:
            ys = [by_key[(mode, t, scheme)].dram_bytes_per_token for t in t_vals]
            ax.plot(
                t_vals,
                ys,
                label=SCHEME_LABELS[scheme],
                color=SCHEME_COLORS[scheme],
                marker=SCHEME_MARKERS[scheme],
                linewidth=2.2,
                markersize=6.5,
            )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(t_vals)
        ax.set_xticklabels([str(t) for t in t_vals], fontsize=9)
        ax.set_xlabel("Context Length T (tokens)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Off-Chip DRAM Traffic (Bytes / Token)", fontsize=10, fontweight="bold")
        ax.set_title(titles[mode], fontsize=11, fontweight="bold", pad=10)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

        fp16_1024 = by_key[(mode, 1024, "naive_fp16")].dram_bytes_per_token
        int8_1024 = by_key[(mode, 1024, "naive_int8")].dram_bytes_per_token
        ed_1024 = by_key[(mode, 1024, "edgedecode_tiled_int8")].dram_bytes_per_token
        red_fp16 = fp16_1024 / ed_1024
        red_int8 = int8_1024 / ed_1024

        callout = (
            f"T = 1024:\n"
            f"EdgeDecode: {int(ed_1024):,} B/tok\n"
            f"Naive INT8: {int(int8_1024):,} B/tok\n"
            f"Naive FP16: {int(fp16_1024):,} B/tok\n"
            f"Savings: {red_fp16:.2f}x vs FP16 ({red_int8:.2f}x vs INT8)"
        )
        ax.text(
            0.97,
            0.05,
            callout,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0FDFA", edgecolor="#0F766E", linewidth=1.1),
        )

    fig.suptitle(
        f"EdgeDecode Off-Chip DRAM Traffic Reduction (D={cfg.d_model}, H={cfg.n_heads}, d_k={cfg.head_dim}, "
        f"SRAM Working Set: {ws_dec} B Decode / {ws_pre:,} B Prefill <= {cfg.sram_bytes:,} B)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def plot_energy_and_ai(
    metrics: list[TrafficMetrics],
    out_png: Path,
) -> None:
    """Render Arithmetic Intensity + Horowitz 45nm Energy/Token breakdown plots."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    by_key = {(m.mode, m.context_len, m.scheme): m for m in metrics}
    t_vals = list(DEFAULT_CONTEXT_LENGTHS)
    e = HOROWITZ_45NM_ENERGY

    fig, (ax_ai, ax_dec, ax_pre) = plt.subplots(
        1, 3, figsize=(16.8, 5.7), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]}
    )

    # Panel 1: Arithmetic Intensity (OPs/byte) + 8x8 Array Ridge-Point Band
    ax_ai.axhspan(8.0, 40.0, color="#E2E8F0", alpha=0.65, zorder=1, label="8x8 Array Ridge Band (8-40 OP/B)")
    for scheme in ALL_SCHEMES:
        ai_pre = [by_key[("prefill", t, scheme)].arithmetic_intensity for t in t_vals]
        ai_dec = [by_key[("decode", t, scheme)].arithmetic_intensity for t in t_vals]
        ax_ai.plot(
            t_vals,
            ai_pre,
            color=SCHEME_COLORS[scheme],
            marker=SCHEME_MARKERS[scheme],
            linestyle="-",
            linewidth=2.1,
            markersize=5.8,
            label=f"Prefill: {SCHEME_LABELS[scheme].split(' (')[0]}",
        )
        ax_ai.plot(
            t_vals,
            ai_dec,
            color=SCHEME_COLORS[scheme],
            marker=SCHEME_MARKERS[scheme],
            linestyle="--",
            linewidth=1.8,
            markersize=5.2,
            alpha=0.9,
            label=f"Decode: {SCHEME_LABELS[scheme].split(' (')[0]}",
        )

    ax_ai.set_xscale("log", base=2)
    ax_ai.set_yscale("log")
    ax_ai.set_ylim(0.55, 750.0)
    ax_ai.set_xticks(t_vals)
    ax_ai.set_xticklabels([str(t) for t in t_vals], fontsize=8.5)
    ax_ai.set_xlabel("Context Length T (tokens)", fontsize=9.8, fontweight="bold")
    ax_ai.set_ylabel("Arithmetic Intensity (OPs / DRAM Byte)", fontsize=9.8, fontweight="bold")
    ax_ai.set_title("Arithmetic Intensity vs. Roofline Ridge Band", fontsize=10.5, fontweight="bold", pad=9)
    ax_ai.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_ai.legend(loc="upper left", fontsize=6.7, ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    ax_ai.annotate(
        "Prefill EdgeDecode:\n120.5 OP/B @ T=1024\n(Compute-bound)",
        xy=(1024, 120.4706),
        xytext=(135, 52),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1),
        fontsize=7.5,
        fontweight="bold",
        color="#134E4A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#0F766E", lw=0.8),
    )
    ax_ai.annotate(
        "Decode EdgeDecode:\n2.00 OP/B (BW-bound,\n2.12x vs FP16 0.94)",
        xy=(1024, 1.9980),
        xytext=(85, 3.1),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1),
        fontsize=7.5,
        fontweight="bold",
        color="#134E4A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#0F766E", lw=0.8),
    )

    # Panel 2 & 3: Energy / Token Breakdown at T=1024 (Decode in uJ/tok, Prefill in nJ/tok)
    short_names = ["Naive\nFP16", "Naive\nINT8", "EdgeDecode\nTiled INT8"]
    x_pos = np.arange(len(ALL_SCHEMES))
    bar_w = 0.56

    for ax, mode, scale_div, unit_lbl, title in (
        (ax_dec, "decode", 1e6, "Energy / Token (uJ/tok)", "Decode Energy / Token @ T=1024"),
        (ax_pre, "prefill", 1e3, "Energy / Token (nJ/tok)", "Prefill Energy / Token @ T=1024"),
    ):
        tokens = 1.0 if mode == "decode" else 1024.0
        dram_vals = [by_key[(mode, 1024, s)].dram_energy_pj / tokens / scale_div for s in ALL_SCHEMES]
        sram_vals = [by_key[(mode, 1024, s)].sram_energy_pj / tokens / scale_div for s in ALL_SCHEMES]
        mac_vals = [by_key[(mode, 1024, s)].mac_energy_pj / tokens / scale_div for s in ALL_SCHEMES]
        tot_vals = [d + sr + m for d, sr, m in zip(dram_vals, sram_vals, mac_vals)]

        ax.bar(x_pos, dram_vals, width=bar_w, color="#1D4ED8", label="DRAM (160 pJ/B)")
        ax.bar(x_pos, sram_vals, width=bar_w, bottom=dram_vals, color="#0D9488", label="SRAM (1.25 pJ/B)")
        bottoms = [d + sr for d, sr in zip(dram_vals, sram_vals)]
        ax.bar(
            x_pos,
            mac_vals,
            width=bar_w,
            bottom=bottoms,
            color="#F59E0B",
            label="MAC (0.23 INT8 / 1.50 FP16 pJ)",
        )

        top_ylim = max(tot_vals) * 1.18
        ax.set_ylim(0, top_ylim)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_names, fontsize=8.8, fontweight="bold")
        ax.set_ylabel(unit_lbl, fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

        fp16_tot = tot_vals[0]
        for idx_b, tot in enumerate(tot_vals):
            lbl = f"{tot:,.1f} nJ" if scale_div == 1e3 else f"{tot:.2f} uJ"
            if idx_b == 2:
                lbl += f"\n({fp16_tot / tot:.2f}x less)"
            ax.text(
                x_pos[idx_b],
                tot + top_ylim * 0.02,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )

    fig.suptitle(
        "EdgeDecode Arithmetic Intensity & Energy Breakdown (T=1024, D=64, H=2, Br=64/1, Bc=8)",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        f"Energy model: Horowitz ISSCC 2014 (45 nm CMOS @ 0.9 V) generic academic reference "
        f"[INT8 MAC={e.mac_int8_pj:.2f} pJ, FP16 MAC={e.mac_fp16_pj:.2f} pJ, "
        f"SRAM={e.sram_pj_per_byte:.2f} pJ/B, DRAM={e.dram_pj_per_byte:.1f} pJ/B] — relative comparison only.",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    metrics = sweep_context_lengths()

    csv_path = results_dir / "bytes_per_token.csv"
    bpt_png = results_dir / "bytes_per_token.png"
    eng_png = results_dir / "energy_and_ai.png"

    write_bytes_per_token_csv(metrics, csv_path)
    plot_bytes_per_token(metrics, bpt_png)
    plot_energy_and_ai(metrics, eng_png)

    print(f"Generated {csv_path} ({len(metrics)} data rows)")
    print(f"Generated {bpt_png} ({bpt_png.stat().st_size} bytes)")
    print(f"Generated {eng_png} ({eng_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
