"""Parse EdgeDecode demo VCDs and render annotated PNG waveform summaries.

Generates crisp multi-panel matplotlib waveform summaries from strictly scoped
VCDs (`demo/out/demo_decode.vcd` and `demo/out/demo_prefill.vcd`) so RTL
waveforms can be inspected directly without opening the GTKWave GUI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


FSM_STATE_NAMES: dict[int, str] = {
    0: "IDLE",
    1: "INIT",
    2: "LOAD_Q",
    3: "CHK_C",
    4: "LOAD_KV",
    5: "QKT",
    6: "REQ_QK",
    7: "SOFTMAX",
    8: "RESC_O",
    9: "PV",
    10: "NEXT_KV",
    11: "FINAL_DIV",
    12: "REQ_OUT",
    13: "STORE_O",
    14: "DONE",
}

FSM_STATE_COLORS: dict[int, str] = {
    0: "#cbd5e1",
    1: "#94a3b8",
    2: "#38bdf8",
    3: "#a5b4fc",
    4: "#0284c7",
    5: "#2563eb",
    6: "#7c3aed",
    7: "#db2777",
    8: "#ea580c",
    9: "#059669",
    10: "#64748b",
    11: "#d97706",
    12: "#9333ea",
    13: "#0d9488",
    14: "#16a34a",
}

SA_MODE_NAMES: dict[int, str] = {
    0: "MODE_QKT",
    1: "MODE_PV_LO",
    2: "MODE_PV_HI",
}


@dataclass
class VcdTrace:
    timescale: str
    clk_period: int
    signals: dict[str, list[tuple[int, int | None]]]
    max_time: int


def _parse_val(token: str) -> int | None:
    if not token:
        return None
    if any(ch in token for ch in ("x", "X", "z", "Z")):
        return None
    if len(token) == 1 and token in ("0", "1"):
        return int(token)
    return int(token, 2)


def parse_vcd(vcd_path: Path) -> VcdTrace:
    """Stream-parse a VCD file into per-signal (time, int|None) transition lists."""
    scope_stack: list[str] = []
    id_to_names: dict[str, list[str]] = {}
    timescale = "1ns"
    signals: dict[str, list[tuple[int, int | None]]] = {}

    in_defs = True
    cur_time = 0
    max_time = 0

    with vcd_path.open("r", encoding="utf-8", errors="replace") as fh:
        lines = iter(fh)
        for raw in lines:
            line = raw.strip()
            if not line:
                continue

            if in_defs:
                if line.startswith("$timescale"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] != "$end":
                        timescale = parts[1]
                    else:
                        nxt = next(lines, "").strip()
                        if nxt and not nxt.startswith("$end"):
                            timescale = nxt.split()[0]
                elif line.startswith("$scope"):
                    parts = line.split()
                    if len(parts) >= 3:
                        scope_stack.append(parts[2])
                elif line.startswith("$upscope"):
                    if scope_stack:
                        scope_stack.pop()
                elif line.startswith("$var"):
                    # $var reg 4 $ state [3:0] $end
                    parts = line.split()
                    if len(parts) >= 5:
                        vid = parts[3]
                        raw_name = parts[4]
                        # Strip optional trailing [msb:lsb]
                        clean_name = re.sub(r"\[.*\]$", "", raw_name)
                        full_name = ".".join(scope_stack + [clean_name]) if scope_stack else clean_name
                        id_to_names.setdefault(vid, []).append(full_name)
                        signals.setdefault(full_name, [])
                elif line.startswith("$enddefinitions"):
                    in_defs = False
                continue

            if line.startswith("#"):
                cur_time = int(line[1:])
                if cur_time > max_time:
                    max_time = cur_time
                continue

            if line.startswith("$"):
                # $dumpvars, $end, $comment, etc.
                continue

            if line[0] in ("b", "B"):
                parts = line[1:].split()
                if len(parts) == 2:
                    val = _parse_val(parts[0])
                    vid = parts[1]
                    for name in id_to_names.get(vid, ()):
                        signals[name].append((cur_time, val))
            elif line[0] in ("0", "1", "x", "X", "z", "Z"):
                val = _parse_val(line[0])
                vid = line[1:]
                for name in id_to_names.get(vid, ()):
                    signals[name].append((cur_time, val))

    # Infer clock period from clk rising edges
    clk_key = _find_signal(signals, "clk")
    clk_period = 10
    if clk_key is not None:
        rises = [t for (t, v) in signals[clk_key] if v == 1]
        if len(rises) >= 2:
            diffs = [rises[i + 1] - rises[i] for i in range(min(10, len(rises) - 1)) if rises[i + 1] > rises[i]]
            if diffs:
                clk_period = min(diffs)

    return VcdTrace(timescale=timescale, clk_period=clk_period, signals=signals, max_time=max_time)


def _find_signal(signals: dict[str, list[tuple[int, int | None]]], suffix: str) -> str | None:
    if suffix in signals:
        return suffix
    for k in signals:
        if k.endswith("." + suffix) or k == suffix:
            return k
    return None


def _build_spans(
    events: list[tuple[int, int | None]],
    max_time: int,
    clk_period: int,
) -> list[tuple[float, float, int | None]]:
    """Convert transition list into (start_cyc, end_cyc, value) intervals."""
    if not events:
        return []
    spans: list[tuple[float, float, int | None]] = []
    for idx, (t0, val) in enumerate(events):
        t1 = events[idx + 1][0] if idx + 1 < len(events) else max_time
        if t1 > t0:
            spans.append((t0 / clk_period, t1 / clk_period, val))
    return spans


def _sample_cycle_values(
    events: list[tuple[int, int | None]],
    t_start: int,
    t_end: int,
    clk_period: int,
    sample_offset: int | None = None,
) -> list[tuple[float, int | None]]:
    """Sample a signal just before each posedge (or midpoint) for stall shading."""
    if not events:
        return []
    if sample_offset is None:
        sample_offset = max(1, clk_period // 2)
    res: list[tuple[float, int | None]] = []
    ev_idx = 0
    cur_val: int | None = None
    for t in range(t_start, t_end, clk_period):
        samp_t = t + sample_offset
        while ev_idx < len(events) and events[ev_idx][0] <= samp_t:
            cur_val = events[ev_idx][1]
            ev_idx += 1
        res.append((t / clk_period, cur_val))
    return res


def _step_xy(
    events: list[tuple[int, int | None]],
    c0: float,
    c1: float,
    clk_period: int,
) -> tuple[list[float], list[float]]:
    """Build step-waveform (x, y) arrays clipped to [c0, c1] in cycles."""
    if not events:
        return [c0, c1], [0.0, 0.0]

    val_at_c0: int = 0
    t0 = c0 * clk_period
    t1 = c1 * clk_period

    xs: list[float] = []
    ys: list[float] = []
    last_v = 0
    for t, v in events:
        iv = 0 if v is None else int(v)
        if t <= t0:
            val_at_c0 = iv
            last_v = iv
        elif t <= t1:
            if not xs:
                xs.append(c0)
                ys.append(float(val_at_c0))
            cyc = t / clk_period
            xs.extend([cyc, cyc])
            ys.extend([float(last_v), float(iv)])
            last_v = iv
        else:
            break

    if not xs:
        xs = [c0, c1]
        ys = [float(val_at_c0), float(val_at_c0)]
    else:
        xs.append(c1)
        ys.append(float(last_v))
    return xs, ys


def _plot_digital_stack(
    ax: plt.Axes,
    trace: VcdTrace,
    c0: float,
    c1: float,
    title: str,
    state_spans: list[tuple[float, float, int | None]],
    sa_mode_spans: list[tuple[float, float, int | None]],
) -> None:
    p = trace.clk_period
    sigs = trace.signals

    # Top row: FSM state colored blocks
    row_defs: list[tuple[str, str, str]] = [
        ("sm_done", "sm_done", "#db2777"),
        ("sm_start", "sm_start", "#ec4899"),
        ("sa_done", "sa_done", "#059669"),
        ("sa_start", "sa_start", "#10b981"),
        ("sa_mode", "sa_mode[1:0]", "#047857"),
        ("dma_wr_ready", "dma_wr_ready", "#0f766e"),
        ("dma_wr_valid", "dma_wr_valid", "#14b8a6"),
        ("dma_rd_ready", "dma_rd_ready", "#0369a1"),
        ("dma_rd_valid", "dma_rd_valid", "#0ea5e9"),
        ("dma_rd_req_ready", "dma_rd_req_ready", "#1d4ed8"),
        ("dma_rd_req_valid", "dma_rd_req_valid", "#3b82f6"),
        ("done", "done", "#16a34a"),
        ("start", "start", "#6366f1"),
        ("rst_n", "rst_n", "#64748b"),
        ("clk", "clk", "#475569"),
    ]

    # Shade DMA backpressure stalls (valid && !ready)
    t_start = max(0, int(c0 * p))
    t_end = min(trace.max_time, int(c1 * p))
    rd_v_key = _find_signal(sigs, "dma_rd_req_valid")
    rd_r_key = _find_signal(sigs, "dma_rd_req_ready")
    wr_v_key = _find_signal(sigs, "dma_wr_valid")
    wr_r_key = _find_signal(sigs, "dma_wr_ready")

    if rd_v_key and rd_r_key:
        rv = _sample_cycle_values(sigs[rd_v_key], t_start, t_end, p)
        rr = _sample_cycle_values(sigs[rd_r_key], t_start, t_end, p)
        for (cyc, v), (_, r) in zip(rv, rr):
            if v == 1 and r == 0:
                ax.axvspan(cyc, cyc + 1.0, color="#fca5a5", alpha=0.35, lw=0)

    if wr_v_key and wr_r_key:
        wv = _sample_cycle_values(sigs[wr_v_key], t_start, t_end, p)
        wr = _sample_cycle_values(sigs[wr_r_key], t_start, t_end, p)
        for (cyc, v), (_, r) in zip(wv, wr):
            if v == 1 and r == 0:
                ax.axvspan(cyc, cyc + 1.0, color="#fdba74", alpha=0.40, lw=0)

    n_rows = len(row_defs) + 1  # +1 for u_ctrl.state bus at top
    yticks: list[float] = []
    ylabels: list[str] = []

    for row_idx, (sig_suffix, label, color) in enumerate(row_defs):
        y_base = float(row_idx)
        yticks.append(y_base + 0.35)
        ylabels.append(label)
        ax.axhline(y_base, color="#e2e8f0", linewidth=0.5, zorder=0)

        key = _find_signal(sigs, sig_suffix)
        if sig_suffix == "sa_mode":
            # Render sa_mode as labeled horizontal bus segments
            for s0, s1, sval in sa_mode_spans:
                if s1 <= c0 or s0 >= c1:
                    continue
                x0 = max(s0, c0)
                x1 = min(s1, c1)
                mname = SA_MODE_NAMES.get(sval if sval is not None else -1, str(sval))
                bg = {"MODE_QKT": "#dbeafe", "MODE_PV_LO": "#d1fae5", "MODE_PV_HI": "#a7f3d0"}.get(
                    mname, "#f1f5f9"
                )
                rect = mpatches.Rectangle(
                    (x0, y_base + 0.08),
                    x1 - x0,
                    0.62,
                    facecolor=bg,
                    edgecolor="#047857",
                    linewidth=0.8,
                )
                ax.add_patch(rect)
                if (x1 - x0) >= max(12.0, (c1 - c0) * 0.12):
                    ax.text(
                        0.5 * (x0 + x1),
                        y_base + 0.39,
                        mname.replace("MODE_", ""),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#064e3b",
                        fontweight="bold",
                    )
                elif sval in (1, 2):
                    ax.text(
                        0.5 * (x0 + x1) + 0.8,
                        y_base + 0.42,
                        mname.replace("MODE_", ""),
                        ha="left",
                        va="center",
                        fontsize=6.8,
                        color="#065f46",
                        fontweight="bold",
                    )
        elif key is not None:
            xs, ys = _step_xy(sigs[key], c0, c1, p)
            ys_scaled = [y_base + 0.08 + 0.62 * min(max(y, 0.0), 1.0) for y in ys]
            ax.plot(xs, ys_scaled, color=color, linewidth=1.2)
            ax.fill_between(xs, y_base + 0.08, ys_scaled, step="post", color=color, alpha=0.14)

    # Top row: u_ctrl.state bus
    fsm_y = float(len(row_defs))
    yticks.append(fsm_y + 0.40)
    ylabels.append("u_ctrl.state")
    for s0, s1, sval in state_spans:
        if s1 <= c0 or s0 >= c1 or sval is None:
            continue
        x0 = max(s0, c0)
        x1 = min(s1, c1)
        sname = FSM_STATE_NAMES.get(sval, f"S{sval}")
        scol = FSM_STATE_COLORS.get(sval, "#94a3b8")
        rect = mpatches.Rectangle(
            (x0, fsm_y + 0.08),
            x1 - x0,
            0.72,
            facecolor=scol,
            edgecolor="#1e293b",
            linewidth=0.7,
            alpha=0.88,
        )
        ax.add_patch(rect)
        if (x1 - x0) >= max(3.5, (c1 - c0) * 0.045):
            ax.text(
                0.5 * (x0 + x1),
                fsm_y + 0.44,
                sname,
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if sval not in (0, 1, 3) else "#0f172a",
                fontweight="bold",
            )

    ax.set_xlim(c0, c1)
    ax.set_ylim(-0.1, n_rows + 0.05)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8, family="monospace")
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", pad=6)
    ax.set_xlabel("Clock Cycle", fontsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def render_waveform_png(vcd_path: Path, out_png: Path, title_prefix: str) -> dict[str, int]:
    """Parse VCD and write a 3-panel annotated PNG waveform summary."""
    trace = parse_vcd(vcd_path)
    p = trace.clk_period
    sigs = trace.signals

    state_key = _find_signal(sigs, "state") or _find_signal(sigs, "state_dbg")
    if state_key is None:
        raise RuntimeError(f"Could not find u_ctrl.state or state_dbg in {vcd_path}")

    state_spans = _build_spans(sigs[state_key], trace.max_time, p)
    sa_mode_key = _find_signal(sigs, "sa_mode")
    sa_mode_spans = _build_spans(sigs[sa_mode_key], trace.max_time, p) if sa_mode_key else []

    # Active window (start -> done)
    start_key = _find_signal(sigs, "start")
    done_key = _find_signal(sigs, "done")
    start_cyc = 0.0
    done_cyc = trace.max_time / p
    if start_key:
        rises = [t for (t, v) in sigs[start_key] if v == 1]
        if rises:
            start_cyc = rises[0] / p
    if done_key:
        rises = [t for (t, v) in sigs[done_key] if v == 1]
        if rises:
            done_cyc = rises[0] / p
    active_cycles = max(1, round(done_cyc - start_cyc))

    # Cycle breakdown by FSM state while busy (start -> done)
    state_cycles: dict[int, float] = {}
    for s0, s1, sval in state_spans:
        if sval is None:
            continue
        ov0 = max(s0, start_cyc)
        ov1 = min(s1, done_cyc)
        if ov1 > ov0:
            state_cycles[sval] = state_cycles.get(sval, 0.0) + (ov1 - ov0)

    # Count DMA stall cycles
    rd_stalls = 0
    wr_stalls = 0
    rd_v_key = _find_signal(sigs, "dma_rd_req_valid")
    rd_r_key = _find_signal(sigs, "dma_rd_req_ready")
    wr_v_key = _find_signal(sigs, "dma_wr_valid")
    wr_r_key = _find_signal(sigs, "dma_wr_ready")
    if rd_v_key and rd_r_key:
        rv = _sample_cycle_values(sigs[rd_v_key], 0, trace.max_time, p)
        rr = _sample_cycle_values(sigs[rd_r_key], 0, trace.max_time, p)
        rd_stalls = sum(1 for (_, v), (_, r) in zip(rv, rr) if v == 1 and r == 0)
    if wr_v_key and wr_r_key:
        wv = _sample_cycle_values(sigs[wr_v_key], 0, trace.max_time, p)
        wr = _sample_cycle_values(sigs[wr_r_key], 0, trace.max_time, p)
        wr_stalls = sum(1 for (_, v), (_, r) in zip(wv, wr) if v == 1 and r == 0)

    # Pick Zoom Window 1: KV Load / QKT -> REQ_QK -> SOFTMAX -> PV
    qkt_spans = [(s0, s1) for (s0, s1, sv) in state_spans if sv == 5]
    if qkt_spans:
        q0, q1 = qkt_spans[0]
        if (q1 - q0) <= 75.0:
            z1_start = max(0.0, q0 - 25.0)
            z1_end = min(trace.max_time / p, q1 + 60.0)
        else:
            z1_start = max(0.0, q1 - 50.0)
            z1_end = min(trace.max_time / p, q1 + 115.0)
    else:
        z1_start = start_cyc
        z1_end = min(trace.max_time / p, start_cyc + 120.0)

    # Pick Zoom Window 2: REQUANT_OUT -> STORE_O -> DONE
    req_out_spans = [(s0, s1) for (s0, s1, sv) in state_spans if sv == 12]
    store_spans = [(s0, s1) for (s0, s1, sv) in state_spans if sv == 13]
    if req_out_spans:
        z2_start = max(0.0, req_out_spans[-1][0] - 10.0)
        z2_end = min(trace.max_time / p, (store_spans[-1][1] if store_spans else done_cyc) + 6.0)
        if z2_end - z2_start > 110.0:
            z2_start = max(z2_start, done_cyc - 95.0)
    else:
        z2_start = max(0.0, done_cyc - 60.0)
        z2_end = trace.max_time / p

    fig = plt.figure(figsize=(15.5, 12.2), dpi=170)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 2.35, 2.15], hspace=0.38)

    # Panel 1: Full timeline overview
    ax0 = fig.add_subplot(gs[0])
    total_cycs = trace.max_time / p
    for s0, s1, sval in state_spans:
        if sval is None:
            continue
        scol = FSM_STATE_COLORS.get(sval, "#94a3b8")
        rect = mpatches.Rectangle(
            (s0, 0.55),
            s1 - s0,
            0.35,
            facecolor=scol,
            edgecolor="none",
        )
        ax0.add_patch(rect)
        if (s1 - s0) >= total_cycs * 0.045:
            ax0.text(
                0.5 * (s0 + s1),
                0.725,
                FSM_STATE_NAMES.get(sval, str(sval)),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if sval not in (0, 1, 3) else "#0f172a",
                fontweight="bold",
            )

    # Highlight zoom windows on overview
    ax0.axvspan(z1_start, z1_end, color="#2563eb", alpha=0.14)
    ax0.text(0.5 * (z1_start + z1_end), 0.94, "Zoom B", ha="center", va="bottom", fontsize=7.5, color="#1d4ed8", fontweight="bold")
    ax0.axvspan(z2_start, z2_end, color="#0d9488", alpha=0.14)
    ax0.text(0.5 * (z2_start + z2_end), 0.94, "Zoom C", ha="center", va="bottom", fontsize=7.5, color="#0f766e", fontweight="bold")

    # Compact activity strips in Panel 1
    strip_defs = [
        ("dma_rd_req_valid", 0.36, "#3b82f6", "DMA Rd Req"),
        ("dma_wr_valid", 0.22, "#0d9488", "DMA Wr"),
        ("done", 0.08, "#16a34a", "done"),
    ]
    for sname, yb, scol, lbl in strip_defs:
        key = _find_signal(sigs, sname)
        if key:
            for s0, s1, sv in _build_spans(sigs[key], trace.max_time, p):
                if sv == 1:
                    ax0.add_patch(mpatches.Rectangle((s0, yb), max(s1 - s0, total_cycs * 0.002), 0.10, facecolor=scol, edgecolor="none"))
        ax0.text(-total_cycs * 0.005, yb + 0.05, lbl, ha="right", va="center", fontsize=7.5, family="monospace")

    ax0.text(-total_cycs * 0.005, 0.725, "u_ctrl.state", ha="right", va="center", fontsize=8, family="monospace", fontweight="bold")
    ax0.set_xlim(0, total_cycs)
    ax0.set_ylim(0.0, 1.05)
    ax0.set_yticks([])
    ax0.set_xlabel("Clock Cycle", fontsize=8.5)
    ax0.set_title(
        f"{title_prefix}  |  Active Cycles: {active_cycles:,}  |  "
        f"DMA Stalls: {rd_stalls} rd_req, {wr_stalls} wr  |  VCD: {vcd_path.name}",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=26,
    )
    ax0.grid(axis="x", linestyle=":", alpha=0.45, color="#94a3b8")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.spines["left"].set_visible(False)

    # Legend with cycle breakdown for top active states (placed cleanly below title)
    top_states = sorted(state_cycles.items(), key=lambda kv: -kv[1])[:7]
    legend_handles = [
        mpatches.Patch(
            color=FSM_STATE_COLORS.get(st, "#94a3b8"),
            label=f"{FSM_STATE_NAMES.get(st, str(st))}: {round(cycs)} cyc ({100.0 * cycs / active_cycles:.1f}%)",
        )
        for st, cycs in top_states
    ]
    ax0.legend(
        handles=legend_handles,
        loc="lower left",
        ncol=len(legend_handles),
        fontsize=7.3,
        framealpha=0.92,
        bbox_to_anchor=(0.0, 1.02),
        handlelength=1.1,
        columnspacing=0.85,
    )

    # Panel 2: Tile compute + Read-DMA backpressure zoom
    ax1 = fig.add_subplot(gs[1])
    _plot_digital_stack(
        ax1,
        trace,
        z1_start,
        z1_end,
        f"Panel B (Zoom {int(z1_start)}..{int(z1_end)} cyc): KV Load -> Systolic QK^T -> Requant QK -> Online Softmax -> Systolic PV "
        "(Red shading = DMA read stall)",
        state_spans,
        sa_mode_spans,
    )

    # Panel 3: Output requant + Write-DMA backpressure + done zoom
    ax2 = fig.add_subplot(gs[2])
    _plot_digital_stack(
        ax2,
        trace,
        z2_start,
        z2_end,
        f"Panel C (Zoom {int(z2_start)}..{int(z2_end)} cyc): Final Requant -> DMA Output Store -> DONE "
        "(Orange shading = DMA write stall)",
        state_spans,
        sa_mode_spans,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    return {
        "active_cycles": active_cycles,
        "rd_stalls": rd_stalls,
        "wr_stalls": wr_stalls,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render EdgeDecode VCD waveform summaries to PNG.")
    parser.add_argument(
        "--decode-vcd",
        type=Path,
        default=Path("demo/out/demo_decode.vcd"),
        help="Input VCD for decode_step.",
    )
    parser.add_argument(
        "--prefill-vcd",
        type=Path,
        default=Path("demo/out/demo_prefill.vcd"),
        help="Input VCD for prefill_causal.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("demo"),
        help="Directory to write waveform_decode.png and waveform_prefill.png.",
    )
    args = parser.parse_args()

    jobs = [
        (args.decode_vcd, args.out_dir / "waveform_decode.png", "EdgeDecode Demo Waveform: decode_step (Tq=1, Tk=32, Causal)"),
        (args.prefill_vcd, args.out_dir / "waveform_prefill.png", "EdgeDecode Demo Waveform: prefill_causal (Tq=16, Tk=16, Causal)"),
    ]

    for vcd_path, png_path, title in jobs:
        if not vcd_path.exists():
            print(f"ERROR: Missing VCD file: {vcd_path}", file=sys.stderr)
            return 1
        stats = render_waveform_png(vcd_path, png_path, title)
        print(
            f"Rendered {png_path} "
            f"(active_cycles={stats['active_cycles']}, rd_stalls={stats['rd_stalls']}, wr_stalls={stats['wr_stalls']})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
