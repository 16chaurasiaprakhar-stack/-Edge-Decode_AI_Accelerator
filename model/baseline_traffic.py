"""Off-chip DRAM vs on-chip SRAM byte-traffic, arithmetic intensity, and energy model.

Implements the Phase 1 mathematical cost model (docs/phase1_math_research.md)
comparing three attention execution schemes across context lengths
T in [16, 32, 64, 128, 256, 512, 1024] for both decode and prefill:

1. ``naive_fp16``: Un-tiled FP16 attention materializing S and P in DRAM.
2. ``naive_int8``: Un-tiled INT8 attention spilling native-precision quantized
   S (int8, 1 B) and P (uint8, 1 B) in DRAM (apples-to-apples with ``naive_fp16``).
3. ``edgedecode_tiled_int8``: Tiled INT8 online-Softmax attention using outer
   query block B_r (64 for prefill, 1 for decode) and inner K/V tile B_c (8),
   keeping high-precision S (int32) and P (UQ1.15) strictly on-chip in SRAM/registers
   (zero S/P off-chip DRAM traffic).

Energy constants follow Horowitz (ISSCC 2014, 45 nm CMOS @ 0.9 V):
- INT8 MAC (0.20 pJ mult + 0.03 pJ add) = 0.23 pJ
- FP16 MAC (1.10 pJ fmult + 0.40 pJ fadd) = 1.50 pJ
- On-chip SRAM (5.0 pJ / 32-bit word) = 1.25 pJ/byte
- Off-chip DRAM with I/O (20 pJ/bit * 8) = 160.0 pJ/byte

Note: Horowitz 45 nm constants are an old generic academic reference used for
relative DRAM/SRAM/MAC comparisons only, not calibrated to a target process node.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal, Sequence

from model.config import (
    DEFAULT_CONFIG,
    DEFAULT_CONTEXT_LENGTHS,
    EdgeDecodeConfig,
    EnergyPlaceholders,
)

ModeType = Literal["decode", "prefill"]
SchemeType = Literal["naive_fp16", "naive_int8", "edgedecode_tiled_int8"]

ALL_MODES: tuple[ModeType, ...] = ("decode", "prefill")
ALL_SCHEMES: tuple[SchemeType, ...] = (
    "naive_fp16",
    "naive_int8",
    "edgedecode_tiled_int8",
)


@dataclass(frozen=True)
class HorowitzEnergySpec:
    """Verified Horowitz (ISSCC 2014, 45 nm) energy constants in pJ."""

    mac_int8_pj: float = DEFAULT_CONFIG.energy.mac_int8_pj
    mac_fp16_pj: float = DEFAULT_CONFIG.energy.mac_fp16_pj
    sram_pj_per_byte: float = DEFAULT_CONFIG.energy.sram_read_pj_per_byte
    dram_pj_per_byte: float = DEFAULT_CONFIG.energy.dram_read_pj_per_byte


HOROWITZ_45NM_ENERGY = HorowitzEnergySpec()


@dataclass(frozen=True)
class TrafficMetrics:
    """Exact per-layer attention traffic, compute, arithmetic intensity, and energy."""

    mode: ModeType
    scheme: SchemeType
    context_len: int
    n_heads: int
    head_dim: int
    d_model: int
    tile_br: int
    tile_bc: int
    dram_bytes_total: int
    dram_bytes_per_token: float
    sram_bytes_total: int
    sram_bytes_per_token: float
    macs_total: int
    ops_total: int
    ops_per_token: float
    arithmetic_intensity: float
    mac_energy_pj: float
    sram_energy_pj: float
    dram_energy_pj: float
    total_energy_pj: float
    energy_per_token_pj: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def compute_sram_working_set_bytes(
    config: EdgeDecodeConfig = DEFAULT_CONFIG,
    is_decode: bool = True,
) -> int:
    """Compute per-head on-chip SRAM working set in bytes for EdgeDecode tiled INT8.

    Buffers per head:
    - Q tile: B_r * d_k * 1 B
    - K, V tiles: 2 * B_c * d_k * 1 B
    - S_fp tile (int32): 4 * B_r * B_c B
    - P_fp tile (uint16 UQ1.15): 2 * B_r * B_c B
    - running max m & sum l_acc (int32 each): 8 * B_r B
    - O_acc (64-bit / int40 storage): 8 * B_r * d_k B
    """
    b_r = 1 if is_decode else config.tile_br
    b_c = config.tile_bc
    d_k = config.head_dim
    return (
        b_r * d_k
        + 2 * b_c * d_k
        + 4 * b_r * b_c
        + 2 * b_r * b_c
        + 8 * b_r
        + 8 * b_r * d_k
    )


def _scheme_byte_widths(scheme: SchemeType) -> tuple[int, int, int, bool]:
    """Return (b_w, b_S, b_P, is_fp16) for a given execution scheme.

    - naive_fp16: b_w=2, b_S=2 (FP16), b_P=2 (FP16) in DRAM
    - naive_int8: b_w=1, b_S=1 (int8), b_P=1 (uint8) native-precision spill in DRAM
    - edgedecode_tiled_int8: b_w=1, b_S=4 (int32), b_P=2 (UQ1.15) kept on-chip only
    """
    if scheme == "naive_fp16":
        return 2, 2, 2, True
    if scheme == "naive_int8":
        return 1, 1, 1, False
    if scheme == "edgedecode_tiled_int8":
        return 1, 4, 2, False
    raise ValueError(f"Unsupported scheme: {scheme!r}")


def _resolve_energy_constants(
    config: EdgeDecodeConfig,
    energy: HorowitzEnergySpec | EnergyPlaceholders | None,
) -> tuple[float, float, float, float]:
    """Return (mac_int8_pj, mac_fp16_pj, sram_pj_per_byte, dram_pj_per_byte)."""
    src = config.energy if energy is None else energy
    sram_pj = getattr(src, "sram_pj_per_byte", getattr(src, "sram_read_pj_per_byte"))
    dram_pj = getattr(src, "dram_pj_per_byte", getattr(src, "dram_read_pj_per_byte"))
    return float(src.mac_int8_pj), float(src.mac_fp16_pj), float(sram_pj), float(dram_pj)


def compute_attention_traffic(
    mode: ModeType,
    scheme: SchemeType,
    context_len: int,
    config: EdgeDecodeConfig = DEFAULT_CONFIG,
    energy: HorowitzEnergySpec | EnergyPlaceholders | None = None,
) -> TrafficMetrics:
    """Compute exact per-layer attention traffic, AI, and energy for (mode, scheme, T)."""
    if context_len <= 0:
        raise ValueError(f"context_len must be positive, got {context_len}")
    if mode not in ALL_MODES:
        raise ValueError(f"mode must be one of {ALL_MODES}, got {mode!r}")

    t = int(context_len)
    h = config.n_heads
    d_k = config.head_dim
    d_model = config.d_model
    b_r = config.tile_br
    b_c = config.tile_bc
    b_w, b_s, b_p, is_fp16 = _scheme_byte_widths(scheme)

    if mode == "decode":
        tokens = 1
        # Q read + O write (2*D*b_w) + K,V read (2*T*D*b_w)
        qkv_dram = 2 * d_model * b_w * (1 + t)
        if scheme == "edgedecode_tiled_int8":
            dram_bytes = qkv_dram
            # S_fp & P_fp remain on-chip in SRAM/registers; K,V streamed via SRAM
            sram_bytes = 2 * d_model * t * b_w + 2 * h * t * (b_s + b_p)
        else:
            # Un-tiled: S (write+read) and P (write+read) hit off-chip DRAM
            dram_bytes = qkv_dram + 2 * h * t * (b_s + b_p)
            sram_bytes = qkv_dram
        macs = 2 * t * d_model
    else:
        tokens = t
        if scheme == "edgedecode_tiled_int8":
            n_q_tiles = math.ceil(t / b_r)
            # Q read once + O written once + K,V streamed ceil(T/B_r) times
            dram_bytes = 2 * t * d_model * b_w * (1 + n_q_tiles)
            sram_bytes = dram_bytes + 2 * h * t * t * (b_s + b_p)
        else:
            # Un-tiled: Q,K,V read once + O written once + S,P materialized in DRAM
            qkv_dram = 4 * t * d_model * b_w
            dram_bytes = qkv_dram + 2 * h * t * t * (b_s + b_p)
            sram_bytes = qkv_dram
        macs = 2 * t * t * d_model

    ops = 2 * macs
    dram_per_tok = dram_bytes / float(tokens)
    sram_per_tok = sram_bytes / float(tokens)
    ops_per_tok = ops / float(tokens)
    ai = ops / float(dram_bytes)

    mac_int8_pj, mac_fp16_pj, sram_pj, dram_pj = _resolve_energy_constants(config, energy)
    e_mac_unit = mac_fp16_pj if is_fp16 else mac_int8_pj
    mac_energy = macs * e_mac_unit
    sram_energy = sram_bytes * sram_pj
    dram_energy = dram_bytes * dram_pj
    total_energy = mac_energy + sram_energy + dram_energy

    return TrafficMetrics(
        mode=mode,
        scheme=scheme,
        context_len=t,
        n_heads=h,
        head_dim=d_k,
        d_model=d_model,
        tile_br=b_r,
        tile_bc=b_c,
        dram_bytes_total=dram_bytes,
        dram_bytes_per_token=dram_per_tok,
        sram_bytes_total=sram_bytes,
        sram_bytes_per_token=sram_per_tok,
        macs_total=macs,
        ops_total=ops,
        ops_per_token=ops_per_tok,
        arithmetic_intensity=ai,
        mac_energy_pj=mac_energy,
        sram_energy_pj=sram_energy,
        dram_energy_pj=dram_energy,
        total_energy_pj=total_energy,
        energy_per_token_pj=total_energy / float(tokens),
    )


def sweep_context_lengths(
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    config: EdgeDecodeConfig = DEFAULT_CONFIG,
    energy: HorowitzEnergySpec | EnergyPlaceholders | None = None,
) -> list[TrafficMetrics]:
    """Evaluate all (mode, scheme) combinations across the requested context lengths."""
    results: list[TrafficMetrics] = []
    for mode in ALL_MODES:
        for t in context_lengths:
            for scheme in ALL_SCHEMES:
                results.append(
                    compute_attention_traffic(
                        mode=mode,
                        scheme=scheme,
                        context_len=t,
                        config=config,
                        energy=energy,
                    )
                )
    return results


def format_traffic_table(
    metrics: Sequence[TrafficMetrics],
    config: EdgeDecodeConfig = DEFAULT_CONFIG,
) -> str:
    """Format sweep results into readable per-mode comparison tables."""
    lines: list[str] = []
    ws_decode = compute_sram_working_set_bytes(config, is_decode=True)
    ws_prefill = compute_sram_working_set_bytes(config, is_decode=False)
    lines.append(
        "EdgeDecode Phase 1 Attention Traffic & Horowitz 45nm Energy Summary "
        f"(D={config.d_model}, H={config.n_heads}, d_k={config.head_dim}, "
        f"Br={config.tile_br}, Bc={config.tile_bc})"
    )
    lines.append(
        f"On-chip SRAM working set per head: decode(Br=1)={ws_decode} B, "
        f"prefill(Br={config.tile_br})={ws_prefill} B (budget={config.sram_bytes} B)"
    )
    lines.append(
        "Energy model: Horowitz ISSCC 2014 45nm academic reference "
        "(relative DRAM/SRAM/MAC comparison only, not calibrated to a target silicon node)"
    )

    by_mode: dict[ModeType, list[TrafficMetrics]] = {"decode": [], "prefill": []}
    for row in metrics:
        by_mode[row.mode].append(row)

    header = (
        f"{'T':>5} | {'Scheme':<21} | {'DRAM B/tok':>11} | {'SRAM B/tok':>11} | "
        f"{'AI (OP/B)':>9} | {'E_MAC (nJ)':>10} | {'E_SRAM (nJ)':>11} | "
        f"{'E_DRAM (nJ)':>11} | {'E_tot/tok (nJ)':>14}"
    )
    sep = "-" * len(header)

    for mode in ALL_MODES:
        rows = by_mode[mode]
        if not rows:
            continue
        lines.append("")
        lines.append(f"=== {mode.upper()} (per layer, {config.n_heads} heads) ===")
        lines.append(header)
        lines.append(sep)
        for r in rows:
            tokens = 1 if mode == "decode" else r.context_len
            lines.append(
                f"{r.context_len:>5} | {r.scheme:<21} | "
                f"{r.dram_bytes_per_token:>11.1f} | {r.sram_bytes_per_token:>11.1f} | "
                f"{r.arithmetic_intensity:>9.4f} | "
                f"{r.mac_energy_pj / 1e3:>10.3f} | {r.sram_energy_pj / 1e3:>11.3f} | "
                f"{r.dram_energy_pj / 1e3:>11.3f} | {r.energy_per_token_pj / 1e3:>14.3f}"
            )

        # Print EdgeDecode vs Naive FP16 savings at largest T
        max_t = max(r.context_len for r in rows)
        fp16_row = next(r for r in rows if r.context_len == max_t and r.scheme == "naive_fp16")
        ed_row = next(r for r in rows if r.context_len == max_t and r.scheme == "edgedecode_tiled_int8")
        dram_reduction = fp16_row.dram_bytes_per_token / ed_row.dram_bytes_per_token
        energy_reduction = fp16_row.energy_per_token_pj / ed_row.energy_per_token_pj
        lines.append(
            f"At T={max_t} ({mode}): EdgeDecode vs Naive FP16 -> "
            f"{dram_reduction:.2f}x lower DRAM B/tok, "
            f"{ed_row.arithmetic_intensity / fp16_row.arithmetic_intensity:.2f}x higher AI, "
            f"{energy_reduction:.2f}x lower total energy/tok"
        )

    return "\n".join(lines)


def main() -> None:
    """Run the default context-length sweep and print formatted summary tables."""
    metrics = sweep_context_lengths()
    print(format_traffic_table(metrics))


if __name__ == "__main__":
    main()
