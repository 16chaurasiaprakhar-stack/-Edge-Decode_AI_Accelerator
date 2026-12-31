"""Configuration dataclasses and fixed-point/quantization constants for EdgeDecode."""

from __future__ import annotations

from dataclasses import dataclass, field


# Standard signed/unsigned integer bounds for INT8/INT16/INT32 kernels
INT8_MIN: int = -128
INT8_MAX: int = 127
UINT8_MIN: int = 0
UINT8_MAX: int = 255
INT16_MIN: int = -(1 << 15)
INT16_MAX: int = (1 << 15) - 1
INT32_MIN: int = -(1 << 31)
INT32_MAX: int = (1 << 31) - 1

# Benchmark context lengths for traffic and energy modeling
DEFAULT_CONTEXT_LENGTHS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class QuantFixedPointSpec:
    """Verified Phase 1 quantization and fixed-point arithmetic specification."""

    weight_bits: int = 8
    act_bits: int = 8
    acc_bits: int = 32
    q_min: int = INT8_MIN
    q_max: int = INT8_MAX

    # Online Softmax exp(delta) LUT specification (delta <= 0)
    exp_lut_entries: int = 256
    exp_lut_input_frac_bits: int = 5
    exp_lut_output_bits: int = 16
    exp_lut_output_frac_bits: int = 15
    exp_lut_min_delta: float = -8.0

    # Dyadic requantization M = M0 * 2^(-n)
    dyadic_m0_bits: int = 31
    dyadic_shift_bits: int = 6
    softmax_acc_bits: int = 32
    round_mode: str = "round_half_even"


@dataclass(frozen=True)
class EnergyPlaceholders:
    """Horowitz (ISSCC 2014, 45 nm CMOS @ 0.9 V) energy constants in pJ."""

    mac_int8_pj: float = 0.23
    mac_fp16_pj: float = 1.50
    sram_read_pj_per_byte: float = 1.25
    dram_read_pj_per_byte: float = 160.0


@dataclass
class EdgeDecodeConfig:
    """Top-level configuration for the EdgeDecode tiny causal Transformer & accelerator."""

    # Model architecture dimensions
    vocab_size: int = 256
    d_model: int = 64
    n_heads: int = 2
    head_dim: int = 32
    n_layers: int = 2
    d_ff: int = 128
    max_seq_len: int = 128

    # Hardware tiling and systolic array dimensions
    tile_bc: int = 8
    tile_br: int = 64
    array_size: int = 8
    sram_bytes: int = 65536

    # Numerical & initialization settings
    norm_eps: float = 1e-6
    tie_weights: bool = False
    seed: int = 42

    # Sub-specs
    quant: QuantFixedPointSpec = field(default_factory=QuantFixedPointSpec)
    energy: EnergyPlaceholders = field(default_factory=EnergyPlaceholders)

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0 or self.n_heads <= 0 or self.head_dim <= 0:
            raise ValueError("d_model, n_heads, and head_dim must be positive")
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError(
                f"d_model ({self.d_model}) must equal n_heads * head_dim "
                f"({self.n_heads} * {self.head_dim})"
            )
        if self.n_layers <= 0 or self.d_ff <= 0 or self.max_seq_len <= 0:
            raise ValueError("n_layers, d_ff, and max_seq_len must be positive")
        if self.tile_bc <= 0 or self.tile_br <= 0 or self.array_size <= 0:
            raise ValueError("tile_bc, tile_br, and array_size must be positive")
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be positive, got {self.norm_eps}")


DEFAULT_CONFIG = EdgeDecodeConfig()
