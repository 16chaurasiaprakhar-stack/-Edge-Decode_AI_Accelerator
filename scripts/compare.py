"""Compare RTL-dumped .hex vectors against Phase 1/4 golden .hex files.

Supports two's-complement signed and unsigned 8/16/32/40/64-bit Verilog hex
dumps (handling // and # comments, @address markers, and rejecting X/Z tokens).
Usable both as an importable Python module and as a CLI tool.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np

SUPPORTED_BIT_WIDTHS: tuple[int, ...] = (8, 16, 32, 40, 64)


@dataclass(frozen=True)
class MismatchEntry:
    """Single element mismatch between RTL and golden hex dumps."""

    index: int
    rtl_val: int
    golden_val: int
    rtl_hex: str
    golden_hex: str


@dataclass(frozen=True)
class CompareResult:
    """Structured result returned by `compare_hex_files`."""

    passed: bool
    rtl_path: str
    golden_path: str
    bit_width: int
    signed: bool
    rtl_count: int
    golden_count: int
    mismatches: int
    first_mismatches: list[MismatchEntry]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_hex_file(
    path: Path | str,
    bit_width: int = 8,
    signed: bool = True,
) -> np.ndarray:
    """Parse a hex file into a 1D int64 NumPy array, rejecting X/Z unknowns."""
    if bit_width not in SUPPORTED_BIT_WIDTHS:
        raise ValueError(
            f"Unsupported bit_width={bit_width}; expected one of {SUPPORTED_BIT_WIDTHS}"
        )

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Hex file not found: {file_path}")

    sign_bit = 1 << (bit_width - 1)
    modulus = 1 << bit_width
    mask = modulus - 1

    values: list[int] = []
    for line_no, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        clean = raw_line.split("//", 1)[0].split("#", 1)[0].strip()
        if not clean:
            continue
        for tok in clean.split():
            if tok.startswith("@"):
                # Optional $writememh address marker; skip token
                continue
            lower_tok = tok.lower()
            if "x" in lower_tok or "z" in lower_tok:
                raise ValueError(
                    f"{file_path}:{line_no}: unknown X/Z logic value in hex token {tok!r}"
                )
            val = int(tok, 16) & mask
            if signed and val >= sign_bit:
                val -= modulus
            values.append(val)

    return np.asarray(values, dtype=np.int64)


def compare_hex_files(
    rtl_path: Path | str,
    golden_path: Path | str,
    bit_width: int = 8,
    signed: bool = True,
    max_report: int = 10,
) -> CompareResult:
    """Compare an RTL-dumped hex file element-by-element against a golden hex file."""
    rtl_p = Path(rtl_path)
    gold_p = Path(golden_path)
    n_hex = bit_width // 4
    mask = (1 << bit_width) - 1

    try:
        rtl_arr = parse_hex_file(rtl_p, bit_width=bit_width, signed=signed)
        gold_arr = parse_hex_file(gold_p, bit_width=bit_width, signed=signed)
    except (FileNotFoundError, ValueError) as exc:
        return CompareResult(
            passed=False,
            rtl_path=str(rtl_p),
            golden_path=str(gold_p),
            bit_width=bit_width,
            signed=signed,
            rtl_count=0,
            golden_count=0,
            mismatches=0,
            first_mismatches=[],
            error=str(exc),
        )

    if rtl_arr.size != gold_arr.size:
        return CompareResult(
            passed=False,
            rtl_path=str(rtl_p),
            golden_path=str(gold_p),
            bit_width=bit_width,
            signed=signed,
            rtl_count=int(rtl_arr.size),
            golden_count=int(gold_arr.size),
            mismatches=abs(int(rtl_arr.size) - int(gold_arr.size)),
            first_mismatches=[],
            error=(
                f"Element count mismatch: rtl has {rtl_arr.size}, "
                f"golden has {gold_arr.size}"
            ),
        )

    diff_idx = np.flatnonzero(rtl_arr != gold_arr)
    n_mis = int(diff_idx.size)
    first_entries: list[MismatchEntry] = []
    for idx in diff_idx[: max(0, int(max_report))]:
        r_v = int(rtl_arr[idx])
        g_v = int(gold_arr[idx])
        first_entries.append(
            MismatchEntry(
                index=int(idx),
                rtl_val=r_v,
                golden_val=g_v,
                rtl_hex=f"0x{r_v & mask:0{n_hex}X}",
                golden_hex=f"0x{g_v & mask:0{n_hex}X}",
            )
        )

    return CompareResult(
        passed=(n_mis == 0),
        rtl_path=str(rtl_p),
        golden_path=str(gold_p),
        bit_width=bit_width,
        signed=signed,
        rtl_count=int(rtl_arr.size),
        golden_count=int(gold_arr.size),
        mismatches=n_mis,
        first_mismatches=first_entries,
        error=None,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare RTL output .hex file against golden .hex file."
    )
    parser.add_argument("rtl_hex", type=Path, help="Path to RTL-dumped .hex file")
    parser.add_argument("golden_hex", type=Path, help="Path to golden .hex file")
    parser.add_argument(
        "--bits",
        type=int,
        default=8,
        choices=SUPPORTED_BIT_WIDTHS,
        help="Element bit width (default: 8)",
    )
    parser.add_argument(
        "--unsigned",
        action="store_true",
        help="Interpret hex values as unsigned (default: signed two's complement)",
    )
    parser.add_argument(
        "--max-report",
        type=int,
        default=10,
        help="Maximum mismatch rows to print (default: 10)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output on pass",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    res = compare_hex_files(
        rtl_path=args.rtl_hex,
        golden_path=args.golden_hex,
        bit_width=args.bits,
        signed=not args.unsigned,
        max_report=args.max_report,
    )
    if res.passed:
        if not args.quiet:
            print(
                f"PASS: {res.rtl_path} == {res.golden_path} "
                f"({res.rtl_count} x {res.bit_width}b {'signed' if res.signed else 'unsigned'}, 0 mismatches)"
            )
        return 0

    if res.error is not None:
        print(f"ERROR: {res.error}", file=sys.stderr)
        return 2

    print(
        f"FAIL: {res.rtl_path} != {res.golden_path} "
        f"({res.mismatches}/{res.golden_count} mismatches)",
        file=sys.stderr,
    )
    for entry in res.first_mismatches:
        print(
            f"  idx={entry.index}: rtl={entry.rtl_val} ({entry.rtl_hex}) "
            f"!= golden={entry.golden_val} ({entry.golden_hex})",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
