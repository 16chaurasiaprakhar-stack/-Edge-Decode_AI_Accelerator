"""Synchronize and verify the 256-entry UQ1.15 exp_lut in rtl/softmax_unit.sv against model/vectors/exp_lut.hex."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HEX_PATH = REPO_ROOT / "model" / "vectors" / "exp_lut.hex"
DEFAULT_SV_PATH = REPO_ROOT / "rtl" / "softmax_unit.sv"

_CASE_BLOCK_RE = re.compile(
    r"(function automatic logic \[EXP_OUT_BITS-1:0\] exp_lut_lookup\([\s\S]*?case \(idx\)\r?\n)"
    r"([\s\S]*?)"
    r"(\r?\n\s*default:\s*exp_lut_lookup = 16'h0000;)",
    re.MULTILINE,
)
_ENTRY_RE = re.compile(r"8'd(\d+)\s*:\s*exp_lut_lookup\s*=\s*16'h([0-9A-Fa-f]{4})\s*;")


def load_exp_lut_hex(hex_path: Path = DEFAULT_HEX_PATH) -> list[int]:
    """Load 256 unsigned 16-bit integer entries from exp_lut.hex."""
    lines = [ln.strip() for ln in hex_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 256:
        raise ValueError(f"Expected 256 entries in {hex_path}, got {len(lines)}")
    return [int(ln, 16) for ln in lines]


def extract_sv_exp_lut(sv_path: Path = DEFAULT_SV_PATH) -> dict[int, int]:
    """Extract the {index: value} mapping from exp_lut_lookup in rtl/softmax_unit.sv."""
    text = sv_path.read_text(encoding="utf-8")
    match = _CASE_BLOCK_RE.search(text)
    if not match:
        raise ValueError(f"Could not locate exp_lut_lookup case block in {sv_path}")
    body = match.group(2)
    entries: dict[int, int] = {}
    for idx_str, val_str in _ENTRY_RE.findall(body):
        idx = int(idx_str, 10)
        if idx in entries:
            raise ValueError(f"Duplicate LUT index {idx} in {sv_path}")
        entries[idx] = int(val_str, 16)
    return entries


def check_exp_lut_sync(
    hex_path: Path = DEFAULT_HEX_PATH,
    sv_path: Path = DEFAULT_SV_PATH,
) -> list[tuple[int, int | None, int]]:
    """Return list of (idx, sv_val, hex_val) mismatches between RTL and exp_lut.hex."""
    expected = load_exp_lut_hex(hex_path)
    actual = extract_sv_exp_lut(sv_path)
    mismatches: list[tuple[int, int | None, int]] = []
    for idx, exp_val in enumerate(expected):
        got_val = actual.get(idx)
        if got_val != exp_val:
            mismatches.append((idx, got_val, exp_val))
    return mismatches


def update_sv_exp_lut(
    hex_path: Path = DEFAULT_HEX_PATH,
    sv_path: Path = DEFAULT_SV_PATH,
) -> bool:
    """Regenerate the exp_lut_lookup case table in rtl/softmax_unit.sv; return True if changed."""
    expected = load_exp_lut_hex(hex_path)
    text = sv_path.read_text(encoding="utf-8")
    match = _CASE_BLOCK_RE.search(text)
    if not match:
        raise ValueError(f"Could not locate exp_lut_lookup case block in {sv_path}")

    new_cases = "\n".join(
        f"                8'd{idx}: exp_lut_lookup = 16'h{val:04X};"
        for idx, val in enumerate(expected)
    )
    updated = text[: match.start(2)] + new_cases + text[match.end(2) :]
    if updated == text:
        return False
    sv_path.write_text(updated, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or update softmax_unit exp_lut ROM.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify 256/256 LUT parity (default).")
    mode.add_argument("--update", action="store_true", help="Regenerate case ROM in place.")
    parser.add_argument("--hex", type=Path, default=DEFAULT_HEX_PATH, help="Path to exp_lut.hex.")
    parser.add_argument("--sv", type=Path, default=DEFAULT_SV_PATH, help="Path to softmax_unit.sv.")
    args = parser.parse_args(argv)

    if args.update:
        changed = update_sv_exp_lut(args.hex, args.sv)
        mismatches = check_exp_lut_sync(args.hex, args.sv)
        if mismatches:
            print(f"ERROR: exp_lut update failed with {len(mismatches)} mismatches", file=sys.stderr)
            return 1
        state = "updated" if changed else "already up to date"
        print(f"exp_lut sync {state}: 256/256 entries match {args.hex}")
        return 0

    mismatches = check_exp_lut_sync(args.hex, args.sv)
    if mismatches:
        for idx, got_val, exp_val in mismatches[:10]:
            got_str = "MISSING" if got_val is None else f"0x{got_val:04X}"
            print(
                f"MISMATCH idx={idx}: rtl={got_str} hex=0x{exp_val:04X}",
                file=sys.stderr,
            )
        print(f"ERROR: {len(mismatches)}/256 exp_lut mismatches found", file=sys.stderr)
        return 1

    print(f"exp_lut sync OK: 256/256 entries match {args.hex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
