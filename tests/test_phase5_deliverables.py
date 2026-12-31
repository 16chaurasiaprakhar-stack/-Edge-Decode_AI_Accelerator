"""Phase 5 verification tests for traffic CSV, plots, synthesis report, and packaging docs."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.baseline_traffic import sweep_context_lengths


def test_bytes_per_token_csv_matches_baseline_traffic() -> None:
    """Verify results/bytes_per_token.csv matches model/baseline_traffic.py across all 42 rows."""
    csv_path = ROOT / "results" / "bytes_per_token.csv"
    assert csv_path.is_file(), f"Missing {csv_path}"

    metrics = sweep_context_lengths()
    assert len(metrics) == 42
    by_key = {(m.mode, m.context_len, m.scheme): m for m in metrics}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 42
    seen_keys: set[tuple[str, int, str]] = set()
    for row in rows:
        key = (row["mode"], int(row["context_len"]), row["scheme"])
        seen_keys.add(key)
        m = by_key[key]
        fp16 = by_key[(m.mode, m.context_len, "naive_fp16")]
        nint8 = by_key[(m.mode, m.context_len, "naive_int8")]

        assert int(row["n_heads"]) == m.n_heads
        assert int(row["head_dim"]) == m.head_dim
        assert int(row["d_model"]) == m.d_model
        assert int(row["tile_br"]) == m.tile_br
        assert int(row["tile_bc"]) == m.tile_bc
        assert int(row["dram_bytes_total"]) == m.dram_bytes_total
        assert float(row["dram_bytes_per_token"]) == pytest.approx(m.dram_bytes_per_token, rel=1e-12)
        assert int(row["sram_bytes_total"]) == m.sram_bytes_total
        assert float(row["sram_bytes_per_token"]) == pytest.approx(m.sram_bytes_per_token, rel=1e-12)
        assert int(row["macs_total"]) == m.macs_total
        assert int(row["ops_total"]) == m.ops_total
        assert float(row["ops_per_token"]) == pytest.approx(m.ops_per_token, rel=1e-12)
        assert float(row["arithmetic_intensity"]) == pytest.approx(m.arithmetic_intensity, rel=1e-12)
        assert float(row["mac_energy_pj"]) == pytest.approx(m.mac_energy_pj, rel=1e-12)
        assert float(row["sram_energy_pj"]) == pytest.approx(m.sram_energy_pj, rel=1e-12)
        assert float(row["dram_energy_pj"]) == pytest.approx(m.dram_energy_pj, rel=1e-12)
        assert float(row["total_energy_pj"]) == pytest.approx(m.total_energy_pj, rel=1e-12)
        assert float(row["energy_per_token_pj"]) == pytest.approx(m.energy_per_token_pj, rel=1e-12)
        assert float(row["dram_reduction_vs_naive_fp16"]) == pytest.approx(
            round(fp16.dram_bytes_per_token / m.dram_bytes_per_token, 6), abs=1e-9
        )
        assert float(row["dram_reduction_vs_naive_int8"]) == pytest.approx(
            round(nint8.dram_bytes_per_token / m.dram_bytes_per_token, 6), abs=1e-9
        )
        assert float(row["energy_reduction_vs_naive_fp16"]) == pytest.approx(
            round(fp16.energy_per_token_pj / m.energy_per_token_pj, 6), abs=1e-9
        )
        assert float(row["energy_reduction_vs_naive_int8"]) == pytest.approx(
            round(nint8.energy_per_token_pj / m.energy_per_token_pj, 6), abs=1e-9
        )

    assert len(seen_keys) == 42


def test_phase5_plots_and_generator_script() -> None:
    """Verify Phase 5 PNG plots are valid images and generator imports baseline_traffic."""
    gen_script = ROOT / "scripts" / "generate_phase5_results.py"
    assert gen_script.is_file()
    src = gen_script.read_text(encoding="utf-8")
    assert "from model.baseline_traffic import" in src
    assert "from model.config import" in src

    png_sig = b"\x89PNG\r\n\x1a\n"
    for name in ("bytes_per_token.png", "energy_and_ai.png"):
        p = ROOT / "results" / name
        assert p.is_file(), f"Missing {p}"
        data = p.read_bytes()
        assert data.startswith(png_sig), f"{name} is not a valid PNG"
        assert len(data) > 100_000, f"{name} unexpectedly small ({len(data)} B)"


def test_synthesis_report_contents() -> None:
    """Verify results/synthesis_report.txt records exact Vivado 2025.2 OOC synthesis metrics."""
    rpt_path = ROOT / "results" / "synthesis_report.txt"
    assert rpt_path.is_file()
    txt = rpt_path.read_text(encoding="utf-8")

    for expected_snippet in (
        "Vivado v.2025.2",
        "xc7a100tcsg324-1",
        "21,078",
        "17,087",
        "17,041",
        "21.5",
        "50",
        "Register as Latch           0",
        "-6.303 ns",
        "-1056.617 ns",
        "+3.697 ns",
        "0.000 ns",
        "+0.256 ns",
        "61.34 MHz",
        "u_softmax/m_new_neginf_r_reg/D",
        "16.263 ns",
        "-10.350 ns",
        "49.14 MHz",
        "+2.351 ns",
        "-12.649 ns",
        "44.15 MHz",
        "0.434 W",
        "0.259 W",
        "Yosys",
        "Verilator",
        "OpenLane Sky130",
    ):
        assert expected_snippet in txt, f"Missing {expected_snippet!r} in synthesis_report.txt"


def test_readme_pitch_and_verification_ledger_consistency() -> None:
    """Verify README.md, docs/pitch.md, and docs/verification_status.md trace cleanly and preserve N rows."""
    vstatus = (ROOT / "docs" / "verification_status.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    pitch = (ROOT / "docs" / "pitch.md").read_text(encoding="utf-8")

    # Honest N rows in verification ledgers
    for doc_name, txt in (("verification_status.md", vstatus), ("README.md", readme)):
        assert "| **N** |" in txt, f"{doc_name} missing explicit N ledger rows"
        for tool_name in ("Yosys", "Verilator", "OpenLane"):
            assert tool_name in txt, f"{doc_name} missing {tool_name}"
        for tb_name in (
            "tb_mac_unit",
            "tb_pe",
            "tb_systolic_array",
            "tb_softmax_unit",
            "tb_attention_top",
            "tb_random",
        ):
            assert tb_name in txt, f"{doc_name} missing cocotb TB {tb_name}"

    assert "docs/diagram.png" in readme
    assert "44.15 MHz" in readme and "44.15 MHz" in pitch
    assert "2.12x" in readme and "7.76x" in readme
    assert "2.12x" in pitch and "7.76x" in pitch
    assert "Yosys" in pitch and "Verilator" in pitch and "OpenLane" in pitch
