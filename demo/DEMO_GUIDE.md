# EdgeDecode Demo Guide & Interview Prep

> **Scope Statement (Honest Status):** EdgeDecode is currently **simulation-only** (`iverilog 12.0`, `cocotb 2.1.0`, `pytest`) with **Vivado 2025.2 out-of-context (OOC) synthesis only** targeting `xc7a100tcsg324-1`. **There is no full-chip FPGA place-and-route, no bitstream, no physical FPGA board run, and no ASIC GDSII tapeout yet.**

---

## 1. Demo Readiness Inventory (Available vs. Missing)

Initial workspace check prior to `demo/` setup, paired with the current status after creating all demo artifacts:

| Item | Initial Check | Current Status | Path / Notes |
| :--- | :---: | :---: | :--- |
| One-command demo runner | **Missing** | **Created** | [`demo/run_demo.ps1`](run_demo.ps1) (`iverilog`/`vvp` + `-UseXsim` fallback + PNG gen) |
| Demo guide & Q&A | **Missing** | **Created** | [`demo/DEMO_GUIDE.md`](DEMO_GUIDE.md) (this file) |
| VCD-to-PNG waveform renderer | **Missing** | **Created** | [`demo/make_waveform_png.py`](make_waveform_png.py) (pure Python + `matplotlib`) |
| GTKWave save file(s) | **Missing** | **Created** | [`demo/edge_decode.gtkw`](edge_decode.gtkw), [`demo/edge_prefill.gtkw`](edge_prefill.gtkw) |
| Demo VCD testbenches | **Missing** | **Created** | [`demo/tb_demo_decode.sv`](tb_demo_decode.sv) (`decode_step`), [`demo/tb_demo_prefill.sv`](tb_demo_prefill.sv) (`prefill_causal`) |
| Icarus Verilog (`iverilog`, `vvp`) | **Available** | **Available** | Installed on host (`iverilog 12.0` / `vvp`) |
| GTKWave GUI CLI | **Available** | **Available** | Bundled with Icarus Verilog |
| Vivado `xsim` fallback | **Available** | **Available** | Vivado `2025.2` (`xvlog`, `xelab`, `xsim`) |
| Python + `matplotlib` | **Available** | **Available** | Python `3.13` + `matplotlib` |
| Traffic & energy plots | **Available** | **Available** | [`results/bytes_per_token.png`](../results/bytes_per_token.png), [`results/energy_and_ai.png`](../results/energy_and_ai.png) |
| Architecture block diagram | **Available** | **Available** | [`docs/diagram.png`](../docs/diagram.png) |
| Full FPGA P&R / board run | **Missing** | **Missing (Out of Scope)** | Simulation + Vivado OOC synthesis only; no board bitstream yet |
| Yosys / Verilator / OpenLane Sky130 | **Missing** | **Partial (Linux)** | Prior Linux snapshot ran Yosys `0.64+26` (`sv2v` + caveats); post-fix Linux re-run pending |

---

## 2. Quick-Run Commands

```powershell
# Run end-to-end demo (compile with iverilog -Wall, simulate decode + prefill, check golden hex, render PNGs)
.\demo\run_demo.ps1

# Optional: also launch GTKWave GUI on decode_step after simulation
.\demo\run_demo.ps1 -OpenGtkwave

# Optional: fallback simulation via Vivado xsim instead of iverilog/vvp
.\demo\run_demo.ps1 -UseXsim

# Open saved GTKWave views manually (adjust path if gtkwave is already in PATH)
gtkwave demo\out\demo_decode.vcd demo\edge_decode.gtkw
gtkwave demo\out\demo_prefill.vcd demo\edge_prefill.gtkw
```

Generated artifacts:
- VCDs: `demo/out/demo_decode.vcd`, `demo/out/demo_prefill.vcd`
- Annotated waveform PNGs (no GUI needed): `demo/waveform_decode.png`, `demo/waveform_prefill.png`

---

## 3. Three-Minute Spoken Demo Script

### [0:00 – 0:40] Problem, Roofline & Architecture (`docs/diagram.png`, `results/bytes_per_token.png`)
> "Edge Transformer inference—especially single-token decode—is bottlenecked by off-chip DRAM bandwidth, not MAC compute. At context length `T = 1024`, standard FP16 attention writes and re-reads the intermediate `S` and `P` matrices in DRAM, moving `278,784 B/token` at `0.94 OP/B` arithmetic intensity, with `98.9%` of decode energy burned in DRAM under the Horowitz 45 nm reference model.
>
> EdgeDecode eliminates off-chip `S` and `P` traffic completely using a fused, integer-only tiled online-Softmax accelerator inside a `64 KB` ping-pong SRAM budget. There are zero floats anywhere in hardware: `1/sqrt(d_k)` is folded into a 31-bit dyadic multiplier `M0 * 2^-n`, `exp(delta <= 0)` uses a self-contained `256 x 16-bit` `UQ1.15` LUT, and an `8 x 8` output-stationary systolic array with unified `9 x 9` multipliers runs both `QK^T` (`int8 * int8`) and two-pass byte-sliced `PV` (`uint8 * int8`). That cuts DRAM traffic by `2.12x` in decode (`131,200 B/tok`) and `7.76x` in prefill (`2,176 B/tok`, `120.47 OP/B`)."

### [0:40 – 1:40] Live RTL Simulation & Waveform Walkthrough (`.\demo\run_demo.ps1`, `demo/waveform_decode.png`, `demo/waveform_prefill.png`)
> "Let's run `.\demo\run_demo.ps1`. It compiles all 9 SystemVerilog modules and two lightweight demo testbenches under `iverilog -g2012 -Wall` with zero warnings, simulates `decode_step` (`Tq=1, Tk=32`) and `prefill_causal` (`Tq=16, Tk=16`) with periodic DMA backpressure, verifies bit-exact parity against Python golden `O_int8`, `m`, `l_acc`, and `O_fp` hex files (`errs=0`), and renders annotated waveform PNGs.
>
> Looking at `demo/waveform_decode.png`:
> - **Panel A (Full Run)** shows the 15-state `tile_controller` timeline across all 4 `K/V` tiles (`Bc=8`, `3,290` cycles total on post-fix RTL). Notice `LOAD_KV` takes `81` cycles on tile 0, then drops to **`1` cycle** on tiles 1, 2, and 3 because ping-pong DMA prefetch hides subsequent `K/V` loads behind `QK^T` and `PV` compute.
> - **Panel B (Tile Compute Zoom)** zooms into `LOAD_KV -> QKT -> REQ_QK -> SOFTMAX -> PV`, showing `dma_rd_req_valid/ready` backpressure stalls (shaded red), `sa_start`/`sa_done` in `MODE_QKT` and `MODE_PV_LO`/`PV_HI`, and `sm_start`/`sm_done`.
> - **Panel C (Output Drain Zoom)** shows `FINAL_DIV -> REQ_OUT -> STORE_O -> DONE` with `dma_wr_valid/ready` handshake and `done` assertion.
> - In `demo/waveform_prefill.png` (`32,979` cycles), you can also see `prefill_causal` executing 16 `sm_start`/`sm_done` row updates per tile and `ST_RESCALE_O` on tile 1."

### [1:40 – 2:30] Verification Rigor & Synthesis (`scripts/run_phase4.py`, `results/synthesis_report.txt`)
> "Beyond the live demo, EdgeDecode is backed by a multi-tool verification flow: `55/55` `pytest` tests on the NumPy golden models and deliverables, `scripts/sync_exp_lut.py --check` confirming `256/256` LUT parity, `20/20` randomized RTL regression seeds including a `T=512` stress case that proves signed `int40` `O_acc` handles `|O_acc| = 2^31` without overflowing `int32`, and `6/6` `cocotb` testbenches. We also ran Vivado 2025.2 out-of-context synthesis targeting Artix-7 `xc7a100tcsg324-1` with `0` errors, `0` critical warnings, `0` inferred latches, `21.5` BRAMs, and `50` DSP48E1s—pipelining `requant.sv` improved 100 MHz WNS from `-12.649 ns` to `-10.350 ns` (`49.14 MHz` est. Fmax)."

### [2:30 – 3:00] Honest Boundaries & Roadmap
> "To be completely transparent about project scope: this is a **simulation and out-of-context synthesis prototype**—there is no full-chip FPGA place-and-route, no board bitstream, and no ASIC GDSII yet. Our next engineering focus is pipelining `softmax_unit`'s `alpha_fp`/divider path to push Fmax toward `100 MHz` and moving to Linux for Verilator, Yosys `proc_dff`, and OpenLane Sky130 RTL-to-GDSII."

---

## 4. Top 10 Interviewer Questions & Honest Answers

1. **Have you run EdgeDecode on an actual FPGA board or taped out an ASIC?**
   - **No.** Everything verified so far is **RTL simulation** (`iverilog 12.0`, `cocotb 2.1.0`, `pytest`) plus **Vivado 2025.2 out-of-context (OOC) synthesis** on `xc7a100tcsg324-1`. There is no AXI/DDR board wrapper, no FPGA place-and-route bitstream, and no OpenLane Sky130 GDSII yet.

2. **Why is decode speedup `2.12x` while prefill is `7.76x`?**
   - In decode (`B_r = 1`), every cached `K, V` byte only feeds 1 query token (`~2.0 OP/B` arithmetic intensity), so even after fusing Softmax on-chip you must still stream the KV cache from DRAM. Removing off-chip `S` and `P` cuts traffic from `278,784 B/tok` to `131,200 B/tok` (`2.12x`), which maps directly to `2.12x` bandwidth-bound speedup. In prefill (`B_r = 64`), `K, V` tiles are reused across 64 queries, boosting AI to `120.47 OP/B` (`7.76x` less DRAM traffic).

3. **Why did you need a 40-bit `O_acc` accumulator (`int40`) instead of standard `int32`?**
   - Because `P_fp` is `UQ1.15` (up to `32,768 = 2^15`) and `V_int8` reaches `-128`, worst-case `|O_acc| <= 128 * T * 2^15`. At `T = 512`, `|O_acc|` hits `2,147,483,648 = 2^31`, which overflows `INT32_MAX = 2^31 - 1`. Seed `rand_12_int40_stress_512` exercises `2^31` directly in RTL and matches Python bit-exact; 40 bits gives `128x` headroom up to `T = 131,071`.

4. **Why does `FINAL_DIV` dominate the waveform cycle count (`~58%` in decode, `~92%` in prefill)?**
   - Phase 3 RTL uses a single shared **56-step bit-serial restoring divider** (`~60` cycles per output element) to keep LUT area small, whereas the `540`-cycle analytical estimate in `docs/architecture.md` assumed an idealized 1-element/cycle pipelined divider. Replacing or banking the divider is the main throughput optimization for a production version.

5. **How does one `8x8` systolic array handle both signed `Q*K^T` and unsigned `P_fp*V`?**
   - Each PE contains a unified `9x9` multiplier controlled by `a_signed` (`pkg_params::MODE_QKT` vs `MODE_PV_LO`/`MODE_PV_HI`). `QK^T` runs signed `int8 * int8`, while `PV` slices unsigned `UQ1.15` `P_fp` into two `uint8 * int8` passes (`P[7:0]*V` and `(P[15:8]*V) << 8`) without duplicating MAC hardware.

6. **How do you implement `1/sqrt(d_k)` and `exp(x)` without any floating-point hardware?**
   - Scale factors (`1/sqrt(d_k)` and output requantization) are folded offline into 31-bit dyadic multipliers `M = M0 * 2^-n` using `round_shift_int64` (round-half-even). `exp(delta <= 0)` in `Q26.5` uses a self-contained `256 x 16-bit` `UQ1.15` LUT (`delta in [-7.96875, 0]`, clamping `< -8.0` to `0`), verified `256/256` against `model/vectors/exp_lut.hex`.

7. **What limits your clock frequency in Vivado synthesis?**
   - Baseline (`44.15 MHz` est. Fmax, `40` levels) → `requant.sv` 2-stage (`49.14 MHz` est., `38` levels) → `softmax`/`ctrl` pipeline (`61.34 MHz` est., `24` levels) → **post-bugfix (`2026-12-31`): `60.08 MHz` est. Fmax (`25` levels, `16.354 ns` `RAMB36E1 -> u_softmax/m_new_neginf_r_reg`), closing `50 MHz` (`20 ns`) OOC with `WNS = +3.356 ns`, `TNS = 0.000 ns`** (`10 ns` target open at `-6.644 ns`).

8. **What did multi-tool verification catch that Icarus Verilog alone missed?**
   - Vivado `xvlog -sv` caught a forward signal declaration (`v_rd_data_active` declared below its `always_comb` reader, `VRFC 10-3380`) that Icarus accepted silently, and Vivado OOC caught a fragile relative `$readmemh("model/vectors/exp_lut.hex")` path (`Synth 8-4445`), which we replaced with a self-contained `case` ROM (`exp_lut_lookup`) verified by `scripts/sync_exp_lut.py --check`.

9. **Are the Horowitz 45 nm energy numbers real silicon measurements of EdgeDecode?**
   - **No.** The Horowitz ISSCC 2014 45 nm constants (`0.23 pJ` INT8 MAC, `1.50 pJ` FP16 MAC, `1.25 pJ/B` SRAM, `160 pJ/B` DRAM) are an old academic reference used solely for relative architectural DRAM-vs-SRAM-vs-MAC energy comparisons (`results/energy_and_ai.png`). Actual RTL power estimates come from Vivado OOC `report_power` on `xc7a100tcsg324-1` (`0.255 W` @ `50 MHz`, `0.425 W` @ `100 MHz` post-bugfix).

10. **What are the current prototype limits and next engineering steps?**
    - (1) `H = 2` heads execute sequentially; (2) `FINAL_DIV` is unpipelined (56-step bit-serial); (3) quantization scales and dyadic `(M0, shift)` CSRs are precomputed by the host; (4) no board AXI/DDR controller or OpenLane Sky130 GDSII yet. Next steps: pipeline the `u_softmax` `alpha_fp`/divider critical path for `100 MHz` closure, and run Yosys `proc_dff` + Verilator + OpenLane Sky130 on Linux.
