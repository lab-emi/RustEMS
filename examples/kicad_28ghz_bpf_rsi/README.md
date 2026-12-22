# 28 GHz Native KiCad `.kicad_pcb` Coupled-Line Bandpass Filter Adjoint gradient co-design

Closed-loop electromagnetic synthesis of a 3-resonator (4-coupled-section) Rogers RO4350B (`10 mil`, `35 µm` Cu) 28 GHz parallel edge-coupled microstrip bandpass filter directly inside a live native **KiCad `.kicad_pcb`** board.

## Workflow

1. **Detuned Baseline (`bpf_28ghz_detuned.kicad_pcb`)**: Intentionally detuned to $f_0 \approx 25.5\text{ GHz}$ with loose coupling gaps (`IL > 4.5 dB`, `RL < 7 dB` at `28 GHz`), passing `kicad-cli pcb drc` with `0` violations and `0` unconnected items under standard `0.08 mm` Rogers mmWave fab rules (`bpf_28ghz_detuned.kicad_pro`).
2. **Closed-Loop Adjoint gradient co-design (`run_bpf_rsi.py`)**: Runs `>= 50` live iterations in `< 3 min`:
   - Surgically updates all resonator lengths, widths, coupling gaps, and output port pad positions directly in `.kicad_pcb` via **`rustems backannotate`** (`SetSegmentGeometry` + `SetFootprintPos`).
   - Extracts conformal full-wave RWG-MPIE S-parameters and zero-extra-LU reciprocal adjoint sensitivities ($\partial S / \partial p$) via **`rustems adjoint --tier full-wave`**.
   - Chains the analytical layout Jacobian with the bandpass objective to tune $f_0 = 28.0 \pm 0.1\text{ GHz}$, $3\text{ dB}$ BW $\in [2.5, 4.0]\text{ GHz}$, $\text{IL} < 2.0\text{ dB}$, $\text{RL} > 18\text{ dB}$, and stopband rejection $> 25\text{ dB}$ at $22\text{ GHz}$ and $34\text{ GHz}$ while maintaining `0` `kicad-cli pcb drc` violations.
3. **Black-Box External reference check (`signoff_bpf.py`)**:
   - Independent **3D-extruded AWS Palace v0.20.0 Order-2** verification of the evolved `.kicad_pcb` (`|Δf0| <= 0.30 GHz`, `|ΔS21(28 GHz)| <= 0.35 dB`).
   - Algebraic Hamiltonian passive Vector Fitting (`rustems fit`: `hamiltonian_passive == true`, `imag_eig_count == 0`, `< -50 dB` RMS).
   - `RustSpice` `.ac` frequency verification and `100 ns` `.tran` passive ringdown stability check.

## Usage

```sh
python3 run_bpf_rsi.py --iters 52
python3 signoff_bpf.py --order 2
```
