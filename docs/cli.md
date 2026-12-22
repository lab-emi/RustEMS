<!-- SPDX-License-Identifier: Apache-2.0 -->
# CLI Reference

`rustems` conforms to the unified `rusteda.v1` JSON CLI contract (`--device`, `--threads`, `--format json`, `--timing`, `-q`, `-v`).

## Global Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--device <auto\|cpu\|gpu\|metal\|cuda>` | `auto` | Compute accelerator (honors `$RUSTEDA_DEVICE`; explicit CPU fallback when GPU unavailable or `Nb < gpu_crossover`) |
| `--threads <N>` | `0` (all cores) | Rayon CPU thread pool size (`1T == 4T == 12T == cpu` bit-exact SHA-256 outputs across PEEC, dense RWG-MPIE, and `pFFT`) |
| `--format <text\|json>` | `text` | Emit human summary or deterministic `rusteda.v1` JSON envelope |
| `--timing` | `false` | Include wall-clock timing (`wall_ms` is `null` by default for deterministic diffs) |
| `-q, --quiet` | `false` | Suppress non-essential stdout |

## Subcommands

### `rustems solve <INPUT>`
Extract broadband N-port S-parameters (`.sNp`), optional `rustlayout.overlay.v1` current-density heatmap (`--out-overlay`), and optional algebraically Hamiltonian-passive Vector-Fitted SPICE `.subckt` (`--out-spice`).

```sh
rustems solve fixtures/ic/ihp_ind_3turn_oct.gds \
  --stackup ihp-sg13g2 --ports fixtures/ic/ihp_ind_3turn_oct.ports.json \
  --tier peec --f-start-ghz 1 --f-stop-ghz 30 --points 11 \
  --out ind3t.s2p --out-spice ind3t_vf.sp --format json --timing
```

Key options: `--tier <auto|peec|full-wave>`, `--linear-mode <auto|dense-lu|iterative-fast>`, `--stackup <preset|path>`, `--ports <path>`, `--roi-halo-um <um>`, `--f-start-ghz`, `--f-stop-ghz`, `--points`, `--afs`, `--max-edge-um`, `--gpu-crossover <N>` (default `1500`), `--v2`, `--max-unknowns`.

With `--out-spice`, the solver runs an additional low-frequency sample at the smaller of 1 MHz and the sweep start (at least 1 Hz), using the RF mesh sizing and solver tier. It projects the real scattering matrix onto the DC current paths allowed by the mesh. The JSON `dc_s` is this real row-major target. `vector_fit` reports the realized order, error and passivity. `actual_freq_solves` counts the RF sweep separately.

The PEEC tier meshes a trace of constant width as straight arms. If its mesh would leave a conductor open where the drawn metal is continuous, it stops with `EMS_PEEC_DISCONNECTED` and names the conductor. This happens where a merged polygon branches or where two traces cross. Draw such metal as straight arms that each end on the metal they join, or use `--tier full-wave` if the scene has no bondwires. `--tier auto` makes that switch by itself.

### `rustems adjoint <INPUT> --params <PARAMS>`
Compute reciprocal sensitivities (`dS/dp`, `dZ/dp`, `dL/dp`, `dR/dp`, `dQ/dp`, `dSRF/dp`, `dZ0/dp`, `dLoss/dp`) for thick-metal PEEC or conformal RWG-MPIE. Use `--out-touchstone` for the nominal forward response and `--verify-fd --fd-tol 1e-5` for an independent central finite-difference check.

```sh
rustems adjoint microstrip_50ohm_ro4350b.scene.json \
  --params params.json --tier full-wave --f-start-ghz 1 --f-stop-ghz 30 --points 5 \
  --out grads.json --out-touchstone fwd.s2p --verify-fd --format json --timing
```

#### PEEC shape parameters and scene pairs

Use `--tier peec` to differentiate layout edits on the integer-nanometer scene grid. For a PCell parameter that changes several edges or miters together, supply both complete, perturbation-specific `rustems.scene.v1` files in a `rustems.params.v1` specification. A pair can appear alongside other parameters.

```json
{
  "schema": "rustems.params.v1",
  "parameters": [
    {
      "name": "d_out",
      "kind": "scene_pair",
      "plus_scene": "d_out_plus.scene.json",
      "minus_scene": "d_out_minus.scene.json",
      "delta": 2.0e-8
    },
    { "name": "right_width", "kind": "shape_width", "shape_ids": [2], "axis": "transverse" }
  ]
}
```

```sh
rustems adjoint nominal.scene.json --tier peec --params edits/params.json \
  --f-start-ghz 28 --f-stop-ghz 196 --points 7 \
  --out grad.json --out-touchstone nominal.s2p --verify-fd --fd-tol 1e-8
```

The example resolves both paths inside `edits/`. Supply the scenes at `p + delta` and `p - delta`, with finite, positive `delta` in the desired parameter units (20 nm in meters here). The denominator is `2 * delta`. Pair inputs use scene JSON only. Include the same stackup, shape IDs and port identities in all three scenes. Apply any cropping consistently before supplying them.

The solver meshes each scene with the same configuration. It checks node and branch counts, connectivity, branch types and ties, 3D panel and sidewall topology, and weighted terminal assignments. A change returns `EMS_ADJOINT_TOPOLOGY_CHANGED`. A smaller step or an explicit `--max-edge-um` can help keep the mesh stable.

Built-in polygon variations keep the scene ports fixed and use these symmetric steps.

- `shape_width` scales the polygon about its projected midpoint. The default `transverse` axis follows the quad's short edge. Use `x` or `y` for a global axis. Each edge moves 2 nm along its dominant coordinate. The width step is 4 nm for an axis-aligned bar and 4√2 nm for a 45° bar. When the selected shapes need different steps, each step gets its own central difference, and the reported gradient is their sum. So it is the derivative with respect to one width that all the shapes share.
- `shape_shift` moves the selected polygons along `dir_xy`. The largest component is 4 nm and the step is the length of the rounded displacement in meters.
- `radial_scale` uses fractional steps of ±0.001 around `center_xy_m`. Both coordinates of every selected vertex scale, including widths. For a specific fabrication grid, different step size or coupled shape changes, use `scene_pair`.

With `--tier full-wave`, `shape_width` has the same meaning, at any angle of the bar. The port stays fixed there too, including the feed line that the solver adds behind a wave port. So a wider trace that ends at a wave port meets a narrower feed line, and the gradient contains that step. It is not the gradient of a line whose port widens with it. On a 4 mm, 50 Ω microstrip line the two differ by 7 % in `dS11/dW` at 5 GHz and by 41 % at 25 GHz. If your ports follow the trace width, solve two layouts and take their difference instead.

PEEC contracts changes in branch impedance and panel potential against the nominal reciprocal fields. It corrects the finite-step response by back-substitution with the nominal CPU LU factors. These parameters add no factorizations. A correction that fails to converge within 32 terms returns `EMS_ADJOINT_STEP`. Reduce the perturbation in that case. The optional `--verify-fd` check performs two additional full forward solves per parameter and frequency.

For external checks, run `adjoint --out-touchstone` on each edited scene with the same sweep and mesh settings and an empty `parameters` array. The export retains 17 significant digits for differencing. The separate `solve` command uses different radial table bounds and can interpolate condensed potentials on short, thick-metal structures.

### `rustems calibrate <INPUT> --target <TARGET.sNp> --params <CAL_PARAMS.json>`
Run bounded L-BFGS-B simulated-corner stackup/geometry calibration using exact analytical adjoint gradients with automatic train/holdout split (`--holdout-stride`), exporting a calibrated stackup JSON (`--out-stackup`) and holdout RMS verification metrics.

```sh
rustems calibrate fixtures/ic/ihp_ind_1turn_oct.gds \
  --stackup ihp-sg13g2 --ports fixtures/ic/ihp_ind_1turn_oct.ports.json \
  --target examples/sim2real_ihp_vna/target_corner_palace_o2.s2p \
  --params examples/sim2real_ihp_vna/cal_params.json \
  --tier peec --holdout-stride 4 --max-iters 25 \
  --out-stackup calibrated_stackup.json --format json --timing
```

### `rustems inspect <INPUT>`
Parse, validate, optionally ROI-crop, and mesh a GDSII, KiCad `.kicad_pcb`, or `rustems.scene.v1` file, optionally exporting canonical JSON (`--out-scene`).

### `rustems cascade <S2P>... --out <OUT>`
Cascade an ordered chain of 2-port Touchstone networks (e.g., pre-characterized 3D Palace 2.92 mm connector + KiCad PCB launch + 3D bondwire) via exact Redheffer star-product with full physical invariant verification.

### `rustems stitch --topology <TOPOLOGY.json> --out <OUT.sKp>`
Connect arbitrary `N_i`-port Touchstone networks across named nets (2-way links, `K`-way parallel T/star junctions, grounded shorts `0`/`gnd`, opens `open:*`, and shunt terminations) using the unconditionally nonsingular wave-domain junction formulation `S_ext = S_ee + S_ei S_J (I - S_ii S_J)^{-1} S_ie` (`rustems.stitch.v1`). Optional `--z0 <ohm>` overrides the common reference impedance; `--v2` writes a Touchstone v2.0 header.

### `rustems fit <INPUT.sNp> --out-spice <OUT.sp>`
Fit a broadband algebraically Hamiltonian-passive rational SPICE `.subckt` macromodel (`hamiltonian_passive: true`, `imag_eig_count: 0`) via adaptive-order normalized Gustavsen Vector Fitting, with automatic `EMS_VF_SPARSE_GRID` protection on sparse grids.

The fitter tries orders 1 through `--poles` subject to sampling limits. It returns the first passive fit at or below −60 dB RMS or the lowest-error passive fit if the target is unreachable. Fitting fails when no order passes. A floating winding can have unit common-mode reflection at DC. The Hamiltonian check excludes only the corresponding zero-frequency roots and checks for gain near those roots.

Use `--dc-s reference.s4p` to take the first real, reciprocal, passive scattering matrix from a Touchstone file with matching port references. Without a reference the fitter extrapolates the real part from the first two samples when the sweep starts within 1% of its upper frequency. It sets approximately quadrature transfers with negligible extrapolated real part to zero. Use `--dc-enforce` to request this estimate for a narrower sweep. A measured reference or the geometry-based solve is preferable when a weak conductive path could look reactive.

Each pole uses a state capacitor of `1/|pole|` farads and normalized conductances. Weak gains are factored into power-of-two attenuators and a final controlled source. These algebraic stages add no poles. The resulting subcircuit takes the numbered ports in order, followed by its reference node.

### `rustems backannotate` / `rustems kicad-edit <BOARD.kicad_pcb> --ops <OPS.json> --out <OUT.kicad_pcb>`
Apply format-preserving byte-span S-expression geometric edits to a native KiCad `.kicad_pcb` while preserving comments, UUIDs, and KiCad `10.0.8` DRC integrity (`0` violations, `0` unconnected).

### `rustems overlay <INPUT> --freq-ghz <F> --out <OVERLAY.json>`
Export a `rustlayout.overlay.v1` current-density heatmap overlay directly loadable in `RustLayout` and `RustEDA Studio`. Pass `--top-cell <CELL>` for multi-cell GDSII files, `--freqs-ghz <F1,F2,...>` for multi-frequency `frames`, and `--per-layer` to append per-conductor-layer `frames` (e.g. `TopMetal2`, `TopMetal1`, `Metal1`). Single-frequency calls without `--per-layer` omit `frames` for full backwards compatibility.

### `rustems verify <INPUT.sNp>`
Audit any Touchstone `.sNp` file against hard physical invariants: Reciprocity (`< 1e-6`), Passivity (`sigma_max <= 1 + 1e-7`), and Broadband Causality.


For networks with at least four ports, `solve` and `verify` report transformer metrics at `transformer_freq_ghz`, the first positive frequency. Ports 1–2 form the primary and 3–4 the secondary. Extra ports, including center taps 5 and 6, are open for differential impedance measurements and matched for scattering measurements.

* `lp_nh`, `ls_nh`, `qp`, `qs` and `k_coupling` use the differential Z matrix. `turns_ratio_eff` is the square root of the secondary-to-primary inductance ratio.
* `sdd21_db` uses differential excitation. `isolation_db` is the negative of common-to-common transmission in dB. The two references within each pair must match.
* `il_balun_db`, amplitude and phase imbalance, and `cmrr_db` use a single-ended drive at port 1 with port 2 matched. The balanced output is `(S31 − S41)/√2`. CMRR compares its magnitude with that of `(S31 + S41)/√2`.
* `srf_p_ghz` and `srf_s_ghz` interpolate the first inductive-to-capacitive reactance crossing over the sweep. Missing crossings and undefined ratios are null.
* Sweep-wide peaks `qp_peak` (`qp_peak_freq_ghz`), `qs_peak` (`qs_peak_freq_ghz`), `sdd21_peak_db` (`sdd21_peak_freq_ghz`), and `min_il_balun_db` are included when finite positive-frequency samples exist.
