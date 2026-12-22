# Native KiCad RF PCB Integration

`RustEMS` reads, extracts, differentiates, and back-annotates native **KiCad 8/9/10 `.kicad_pcb`** S-expression boards directly in Rust — with zero KiCad C++ bindings, no Python plugins, and zero Gerber/DXF loss of net connectivity or stackup metadata. All v0.2 KiCad fixtures and evolved gradient co-design boards pass black-box **KiCad `10.0.8` `kicad-cli pcb drc`** with `0` violations and `0` unconnected items.

## Supported KiCad `.kicad_pcb` Constructs

- **Board Stackup**: Parses `(setup (stackup ...))` copper thicknesses, dielectric core/prepreg thicknesses, $\varepsilon_r$, $\tan\delta$, and solder mask films directly, or accepts an explicit `--stackup` JSON override (e.g., `ro4350b-2l`, `ro4350b-4l`, or top-layer shielded sub-stackups with Djordjevic-Sarkar dispersion and Huray Snowball copper roughness).
- **Copper Primitives & Chamfer-Normalized Filled Zones**: `(segment ...)` traces, `(arc ...)` curved RF bends (chord-tolerance tessellated to exact `i64` nm polygons), `(zone ... (filled_polygon ...))` copper pours with automatic microscopic chamfer normalization (`≥ 99.8%` rectangular fill ratio routed cleanly to structured rooftop plane meshes with antipad holes), `(via ...)` thru/blind/buried barrels, and `(footprint ... (pad ...))` SMD and thru-hole pads.
- **Automatic Enclosed-Pad Deduplication**: Identical-layer, same-net via annular rings and SMD launch pads 100% geometrically enclosed inside a larger parent copper zone or trace segment are deduplicated automatically so surface meshes match 3D boolean-union geometry without doubled-sheet artifacts.
- **Ports & ROI Extraction**: Resolves ports from `rustems.ports.v1` JSON (`kicad_pad` or `coordinate` modes) or `User.1` launch markers, and supports `--roi-halo-um <HALO>` cropping around target RF nets for rapid extraction of large multi-layer boards.
- **Format-Preserving Back-Annotation (`rustems backannotate` / `rustems kicad-edit`)**: Applies exact byte-span S-expression edits (`set_segment_width`, `set_segment_endpoints`, `shift_via`, `set_zone_clearance`) directly on the original `.kicad_pcb` text while preserving comments, UUIDs, formatting, and KiCad `10.0.8` DRC compliance (`0` violations, `0` unconnected).

## Verified v0.2 KiCad RF PCB Showcases

1. **28 GHz Edge-Coupled Bandpass Filter Closed-Loop gradient co-design (`examples/kicad_28ghz_bpf_rsi/`)**: Evolves a detuned 4-section `.kicad_pcb` microstrip BPF (`f0 = 25.60 GHz`, `IL(28G) = 34.70 dB`) live via `rustems backannotate` + conformal RWG-MPIE adjoints (`52` iters in `155.0 s`) to **`f0 = 27.98 GHz, BW = 3.59 GHz, IL(28G) = 1.45 dB, RL(28G) = 21.86 dB`** — verified by black-box **KiCad `10.0.8` DRC (`0/0`)**, **3D-extruded AWS Palace Order-2** (`f0 = 27.78 GHz`, `IL = 1.41 dB`, `|ΔS21| = 0.034 dB`), Hamiltonian VF (`-61.59 dB`, `imag_eig_count = 0`), and `100 ns RustSpice .tran`.
2. **28 GHz 4-Port Branch-Line Coupler (`fixtures/v02/kicad_28ghz_branchline_coupler.kicad_pcb`)**: Solves `20–36 GHz` in `4.95 s` (`56.1×` vs 3D Palace O2) with `0.28 dB` amplitude balance, `0.74°` quadrature error, `3.15°` max absolute phase error, and `max |ΔS| = 0.0358`.
3. **16-Port 4-Layer Quad SerDes Bus (`fixtures/v02/kicad_4l_quad_serdes_bus.kicad_pcb`)**: Scales stratified 2D `pFFT` + AAA AFS to `12,188` unknowns in **`9.52 s`** (5 GHz, `1.02 GiB` RSS) and `14,302` unknowns in **`39.63 s`** (51-pt `1–10 GHz`, `1.11 GiB` RSS), matching a 2-lane sheet-metal Palace O2 reference on adjacent-lane crosstalk to `ΔS = 0.0092` (same-lane `ΔS = 0.212`).
4. **4-Layer Rogers RO4350B/RO4450F 28 GHz LNA Launch (`examples/ihp_28ghz_lna_rsi/`)**: Co-optimized live alongside on-chip GDSII spirals and 3D gold bondwires (`0/0` KiCad DRC, `ΔS21 = 0.0219` vs 3D Palace O2, `482.4×` speedup).

## Example Commands

```sh
# 1. Inspect parsed copper, vias, and conformal RWG mesh statistics
rustems inspect examples/kicad_28ghz_bpf_rsi/evolved/bpf_28ghz_evolved.kicad_pcb \
  --stackup ro4350b-2l --ports examples/kicad_28ghz_bpf_rsi/bpf_28ghz.ports.json --format json

# 2. Extract broadband 22-34 GHz full-wave S-parameters + Hamiltonian VF SPICE subcircuit
rustems solve examples/kicad_28ghz_bpf_rsi/evolved/bpf_28ghz_evolved.kicad_pcb \
  --stackup ro4350b-2l --ports examples/kicad_28ghz_bpf_rsi/bpf_28ghz.ports.json \
  --tier full-wave --f-start-ghz 22 --f-stop-ghz 34 --points 49 --afs \
  --out bpf.s2p --out-spice bpf_vf.sp --format json --timing

# 3. Extract a 16-port 4L KiCad SerDes bus via stratified 2D pFFT + AAA AFS
rustems solve fixtures/v02/kicad_4l_quad_serdes_bus.kicad_pcb \
  --stackup ro4350b-4l --ports fixtures/v02/kicad_4l_quad_serdes_bus.ports.json \
  --tier full-wave --f-start-ghz 1 --f-stop-ghz 10 --points 51 --afs \
  --out serdes.s16p --format json --timing

# 4. Run the full 28 GHz KiCad BPF closed-loop adjoint gradient co-design + 3D Palace O2 reference check
python3 examples/kicad_28ghz_bpf_rsi/run_bpf_rsi.py --iters 52
python3 examples/kicad_28ghz_bpf_rsi/signoff_bpf.py --order 2
```
