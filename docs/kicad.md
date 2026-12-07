# Native KiCad RF PCB Integration

`RustEMX` reads, extracts, differentiates, and back-annotates native **KiCad 8/9/10 `.kicad_pcb`** S-expression boards directly in pure Rust — with zero KiCad C++ bindings, zero Python plugins, and zero Gerber/DXF loss of net connectivity or stackup metadata.

## Supported KiCad `.kicad_pcb` Constructs

- **Board Stackup**: Parses `(setup (stackup ...))` copper thicknesses, dielectric core/prepreg thicknesses, $\varepsilon_r$, $\tan\delta$, and solder mask films directly, or accepts an explicit `--stackup` JSON override (e.g., `ro4350b-2l`, `ro4350b-4l`, or top-layer shielded sub-stackups).
- **Copper Primitives**: `(segment ...)` traces, `(arc ...)` curved RF bends (chord-tolerance tessellated to exact `i64` nm polygons), `(zone ... (filled_polygon ...))` copper pours with keyhole-slit hole decomposition, `(via ...)` thru/blind/buried barrels, and `(footprint ... (pad ...))` SMD and thru-hole pads.
- **Automatic Enclosed-Pad Deduplication**: Identical-layer, same-net via annular rings and SMD launch pads 100% geometrically enclosed inside a larger parent copper zone or trace segment are deduplicated automatically so surface meshes match 3D boolean-union geometry without doubled-sheet artifacts.
- **Ports & ROI Extraction**: Resolves ports from `rustemx.ports.v1` JSON (`kicad_pad` or `coordinate` modes) or `User.1` launch markers, and supports `--roi-halo-um <HALO>` cropping around target RF nets for rapid extraction of large multi-layer boards.
- **Format-Preserving Back-Annotation (`rustemx kicad-edit`)**: Applies exact byte-span S-expression edits (`set_segment_width`, `shift_via`, `set_zone_clearance`) directly on the original `.kicad_pcb` text while preserving comments, UUIDs, formatting, and KiCad DRC compliance (`kicad-cli pcb drc`: `0` violations, `0` unconnected items).

## Example: 4-Layer Rogers RO4350B/RO4450F 28 GHz COB Launch

```sh
# 1. Inspect parsed copper, vias, and RWG mesh statistics
rustemx inspect lna_launch_ro4350b.kicad_pcb \
  --stackup examples/ihp_28ghz_lna_rsi/ro4350b_4l_rf_top.json \
  --ports lna_launch_ro4350b.ports.json \
  --roi-halo-um 1000 --format json

# 2. Extract broadband 1-60 GHz full-wave S-parameters with AFS
rustemx solve lna_launch_ro4350b.kicad_pcb \
  --stackup examples/ihp_28ghz_lna_rsi/ro4350b_4l_rf_top.json \
  --ports lna_launch_ro4350b.ports.json \
  --roi-halo-um 1000 --tier full-wave --f-start-ghz 1 --f-stop-ghz 60 \
  --points 60 --afs --out launch.s2p --format json --timing

# 3. Compute analytical adjoint sensitivities dS/d(w_trace) and dS/d(gcpw_gap)
rustemx adjoint lna_launch_ro4350b.kicad_pcb \
  --stackup examples/ihp_28ghz_lna_rsi/ro4350b_4l_rf_top.json \
  --ports lna_launch_ro4350b.ports.json \
  --params pcb.params.json --tier full-wave \
  --f-start-ghz 1 --f-stop-ghz 55 --points 3 \
  --out pcb_grads.json --out-touchstone pcb.s2p --verify-fd

# 4. Cascade Palace 2.92 mm connector + KiCad PCB + 3D Bondwire into one system .s2p
rustemx cascade connector_2p92mm_palace.s2p launch.s2p bondwire.s2p \
  --out package_launch.s2p --format json
```
