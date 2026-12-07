# CLI Reference

`rustemx` conforms to the unified `rusteda.v1` JSON CLI contract (`--device`, `--threads`, `--format json`, `--timing`, `-q`, `-v`).

## Global Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--device <auto\|cpu\|gpu\|metal\|cuda>` | `auto` | Compute accelerator (honors `$RUSTEDA_DEVICE`; explicit CPU fallback when GPU unavailable or `Nb < gpu_crossover`) |
| `--threads <N>` | `0` (all cores) | Rayon CPU thread pool size (`1T == 4T == 12T` bit-exact SHA-256 outputs) |
| `--format <text\|json>` | `text` | Emit human summary or deterministic `rusteda.v1` JSON envelope |
| `--timing` | `false` | Include wall-clock timing (`wall_ms` is `null` by default for deterministic diffs) |
| `-q, --quiet` | `false` | Suppress non-essential stdout |

## Subcommands

### `rustemx solve <INPUT>`
Extract broadband N-port S-parameters (`.sNp`), optional `rustlayout.overlay.v1` current-density heatmap (`--out-overlay`), and optional strictly passive Vector-Fitted SPICE `.subckt` (`--out-spice`).

```sh
rustemx solve fixtures/ic/ihp_ind_3turn_oct.gds \
  --stackup ihp-sg13g2 --ports fixtures/ic/ihp_ind_3turn_oct.ports.json \
  --tier full-wave --f-start-ghz 1 --f-stop-ghz 60 --points 60 --afs \
  --out ind3t.s2p --out-spice ind3t_vf.sp --format json --timing
```

Key options: `--tier <auto|peec|full-wave>`, `--stackup <preset|path>`, `--ports <path>`, `--roi-halo-um <um>`, `--f-start-ghz`, `--f-stop-ghz`, `--points`, `--afs`, `--max-edge-um`, `--gpu-crossover <N>` (default `768`), `--v2`, `--max-unknowns`.

### `rustemx adjoint <INPUT> --params <PARAMS>`
Compute zero-factorization reciprocal adjoint sensitivities (`dS/dp`, `dZ/dp`, `dL/dp`, `dR/dp`, `dQ/dp`, `dSRF/dp`, `dZ0/dp`, `dLoss/dp`) with optional forward Touchstone export (`--out-touchstone`) and built-in central finite-difference verification (`--verify-fd --fd-tol 1e-5`).

```sh
rustemx adjoint microstrip_50ohm_ro4350b.scene.json \
  --params params.json --tier full-wave --f-start-ghz 1 --f-stop-ghz 30 --points 5 \
  --out grads.json --out-touchstone fwd.s2p --verify-fd --format json --timing
```

### `rustemx inspect <INPUT>`
Parse, validate, optionally ROI-crop, and mesh a GDSII, KiCad `.kicad_pcb`, or `rustemx.scene.v1` file, optionally exporting canonical JSON (`--out-scene`).

### `rustemx cascade <S2P>... --out <OUT>`
Cascade an ordered chain of 2-port Touchstone networks (e.g., pre-characterized 3D Palace 2.92 mm connector + KiCad PCB launch + 3D bondwire) via exact Redheffer star-product with full physical invariant verification.

### `rustemx fit <INPUT.sNp> --out-spice <OUT.sp>`
Fit a broadband strictly passive rational SPICE `.subckt` macromodel via adaptive-order normalized Gustavsen Vector Fitting with Hamiltonian passivity enforcement.

### `rustemx kicad-edit <BOARD.kicad_pcb> --ops <OPS.json> --out <OUT.kicad_pcb>`
Apply format-preserving S-expression geometric edits to a KiCad PCB while preserving comments, UUIDs, and DRC integrity.

### `rustemx overlay <INPUT> --freq-ghz <F> --out <OVERLAY.json>`
Export a `rustlayout.overlay.v1` current-density heatmap overlay directly loadable in `RustLayout` and `RustEDA Studio`.

### `rustemx verify <INPUT.sNp>`
Audit any Touchstone `.sNp` file against hard physical invariants: Reciprocity (`< 1e-6`), Passivity (`sigma_max <= 1 + 1e-7`), and Broadband Causality.
