<p align="center">
  <img src="docs/assets/rustems-wordmark.svg" alt="RustEMS" width="360">
</p>

# RustEMS

Electromagnetics, implemented in Rust. Extract RF networks from layouts and board geometries.

[Documentation](docs/index.md) · [RustEDA](https://github.com/lab-emi/RustEDA) · [License](LICENSE)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/rustems-banner.svg">
  <img src="docs/assets/rustems-banner.gif" alt="RustEMS workflow for electromagnetics" width="1200">
</picture>

## What it does

RustEMS estimates how a conductor layout behaves at radio frequencies. Define a
geometry, layer stack and ports, then solve for the response across a frequency
sweep. A circuit designer can use the resulting network to study impedance,
insertion loss or coupling before changing a trace or spiral.

## Try it

From this repository, use the pinned Rust toolchain. This command builds the CLI and
shows the available inputs without installing a PDK.

```console
$ cargo run --locked --release --bin rustems -- solve --help
```

Find the arguments for geometry, ports and sweep settings. Use `inspect` to check
the selected conductors and mesh before solving. For a first comparison, keep the
geometry fixed and refine the mesh until the response changes by less than your
stated tolerance.

## Use it with other tools

Read GDSII, a KiCad board or a supported scene description. Export Touchstone data
for a circuit simulator. Check port order, reference impedance and the return path
at each interface. If you fit a SPICE model, compare its response with the original
samples across the entire band where you plan to use it.

## How it is checked

Compare selected structures with an independent solver using the same materials,
boundaries and excitations. Check gradients against finite differences before
adjusting several geometric parameters at once. Preserve the frequency grid and
distinguish a new solver run from a comparison against stored responses.

See the [CLI guide](docs/cli.md) for details.

## Results

<!-- facts:RustEMS -->
The v0.2.0 campaign is dated 2026-12-22 in the payload. It ran `0.1.0` with `source_modified=true` and used stored Palace results. The calibration target was a held-out simulated corner. The RF examples demonstrate gradient co-design.
<!-- /facts:RustEMS -->

## Limits

Material assumptions, mesh resolution and port placement can dominate an error
estimate. A held-out simulated corner tests the fit under that model. It does not
establish agreement with a measured board or fabricated device. Review passivity and
extrapolation before connecting a fitted network to a larger circuit.

## Acknowledgements

AWS Palace supplied external solver outputs. KiCad and ngspice provide board and circuit checks. See the [calibration target](examples/sim2real_ihp_vna/PROVENANCE.md).

## Contribute and license

Include a minimal scene, port definitions, mesh settings and a frequency where the
result differs from the reference. Sign off contributions with `git commit -s`. See
the [Apache license](LICENSE), [project notice](NOTICE) and [third-party
notices](THIRD_PARTY_NOTICES.md).
