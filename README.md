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

## Scope

<!-- facts:RustEMS -->
The v0.2.0 campaign is dated 2026-12-22 in the payload. It ran `0.1.0` with `source_modified=true` and used stored Palace results. The calibration target was a held-out simulated corner. The RF examples demonstrate gradient co-design.
<!-- /facts:RustEMS -->

Record the solver and stack. The calibration example uses a simulated process corner.

## Quick start

Build the command-line tool from a recursive checkout and inspect its
supported options before selecting a backend or process.

```sh
cargo build --locked --release --bin rustems
target/release/rustems --help
```

## Documentation

- [CLI guide](docs/cli.md)
- [Physics](docs/physics.md)
- [KiCad boards](docs/kicad.md)
- [Benchmarks](docs/benchmarks.md)

## Acknowledgments

AWS Palace supplied external solver outputs. KiCad and ngspice provide board and circuit checks. See the [calibration target](examples/sim2real_ihp_vna/PROVENANCE.md).

## License

See the [Apache license](LICENSE), [project notice](NOTICE) and
[third-party notices](THIRD_PARTY_NOTICES.md).
