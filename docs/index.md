---
title: RustEMS
description: "Extract RF networks from layouts and board geometries."
---

# RustEMS

Extract RF networks from layouts and board geometries. Record the solver and stack. The calibration example uses a simulated process corner.

## Scope

The historical v0.2.0 campaign is dated December 22, 2026 in the payload. It ran a v0.1.0 binary with `source_modified=true` and used stored Palace results. The calibration target was a held-out simulated corner. The RF examples demonstrate gradient co-design.

## Read the guides

- [CLI guide](cli.md)
- [Physics](physics.md)
- [KiCad boards](kicad.md)
- [Benchmarks](benchmarks.md)

## Acknowledgments

AWS Palace supplied external solver outputs. KiCad and ngspice provide board and circuit checks. See the [calibration target](../examples/sim2real_ihp_vna/PROVENANCE.md).
