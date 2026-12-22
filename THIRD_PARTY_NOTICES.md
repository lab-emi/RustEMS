# RustEMS third-party notices

Project code is covered by the [Apache License 2.0](LICENSES/Apache-2.0.txt).
Retain [NOTICE](NOTICE) and all applicable upstream notices with copies.
Dependencies and external inputs keep their own terms.

## Electromagnetic examples

The [example register](third-party/inputs.csv) distinguishes layout and
board inputs, stack definitions, simulation exports and Touchstone data.
The Palace files are solver outputs. In particular the
[calibration target](examples/sim2real_ihp_vna/PROVENANCE.md) represents
a held-out simulated process condition. It contains no laboratory VNA
observation. Verify model, material and board data rights before bundling
these examples.

AWS Palace, KiCad and ngspice are external programs. The recorded
campaigns identify the models and conditions used. Do not infer a grant to
redistribute executables, device models or stack data from a result file.
