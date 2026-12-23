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

### Replaying the generators

Run `python3 -B benchmarks/check_fixture_origins.py` from this repository.
The [check](benchmarks/check_fixture_origins.py) recreates 41 of the 53
fixture files and 11 example files byte for byte in a temporary directory.
It restores the UUID names in use before [the rename](https://github.com/lab-emi/RustEMS/commit/0f0e9109824258755163233abf2ad3ab0ed32ffe).
The example files comprise three inductors and their ports, the bondwire
scene, the launch board, the LNA deck and the detuned filter board and ports.
The LNA deck references external models and responses that require separate
review. Replaying a stack description does not establish material data rights.

Add `--refill` to run the KiCad CLI on eight additional boards. With
KiCad 10.0.8 the saved boards match except for 78 generated identifiers
on empty Datasheet and Description fields. The check compares all other
bytes, including layout coordinates. KiCad warns about legacy zone fill.
Four editor state files remain outside this check.

The saved optimization summaries round some parameters. They do not
reproduce the full precision of the launch port widths or the evolved
filter coordinates. The check excludes both files and all solver responses.

AWS Palace, KiCad and ngspice are external programs. The recorded
campaigns identify the models and conditions used. Do not infer a grant to
redistribute executables, device models or stack data from a result file.
