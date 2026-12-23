# Simulated calibration target for the IHP inductor

[The two-port response](target_corner_palace_o2.s2p) is a simulation.
It contains no VNA measurements. The target uses the
[one-turn TopMetal2 spiral](../../fixtures/ic/ihp_ind_1turn_oct.gds)
and its [ports](../../fixtures/ic/ihp_ind_1turn_oct.ports.json).
The [external runner](../../benchmarks/run_referee.py) used AWS Palace
v0.20.0 through its CLI, with a conformal Gmsh tetrahedral mesh,
second-order Nédélec elements and `--metal-mode 3d`.

The target contains 13 samples from 1 to 61 GHz at 5 GHz intervals.
With the [example's default stride](run_calibrate.py) of three, the
[calibration split](../../crates/rustems-solver/src/calibrate.rs) reserves
16, 31 and 46 GHz. All three are inside the sweep. The other ten
frequencies train the fit.

## Process changes used to create the target

The fit starts from the [nominal stack](nominal_stackup.json). The
simulated target used the following changes.

| Parameter | Nominal | Simulated target |
| --- | ---: | ---: |
| Inter-metal dielectric permittivity `SiO2.eps_r` | 4.10 | 4.75 |
| Dielectric loss tangent `SiO2.tan_delta` | 0.0005 | 0.0045 |
| Oxide thickness `SiO2.thickness` | 15.73 µm | 13.50 µm |
| Top-metal thickness `TopMetal2.thickness` | 3.00 µm | 2.45 µm |
| Surface roughness `TopMetal2.rq_um` (Hammerstad-Jensen) | 0.08 µm | 0.35 µm |
| Silicon conductivity `SiSubstrate.sigma` | 2.0 S/m | 10.0 S/m |

## File history and license

[The original record](https://github.com/lab-emi/RustEMS/blob/7a36d2b5644cbfcaf659dd3d8c5242560fa10816/examples/sim2real_ihp_vna/PROVENANCE.md)
identifies the simulated target as [Apache-2.0](../../LICENSES/Apache-2.0.txt).
[The project rename](https://github.com/lab-emi/RustEMS/commit/0f0e9109824258755163233abf2ad3ab0ed32ffe)
changed only the generator comment in the Touchstone file. The
[input register](../../third-party/inputs.csv) pins the current bytes.
The target's license covers no external tools, PDKs or material data.
