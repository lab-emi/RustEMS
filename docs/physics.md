# Electromagnetic Physics & Adjoint Formulation

`RustEMS v0.2` implements first-principles layered-medium integral-equation physics across two unified, differentiable solver tiers — **3D thick-metal PEEC** and **conformal RWG/rooftop full-wave MPIE + stratified 2D `pFFT`** — sharing one stackup material model, algebraic Hamiltonian passivity engine, and zero-factorization reciprocal adjoint core.

## 1. Stratified Media & Material Models (`rustems-stack`)

- **Causal Broadband Dielectrics (Djordjevic-Sarkar)**: Models Rogers RO4350B, RO4450F, FR-4, and BEOL SiO₂/Si₃N₄ with Kramers-Kronig causal complex permittivity:
  $$\varepsilon(\omega) = \varepsilon_\infty + \frac{\Delta \varepsilon}{\ln(\omega_{\text{high}}/\omega_{\text{low}})} \ln\!\left(\frac{\omega_{\text{high}} + j\omega}{\omega_{\text{low}} + j\omega}\right)$$
- **Lossy Silicon Substrate Eddy & Displacement Currents**: Captures finite semiconductor bulk conductivity $\sigma_{\text{Si}}$ (e.g., IHP SG13G2 `50 Ohm·cm` / `2.0 S/m` p-Si substrate) in both quasi-static complex image reflections and exact spectral TE/TM Sommerfeld Green's functions, including substrate eddy-current resistance via $\text{Im}(G_A^{xx})$ and multi-layer capacitive coupling via $G_q$.
- **Conductor Skin Effect, Volumetric Corner Crowding & Copper Roughness**: Exact internal surface impedance coupled with **Huray Snowball** and **Hammerstad-Jensen** surface roughness correction factors $K_r(\omega)$, plus 2D volumetric `(5×2)` cross-sectional filament bundles resolving corner skin & multi-turn proximity crowding on finite-thickness metals (`3 µm` IC `TopMetal2` and `1 oz` PCB copper).

## 2. Tier-1 3D Thick-Metal PEEC (`peec.rs`)

For electrically compact thick-metal RFIC passives (`span << λ_g`, e.g., spiral inductors, PGS coils, transformers, baluns, and MIM capacitors):

- **3D Surface Charge Enclosure via Exact Equipotential Schur Complement**: Discretizes bottom, top, and exposed vertical sidewalls into 3D rectangular panels (`SurfacePanel`) and condenses them onto equipotential electrical nodes via an exact Schur complement (`P_eff`), capturing finite-thickness turn-to-turn and plate fringing capacitance (`|ΔSRF| = 0.46%–0.65%` vs 3D AWS Palace Order-2).
- **2D `(5×2)` Volumetric Corner-Skin & Proximity Filaments**: Edge-graded horizontal strips (`[8.5%, 16.5%, 50%, 16.5%, 8.5%]`) × 2 vertical rows per longitudinal station resolve high-frequency lateral/vertical current crowding and multi-turn proximity loss without meshing bulk dielectric air volumes (`|ΔQ_peak| = 1.23%–3.66%` on IHP 3T/PGS `3d-solid`, `+0.70%` on 1T `3d-si` / `+19.2%` `3d-solid`; `ΔS21 = 0.0006–0.0015` vs true 3D-solid volumetric AWS Palace Order-2 on evolved 28 GHz LNA coils).
- **Transversely-Fed Pads & 3D Bondwires**: Shapes with ports entering along their short axis automatically retain full 2D `(u, v)` current spreading, coupling seamlessly into 3D cubic-Bézier **JEDEC-4 bondwire arches** and cylindrical vias.
- **Bends**: A trace of constant width is split into straight arms at its bends. Where only the outer side of a bend is chamfered, one extra cell of the same area carries the current around the corner. It counts as one square; a plain right-angle corner has `0.56` and a fully chamfered one `0.72`, so each such bend adds about `0.3–0.4` squares of series resistance.
- **Continuity check**: The mesh has to join everything the drawn metal joins. A signal conductor that would come out in pieces, or overlapping conductors that would not touch, are reported as `EMS_PEEC_DISCONNECTED` instead of being solved as an open circuit.

## 3. Tier-2 Conformal RWG/Rooftop Full-Wave MPIE + Modal WavePort SOC (`rwg_mesh.rs`, `rwg_mpie.rs`, `rwg_pfft.rs`)

For distributed RFIC/mmWave lines, couplers, bandpass filters, and multi-layer KiCad PCBs (`1–110 GHz`):

- **Hybrid Conformal Rooftop + Triangular RWG Mesh**: Rectilinear traces and filled ground planes (including chamfer-normalized KiCad zones with antipad holes) generate structured quadrilateral rooftop basis functions, seamlessly stitched with triangular Rao-Wilton-Glisson (RWG) elements around arbitrary curves, pads, and cylindrical via barrels (`div_s f_n` strictly continuous across edges).
- **Michalski-Mosig Stratified Green's Functions & Hybrid Thick-Dielectric DCIM**: Solves exact spectral TE/TM transmission-line equations for $\tilde{G}_A^{xx}(k_\rho)$, $\tilde{G}_A^{zz}(k_\rho)$, and $\tilde{G}_q(k_\rho)$ with analytical $1/R$ Wilton/quad singularity extraction and hybrid quasi-static image + smooth Sommerfeld radial splines verified to `< 1e-4` across `1–300 GHz`.
- **Modal WavePort Short-Open Calibration (SOC) De-Embedding**: Eliminates lumped-feed parasitic reactance on microstrip/CPW/coupler/filter edge ports, cutting distributed phase error from `7.3°–23.4°` (v0.1) to **`0.16°–1.69°`** (`≤60 GHz`) and **`0.84°`** at `110 GHz`.
- **Stratified Multi-Layer 2D `pFFT` + Block-Jacobi GMRES (`rwg_pfft.rs`)**: Applies exact 2D FFT convolution per `(z_i, z_j)` conductor elevation pair with analytical near-field precorrection (`max |ΔS| = 8.58e-5 < 1e-4` vs dense LU on the `4,234`-unknown `dense_vs_pfft_3k` benchmark; higher-frequency `20–40 GHz` structures can reach `3.6e-4–8.8e-3`), scaling to **16-port 4L KiCad SerDes boards**: `12,188` unknowns in `9.52 s` / `1.02 GiB` RSS (5 GHz) and `14,302` unknowns in `39.63 s` / `1.11 GiB` RSS (51-pt `1–10 GHz` AFS).
- **Adaptive Linear Algebra Dispatch**: Uses CPU `faer` (`Nb < 1500`), **Apple M6 Metal GPU batched simdgroup complex LU + `f64` iterative refinement** (`2.52×–3.28×` vs `8T` CPU at `3.40e-14` relative parity for `N = 1,536–2,560`, `batch = 8`), and stratified 2D `pFFT` + GMRES for large boards (`Nb > 3,200` or `--linear-mode iterative-fast`).

## 4. Greedy AAA AFS & Algebraic Hamiltonian Vector Fitting (`afs.rs`, `vector_fit.rs`)

- **Greedy Nakatsukasa-Sète-Trefethen AAA AFS**: Adaptively selects rational interpolation support points across wide sweeps (`8` solves / `1.28 s` on `ihp_ind_1turn`, `13` solves / `3.10 s` on 4L PCB launch, up to `18` solves / `9.18 s` on `10 mm` microstrip for 201-point sweeps; `5` solves for 51-pt `14,302`-unknown SerDes bus in `39.63 s`).
- **Algebraic Hamiltonian-Passive Vector Fitting**: Normalized Gustavsen Vector Fitting with exact algebraic Hamiltonian matrix eigenvalue passivity testing (`imag_eig_count == 0`) and first-order residue perturbation guarantees $\sigma_{\max}(S(j\omega)) \le 1$ across the entire continuous axis $\omega \in [0, \infty)$ — verified across `11/11` IC/PCB benchmarks (`-50.9` to `-78.7 dB` RMS, `11/11` late-time `100 ns RustSpice .tran` stable) with automatic `EMS_VF_SPARSE_GRID` pole-order capping.

## 5. C1-Smooth Zero-Factorization Reciprocal Adjoints (`adjoint.rs`, `rwg_adjoint.rs`, `calibrate.rs`)

Exploiting electromagnetic reciprocity ($Z_{\text{sys}} = Z_{\text{sys}}^T$), the exact sensitivity of the $N_p \times N_p$ port impedance matrix with respect to **any** layout or stackup parameter $\theta_k$ collapses to a sparse bilinear contraction over ONLY the perturbed mesh elements:
$$\frac{\partial Z_{\text{port}}[q, p]}{\partial \theta_k} = I_{q}^T \frac{\partial Z_b}{\partial \theta_k} I_{p} + \frac{1}{j\omega} q_q^T \frac{\partial P}{\partial \theta_k} q_p$$
using exact Schur-complement 3D panel-charge lifting (`q_panel = L_lift * q_node`) in PEEC and exact smooth rooftop/RWG vertex Jacobians in RWG-MPIE:

- **Zero extra matrix factorizations** regardless of parameter count $K$ (`8.4%` overhead for 20 simultaneous parameters on RWG-MPIE, `< 15%` gate),
- **Verified to `< 1e-5` relative error** against independent central finite differences across 10+ geometric, bondwire, via, antipad, and stackup parameters on both PEEC and RWG-MPIE (including 4-port branch-line couplers and coupled-line BPFs),
- Chains directly with **`RustSpice --sp-adjoint`** to **`2.63e-7`** end-to-end active LNA gradient parity and drives bounded L-BFGS-B **`rustems calibrate`** (`11` iters, `9.58 s`, `-75.4%` holdout RMS reduction).
