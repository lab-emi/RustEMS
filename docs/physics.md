# Electromagnetic Physics & Adjoint Formulation

`RustEMX` implements first-principles layered-medium integral-equation physics across two unified tiers sharing one conformal mesh, stackup material model, and analytical reciprocal adjoint engine.

## 1. Stratified Media & Material Models (`rustemx-stack`)

- **Causal Broadband Dielectrics (Djordjevic-Sarkar)**: Models Rogers RO4350B, RO4450F, FR-4, and BEOL SiO₂/Si₃N₄ with Kramers-Kronig causal complex permittivity:
  $$\varepsilon(\omega) = \varepsilon_\infty + \frac{\Delta \varepsilon}{\ln(\omega_{\text{high}}/\omega_{\text{low}})} \ln\!\left(\frac{\omega_{\text{high}} + j\omega}{\omega_{\text{low}} + j\omega}\right)$$
- **Lossy Silicon Substrate**: Captures finite semiconductor bulk conductivity $\sigma_{\text{Si}}$ (e.g., IHP SG13G2 `50 Ohm·cm` / `2.0 S/m` p-Si substrate) in both quasi-static complex image reflections and full-wave TE/TM spectral transmission lines.
- **Conductor Skin Effect & Copper Roughness**: Exact internal conductor surface impedance $Z_s(\omega) = \frac{(1+j)}{\sigma \delta} \coth\!\left(\frac{(1+j)t}{\delta}\right)$ coupled with **Huray Snowball** and **Hammerstad-Jensen** surface roughness correction factors $K_r(\omega)$ so mmWave PCB attenuation matches VNA and 3D FEM references from `1–60 GHz`.

## 2. Tier-1 PEEC & Tier-2 Full-Wave MPIE + DCIM (`rustemx-solver`)

### Stratified-Medium Green's Functions (Michalski-Mosig + DCIM)
For an arbitrary $N$-layer planar dielectric stack with either an infinite PEC bottom ground (`perfect_electric_conductor`) or an open half-space (`open_half_space`), `layered_green.rs` solves the exact spectral-domain TE and TM transmission-line equations for $\tilde{G}_A^{xx}(k_\rho)$, $\tilde{G}_A^{zz}(k_\rho)$, and $\tilde{G}_q(k_\rho)$. Spatial-domain Green's functions are accelerated via a two-level **Discrete Complex Image Method (DCIM)** and smooth radial spline tables verified against direct adaptive Gauss-Kronrod Sommerfeld integration to `< 1e-4` across `1–300 GHz`.

### Complex-Symmetric Mixed-Potential Formulation
Both Tier-1 quasi-static PEEC (`peec.rs`) and Tier-2 retarded full-wave MPIE (`mpie.rs`) assemble a strictly complex-symmetric system:
$$\left(Z_b(\omega) + \frac{1}{j\omega} A^T P(\omega) A\right) I_b = V_b, \qquad Z_{\text{sys}} = Z_{\text{sys}}^T$$
incorporating:
- Analytical $1/R$ singularity extraction for self and overlapping rectangular panels (`rect_autocorr_potential`, `rect_pair_inv_r_exact`),
- Vertical via barrels and 3D cubic-Bézier **JEDEC-4 bondwire arches**,
- Adaptive linear algebra dispatch: direct dense complex LU via CPU `faer` (`Nb < gpu_crossover`), **Apple Metal GPU blocked LU** (`Nb >= gpu_crossover`, `1.93x` verified speedup on `Nb = 2,133` with `1.3e-11` CPU parity), and **3D Pre-Corrected FFT (`pFFT`) + preconditioned GMRES** (`Nb > 2,500`, keeping `25,000+` unknowns under `2 GiB` peak RSS).

## 3. Passivity-Guided AFS & Vector Fitting (`afs.rs`, `vector_fit.rs`)

- **Adaptive Frequency Sampling (AFS)**: Adaptively samples `8–24` frequencies across wide sweeps (e.g. `1–60 GHz`) and reconstructs dense 201-point Touchstone `.sNp` files via rational interpolation while enforcing reciprocity and passivity.
- **Strictly Passive Vector Fitting**: Adaptive-order normalized Gustavsen Vector Fitting with Hamiltonian eigenvalue perturbation enforces passivity over $\omega \in [0, \infty)$ (`max_sv <= 1 + 1e-7`) and exports SPICE `.subckt` netlists achieving `< -50 dB` RMS error and guaranteed late-time `.tran` stability in `RustSpice`.

## 4. Zero-Factorization Analytical Reciprocal Adjoint (`adjoint.rs`)

Exploiting electromagnetic reciprocity ($Z_{\text{sys}} = Z_{\text{sys}}^T$), the exact sensitivity of the $N_p \times N_p$ open-circuit port impedance matrix with respect to **any** layout or stackup parameter $\theta_k$ collapses to a sparse bilinear contraction over ONLY the perturbed mesh elements:
$$\frac{\partial Z_{\text{port}}[q, p]}{\partial \theta_k} = I_{b,q}^T \frac{\partial Z_b}{\partial \theta_k} I_{b,p} + \frac{1}{j\omega} q_q^T \frac{\partial P}{\partial \theta_k} q_p$$
where $I_{b,p}$ and $q_p = e_p - A I_{b,p}$ are already available from the forward solve:
- **Zero extra matrix factorizations** regardless of parameter count $K$ (`< 15%` overhead for 20 simultaneous parameters),
- **Topology-invariant shape derivatives** (`shape_width`, `shape_shift`, `radial_scale`, `via_shift`, `via_radius`, `antipad_radius`, `bondwire_loop_height`) plus exact stackup derivatives (`stackup_eps_r`, `stackup_tan_delta`, `stackup_sigma`, `conductor_roughness`, `conductor_sigma`, `conductor_thickness`),
- Verified to **`<= 1e-5` relative error** (`3.4e-10`–`9.9e-7`) against independent central finite differences,
- Chains directly with `RustSpice --sp-adjoint` ($\partial S_{\text{circuit}} / \partial Y_{\text{EM}}$) via $\partial Y_{\text{EM}} / \partial \theta = -\frac{2}{Z_0} (I + S_{\text{EM}})^{-1} \frac{\partial S_{\text{EM}}}{\partial \theta} (I + S_{\text{EM}})^{-1}$ to **`< 1e-6`** end-to-end circuit gradient accuracy.
