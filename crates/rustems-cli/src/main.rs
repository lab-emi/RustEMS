// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Unified `rustems` CLI binary: `inspect`, `solve`, `adjoint`, `cascade`, `fit`,
//! `kicad-edit`, `overlay`, and `bench`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use rusteda_compute::device::DeviceChoice;
use rustems_frontends::{
    KicadEditOp, KicadImportOptions, PortMap, UnfilledZonePolicy, edit_kicad_pcb_file,
    import_gds_scene, import_kicad_pcb,
};
use rustems_geom::{MeshConfig, ResourceLimits, Scene, build_rwg_mesh, crop_scene_to_roi};
use rustems_network::{
    OverlayFrame, STITCH_TOPOLOGY_SCHEMA, StitchTopology, TouchstoneFormat, VectorFitConfig,
    cascade_2port_chain, infer_dc, read_touchstone_file, stitch_networks, vector_fit_network,
    vector_fit_with_dc, verify_physical_invariants, write_touchstone_file,
};
use rustems_solver::{
    AdjointParamKind, AdjointParamSpec, CalibrateConfig, CalibrateParamSpec,
    CalibratedParamSummary, ExecutionDeviceInfo, FdVerificationEntry, FrequencySweep,
    LinearSolverMode, ParamGradientReport, SolveConfig, SolverTier, build_peec_model,
    build_rwg_current_overlay, build_rwg_mpie_mesh, calibrate_scene, solve_peec, solve_scene,
    solve_with_adjoint, verify_adjoint_vs_fd,
};
use rustems_stack::{Stackup, preset_stackup};
use serde::Serialize;

const AFTER_HELP: &str = "\
Getting Started:
  # Inspect a GDSII, KiCad .kicad_pcb, or canonical rustems.scene.v1 file:
  rustems inspect fixtures/pcb/ro4350b_gcpw.kicad_pcb --format json

  # Cascade multi-port Touchstone blocks (e.g. Palace connector + PCB + IC):
  rustems cascade conn.s2p pcb.s2p ic.s2p --out system.s2p --format json

  # Fit a strictly passive broadband SPICE macromodel from Touchstone:
  rustems fit passive.s2p --out-spice passive.sp --poles 8 --format json

  # Format-preserving KiCad PCB geometry edit:
  rustems kicad-edit board.kicad_pcb --ops edits.json --out board_opt.kicad_pcb --format json";

/// Compute device selector (`--device`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CliDevice {
    Auto,
    Cpu,
    Gpu,
    Metal,
    Cuda,
}

impl CliDevice {
    fn resolve(cli: Option<Self>) -> DeviceChoice {
        if let Some(d) = cli {
            return match d {
                Self::Auto => DeviceChoice::Auto,
                Self::Cpu => DeviceChoice::Cpu,
                Self::Gpu => DeviceChoice::Gpu,
                Self::Metal => DeviceChoice::Metal,
                Self::Cuda => DeviceChoice::Cuda,
            };
        }
        match std::env::var("RUSTEDA_DEVICE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("cpu") => DeviceChoice::Cpu,
            Some("gpu") => DeviceChoice::Gpu,
            Some("metal" | "mps") => DeviceChoice::Metal,
            Some("cuda" | "cuda-native") => DeviceChoice::Cuda,
            _ => DeviceChoice::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    #[default]
    Text,
    Json,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum CliTier {
    #[default]
    Auto,
    Peec,
    FullWave,
}

impl From<CliTier> for SolverTier {
    fn from(value: CliTier) -> Self {
        match value {
            CliTier::Auto => Self::Auto,
            CliTier::Peec => Self::Peec,
            CliTier::FullWave => Self::FullWave,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum CliLinearMode {
    #[default]
    Auto,
    DenseLu,
    IterativeFast,
}

impl From<CliLinearMode> for LinearSolverMode {
    fn from(value: CliLinearMode) -> Self {
        match value {
            CliLinearMode::Auto => Self::Auto,
            CliLinearMode::DenseLu => Self::DenseLu,
            CliLinearMode::IterativeFast => Self::IterativeFast,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "rustems",
    version,
    about = "Pure-Rust 2.5D/3D layered-medium EM extraction & differentiable sensitivity engine for RFICs and KiCad PCBs",
    after_help = AFTER_HELP
)]
struct Cli {
    /// Compute accelerator (`auto`, `cpu`, `gpu`, `metal`, `cuda`; default `auto`, honors `$RUSTEDA_DEVICE`).
    #[arg(long, value_enum, global = true)]
    device: Option<CliDevice>,

    /// Number of Rayon worker threads (`0` = all logical CPUs).
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,

    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = OutputFormat::Text, global = true)]
    format: OutputFormat,

    /// Include wall-clock timing in `rusteda.v1` JSON (`wall_ms` is `null` by default for determinism).
    #[arg(long, global = true)]
    timing: bool,

    /// Suppress informational output.
    #[arg(short, long, global = true)]
    quiet: bool,

    /// Verbose diagnostics on stderr.
    #[arg(short, long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Parse, validate, optionally ROI-crop, and mesh a GDSII, KiCad `.kicad_pcb`, or scene JSON.
    Inspect {
        /// Input `.gds`, `.gds.gz`, `.kicad_pcb`, or `.scene.json` file.
        input: PathBuf,
        /// Stackup preset name (`ihp-sg13g2`, `ro4350b-2l`, ...) or path to custom stackup JSON.
        #[arg(long)]
        stackup: Option<String>,
        /// Optional GDS top cell name.
        #[arg(long)]
        top_cell: Option<String>,
        /// Optional external port map JSON (`rustems.ports.v1`).
        #[arg(long)]
        ports: Option<PathBuf>,
        /// Optional ROI halo in micrometers around ports/signal nets.
        #[arg(long)]
        roi_halo_um: Option<f64>,
        /// Optional target mesh edge length in micrometers.
        #[arg(long)]
        max_edge_um: Option<f64>,
        /// Optional output path to write canonical `rustems.scene.v1` JSON.
        #[arg(long)]
        out_scene: Option<PathBuf>,
        /// Maximum allowed unknowns (resource cap).
        #[arg(long, default_value_t = 100_000)]
        max_unknowns: usize,
        /// Maximum allowed polygons (resource cap).
        #[arg(long, default_value_t = 250_000)]
        max_polygons: usize,
    },

    /// Cascade a sequence of 2-port Touchstone `.s2p` networks via exact Redheffer star-product.
    Cascade {
        /// Ordered list of Touchstone `.s2p` files to cascade.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output Touchstone `.s2p` path.
        #[arg(long)]
        out: PathBuf,
        /// Emit Touchstone v2.0 header.
        #[arg(long)]
        v2: bool,
    },

    /// Stitch arbitrary N-port Touchstone `.sNp` networks via wave-domain junction scattering
    /// (`rustems.stitch.v1`).
    Stitch {
        /// Topology JSON file (`rustems.stitch.v1`).
        #[arg(long)]
        topology: PathBuf,
        /// Output Touchstone `.sKp` path.
        #[arg(long)]
        out: PathBuf,
        /// Optional override for common reference impedance in ohms.
        #[arg(long)]
        z0: Option<f64>,
        /// Emit Touchstone v2.0 header.
        #[arg(long)]
        v2: bool,
    },

    /// Fit a strictly passive broadband rational SPICE `.subckt` macromodel via Vector Fitting.
    Fit {
        /// Input Touchstone `.sNp` file.
        input: PathBuf,
        /// Output SPICE `.subckt` file path.
        #[arg(long)]
        out_spice: PathBuf,
        /// Subcircuit name.
        #[arg(long, default_value = "ems_macro")]
        subckt: String,
        /// Maximum rational order, starting at one pole.
        #[arg(long, default_value_t = 8)]
        poles: usize,
        /// Vector Fitting pole-relocation iterations.
        #[arg(long, default_value_t = 8)]
        iterations: usize,
        /// Touchstone file with a measured real DC S matrix as its first sample.
        #[arg(long, conflicts_with = "dc_enforce")]
        dc_s: Option<PathBuf>,
        /// Force low-frequency DC extrapolation even for narrow-band input.
        #[arg(long)]
        dc_enforce: bool,
    },

    /// Apply format-preserving parametric geometry edits to a KiCad `.kicad_pcb` file.
    #[command(visible_alias = "backannotate")]
    KicadEdit {
        /// Input `.kicad_pcb` file.
        input: PathBuf,
        /// JSON file containing an array of `KicadEditOp` operations.
        #[arg(long)]
        ops: PathBuf,
        /// Output `.kicad_pcb` path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Extract broadband N-port S-parameters (`.sNp`), optional SPICE macromodel, and overlays.
    Solve {
        /// Input `.gds`, `.gds.gz`, `.kicad_pcb`, or `.scene.json` file.
        input: PathBuf,
        /// Stackup preset name (`ihp-sg13g2`, `ro4350b-2l`, ...) or path to custom stackup JSON.
        #[arg(long)]
        stackup: Option<String>,
        /// Optional GDS top cell name.
        #[arg(long)]
        top_cell: Option<String>,
        /// Optional external port map JSON (`rustems.ports.v1`).
        #[arg(long)]
        ports: Option<PathBuf>,
        /// Optional ROI halo in micrometers around ports/signal nets.
        #[arg(long)]
        roi_halo_um: Option<f64>,
        /// Solver tier (`peec`, `full-wave`, or `auto`).
        #[arg(long, value_enum, default_value_t = CliTier::Auto)]
        tier: CliTier,
        /// Start frequency in GHz.
        #[arg(long, default_value_t = 1.0)]
        f_start_ghz: f64,
        /// Stop frequency in GHz.
        #[arg(long, default_value_t = 30.0)]
        f_stop_ghz: f64,
        /// Number of frequency sweep points.
        #[arg(long, default_value_t = 30)]
        points: usize,
        /// Enable Adaptive Frequency Sampling (AFS) rational sweep acceleration.
        #[arg(long)]
        afs: bool,
        /// Optional target mesh edge/segment length in micrometers.
        #[arg(long)]
        max_edge_um: Option<f64>,
        /// Minimum dense matrix dimension before offloading to Apple Metal GPU (`default: 1500`).
        #[arg(long, default_value_t = 1500)]
        gpu_crossover: usize,
        /// Unknown count above which `auto` switches to matrix-free stratified 2D pFFT (`default: 2500`).
        #[arg(long, default_value_t = 2500)]
        iterative_threshold: usize,
        /// Linear algebra solver mode (`auto`, `dense-lu`, `iterative-fast`).
        #[arg(long, value_enum, default_value_t = CliLinearMode::Auto)]
        linear_mode: CliLinearMode,
        /// Output Touchstone `.sNp` file path.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit Touchstone v2.0 header.
        #[arg(long)]
        v2: bool,
        /// Optional output path to write a `rustlayout.overlay.v1` current-density JSON heatmap.
        #[arg(long)]
        out_overlay: Option<PathBuf>,
        /// Optional output path to write a strictly passive Vector-Fitted SPICE `.subckt`.
        #[arg(long)]
        out_spice: Option<PathBuf>,
        /// Maximum allowed unknowns (resource cap).
        #[arg(long, default_value_t = 100_000)]
        max_unknowns: usize,
    },

    /// Export a `rustlayout.overlay.v1` current-density heatmap overlay for an input layout.
    Overlay {
        /// Input `.gds`, `.gds.gz`, `.kicad_pcb`, or `.scene.json` file.
        input: PathBuf,
        /// Stackup preset name or path to custom stackup JSON.
        #[arg(long)]
        stackup: Option<String>,
        /// Optional GDS top cell name.
        #[arg(long)]
        top_cell: Option<String>,
        /// Optional external port map JSON (`rustems.ports.v1`).
        #[arg(long)]
        ports: Option<PathBuf>,
        /// Excitation frequency in GHz for the current-density snapshot.
        #[arg(long, default_value_t = 10.0)]
        freq_ghz: f64,
        /// Optional comma-separated list of frequencies in GHz to emit multi-frequency `frames`
        /// inside the overlay JSON (primary `heatmap` uses the first frequency).
        #[arg(long, value_delimiter = ',')]
        freqs_ghz: Vec<f64>,
        /// Also emit per-conductor-layer `frames` (e.g. `TopMetal2`, `TopMetal1`, `Metal1`).
        #[arg(long)]
        per_layer: bool,
        /// Output `rustlayout.overlay.v1` JSON path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Compute analytical reciprocal adjoint sensitivities (`dS/dp`, `dL/dp`, `dQ/dp`, `dSRF/dp`,
    /// `dZ0/dp`, `dLoss/dp`) with zero extra matrix factorizations and optional `--verify-fd`.
    Adjoint {
        /// Input `.gds`, `.gds.gz`, `.kicad_pcb`, or `.scene.json` file.
        input: PathBuf,
        /// Parameter specification JSON file (`rustems.params.v1`).
        #[arg(long)]
        params: PathBuf,
        /// Stackup preset name or path to custom stackup JSON.
        #[arg(long)]
        stackup: Option<String>,
        /// Optional GDS top cell name.
        #[arg(long)]
        top_cell: Option<String>,
        /// Optional external port map JSON (`rustems.ports.v1`).
        #[arg(long)]
        ports: Option<PathBuf>,
        /// Optional ROI halo in micrometers around ports/signal nets.
        #[arg(long)]
        roi_halo_um: Option<f64>,
        /// Solver tier (`peec`, `full-wave`, or `auto`).
        #[arg(long, value_enum, default_value_t = CliTier::FullWave)]
        tier: CliTier,
        /// Start frequency in GHz.
        #[arg(long, default_value_t = 1.0)]
        f_start_ghz: f64,
        /// Stop frequency in GHz.
        #[arg(long, default_value_t = 30.0)]
        f_stop_ghz: f64,
        /// Number of frequency sweep points.
        #[arg(long, default_value_t = 5)]
        points: usize,
        /// Optional target mesh edge/segment length in micrometers.
        #[arg(long)]
        max_edge_um: Option<f64>,
        /// Optional output JSON file path for gradient tensor.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional output Touchstone `.sNp` file path from the forward solve.
        #[arg(long)]
        out_touchstone: Option<PathBuf>,
        /// Cross-check every adjoint gradient against an independent central finite-difference oracle.
        #[arg(long)]
        verify_fd: bool,
        /// Relative error tolerance for `--verify-fd`.
        #[arg(long, default_value_t = 1.0e-5)]
        fd_tol: f64,
    },

    /// Verify physical invariants (Reciprocity, Passivity, Causality) of a Touchstone `.sNp` file.
    Verify {
        /// Input Touchstone `.sNp` file.
        input: PathBuf,
    },

    /// Calibrate stackup/material/geometry parameters against measured VNA or foundry Touchstone
    /// S-parameters via adjoint-driven bounded L-BFGS-B with train/holdout frequency splitting.
    Calibrate {
        /// Input `.gds`, `.gds.gz`, `.kicad_pcb`, or `.scene.json` file.
        input: PathBuf,
        /// Target measured or foundry reference Touchstone `.sNp` file.
        #[arg(long)]
        target: PathBuf,
        /// Bounded calibration parameter spec JSON (`rustems.calibrate.v1`).
        #[arg(long)]
        params: PathBuf,
        /// Stackup preset name or path to nominal custom stackup JSON.
        #[arg(long)]
        stackup: Option<String>,
        /// Optional GDS top cell name.
        #[arg(long)]
        top_cell: Option<String>,
        /// Optional external port map JSON (`rustems.ports.v1`).
        #[arg(long)]
        ports: Option<PathBuf>,
        /// Optional ROI halo in micrometers around ports/signal nets.
        #[arg(long)]
        roi_halo_um: Option<f64>,
        /// Solver tier (`peec`, `full-wave`, or `auto`).
        #[arg(long, value_enum, default_value_t = CliTier::FullWave)]
        tier: CliTier,
        /// Optional target mesh edge/segment length in micrometers.
        #[arg(long)]
        max_edge_um: Option<f64>,
        /// Maximum bounded L-BFGS-B iterations (`default: 25`).
        #[arg(long, default_value_t = 25)]
        max_iters: usize,
        /// Periodic holdout frequency stride (`default: 3`; `0` disables automatic holdout).
        #[arg(long, default_value_t = 3)]
        holdout_every: usize,
        /// Optional comma-separated 0-based target frequency indices reserved for blind holdout.
        #[arg(long)]
        holdout_indices: Option<String>,
        /// Smooth Huber loss threshold (`0.0` = pure L2).
        #[arg(long, default_value_t = 0.15)]
        huber_delta: f64,
        /// Output calibrated stackup JSON file path.
        #[arg(long)]
        out_stackup: PathBuf,
        /// Optional output calibrated scene JSON file path.
        #[arg(long)]
        out_scene: Option<PathBuf>,
    },
}

/// Deterministic `rusteda.v1` JSON output envelope.
#[derive(Debug, Serialize)]
struct Envelope<T: Serialize> {
    schema: &'static str,
    ok: bool,
    status: &'static str,
    command: &'static str,
    device: ExecutionDeviceInfo,
    wall_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    payload: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diagnostic: Option<DiagnosticPayload>,
}

#[derive(Debug, Serialize)]
struct DiagnosticPayload {
    code: String,
    message: String,
}

#[derive(Debug, Serialize)]
struct InspectPayload {
    scene_name: String,
    stackup: String,
    conductors: usize,
    vias: usize,
    bondwires: usize,
    ports: usize,
    mesh_vertices: usize,
    mesh_triangles: usize,
    mesh_rwg_edges: usize,
    mesh_wire_segments: usize,
    total_unknowns: usize,
}

#[derive(Debug, Serialize)]
struct CascadePayload {
    blocks_cascaded: usize,
    num_ports: usize,
    num_frequencies: usize,
    out_path: String,
    invariants: rustems_network::PhysicalInvariantReport,
}

#[derive(Debug, Serialize)]
struct FitPayload {
    num_ports: usize,
    poles: usize,
    rms_error: f64,
    rms_error_db: f64,
    max_broadband_sv: f64,
    passive: bool,
    hamiltonian_passive: bool,
    imag_eig_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    sparse_grid_warning: Option<String>,
    out_spice: String,
}

impl FitPayload {
    fn from_model(model: &rustems_network::RationalModel, path: &Path) -> Self {
        Self {
            num_ports: model.num_ports,
            poles: model.poles.len(),
            rms_error: model.rms_error,
            rms_error_db: 20.0 * model.rms_error.max(1e-15).log10(),
            max_broadband_sv: model.max_broadband_sv,
            passive: model.hamiltonian_passive
                && model.max_broadband_sv <= 1.0 + rustems_network::PASSIVITY_TOL,
            hamiltonian_passive: model.hamiltonian_passive,
            imag_eig_count: model.imag_eig_count,
            sparse_grid_warning: model.sparse_grid_warning.clone(),
            out_spice: path.display().to_string(),
        }
    }
}

fn print_transformer(metrics: &Option<rustems_network::TransformerMetrics>) {
    if let Some(m) = metrics {
        println!(
            "transformer {}",
            serde_json::to_string(m).expect("serializable metrics")
        );
    }
}

#[derive(Debug, Serialize)]
struct AdjointPayload {
    scene_name: String,
    tier: String,
    num_ports: usize,
    num_frequencies: usize,
    num_parameters: usize,
    num_nodes: usize,
    num_branches: usize,
    forward_wall_ms: Option<f64>,
    adjoint_wall_ms: Option<f64>,
    overhead_pct: Option<f64>,
    out_path: Option<String>,
    gradients: Vec<ParamGradientReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fd_verification: Option<Vec<FdVerificationEntry>>,
}

#[derive(Debug, Serialize)]
struct VerifyPayload {
    #[serde(flatten)]
    invariants: rustems_network::PhysicalInvariantReport,
    #[serde(flatten)]
    transformer: Option<rustems_network::TransformerMetrics>,
}

#[derive(Debug, Serialize)]
struct SolvePayload {
    #[serde(flatten)]
    transformer: Option<rustems_network::TransformerMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector_fit: Option<FitPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dc_s: Option<Vec<f64>>,
    scene_name: String,
    tier: String,
    num_ports: usize,
    num_frequencies: usize,
    actual_freq_solves: usize,
    afs_used: bool,
    iterative_pfft_used: bool,
    num_nodes: usize,
    num_branches: usize,
    out_touchstone: Option<String>,
    out_overlay: Option<String>,
    out_spice: Option<String>,
    invariants: rustems_network::PhysicalInvariantReport,
    l_low_freq_nh: Option<f64>,
    r_low_freq_ohm: Option<f64>,
    q_peak: Option<f64>,
    q_peak_freq_ghz: Option<f64>,
    srf_ghz: Option<f64>,
}

#[derive(Debug, Serialize)]
struct OverlayPayload {
    scene_name: String,
    freq_ghz: f64,
    tiles: usize,
    markers: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    frames: usize,
    out_path: String,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Serialize)]
struct KicadEditPayload {
    edits_applied: usize,
    bytes_before: usize,
    bytes_after: usize,
    out_path: String,
}

#[derive(Debug, Serialize)]
struct CalibratePayload {
    scene_name: String,
    converged: bool,
    iterations: usize,
    train_frequencies: usize,
    holdout_frequencies: usize,
    train_rms_before: f64,
    train_rms_after: f64,
    holdout_rms_before: f64,
    holdout_rms_after: f64,
    holdout_rms_reduction_pct: f64,
    out_stackup: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    out_scene: Option<String>,
    parameters: Vec<CalibratedParamSummary>,
}

fn load_stackup_arg(arg: &str) -> Result<Stackup, (String, String)> {
    let p = Path::new(arg);
    if p.is_file() {
        Stackup::load_json(p).map_err(|e| ("EMS_STACK_ERROR".into(), e.to_string()))
    } else {
        preset_stackup(arg).map_err(|e| ("EMS_STACK_ERROR".into(), e.to_string()))
    }
}

fn load_scene_input(
    input: &Path,
    stackup_arg: Option<&str>,
    top_cell: Option<&str>,
    ports_path: Option<&Path>,
    limits: &ResourceLimits,
) -> Result<Scene, (String, String)> {
    let name = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".kicad_pcb") {
        let stackup_override = match stackup_arg {
            Some(s) => Some(load_stackup_arg(s)?),
            None => None,
        };
        let port_map = match ports_path {
            Some(p) => {
                Some(PortMap::load_json(p).map_err(|e| (e.code().to_owned(), e.to_string()))?)
            }
            None => None,
        };
        let opts = KicadImportOptions {
            stackup_override,
            port_map,
            unfilled_zone_policy: UnfilledZonePolicy::StrictError,
            arc_chord_tol_nm: None,
            default_roughness: None,
        };
        import_kicad_pcb(input, &opts, limits).map_err(|e| (e.code().to_owned(), e.to_string()))
    } else if name.ends_with(".gds") || name.ends_with(".gds.gz") || name.ends_with(".oas") {
        let stackup = load_stackup_arg(stackup_arg.unwrap_or("ihp-sg13g2"))?;
        let explicit_ports = match ports_path {
            Some(p) => {
                let pm = PortMap::load_json(p).map_err(|e| (e.code().to_owned(), e.to_string()))?;
                Some(
                    pm.to_coordinate_ports()
                        .map_err(|e| (e.code().to_owned(), e.to_string()))?,
                )
            }
            None => None,
        };
        import_gds_scene(input, top_cell, stackup, explicit_ports, limits)
            .map_err(|e| (e.code().to_owned(), e.to_string()))
    } else {
        Scene::load_json(input, limits).map_err(|e| ("EMS_SCENE_ERROR".into(), e.to_string()))
    }
}

fn emit_json<T: Serialize>(env: &Envelope<T>) {
    if let Ok(text) = serde_json::to_string_pretty(env) {
        println!("{text}");
    }
}

fn main() -> ExitCode {
    let t0 = Instant::now();
    let cli = Cli::parse();

    if cli.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global();
    }

    let device_choice = CliDevice::resolve(cli.device);

    match cli.command {
        Commands::Inspect {
            input,
            stackup,
            top_cell,
            ports,
            roi_halo_um,
            max_edge_um,
            out_scene,
            max_unknowns,
            max_polygons,
        } => {
            let limits = ResourceLimits {
                max_unknowns,
                max_polygons,
                ..ResourceLimits::default()
            };
            match load_scene_input(
                &input,
                stackup.as_deref(),
                top_cell.as_deref(),
                ports.as_deref(),
                &limits,
            ) {
                Ok(mut scene) => {
                    if let Some(halo_um) = roi_halo_um {
                        scene = crop_scene_to_roi(&scene, &[], (halo_um * 1000.0).round() as i64);
                    }
                    if let Some(out_p) = &out_scene {
                        if let Err(e) = scene.save_json(out_p) {
                            return fail_with(
                                cli.format,
                                "inspect",
                                device_choice,
                                cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                                "EMS_IO_ERROR",
                                &e.to_string(),
                                ExitCode::from(2),
                            );
                        }
                    }
                    let mesh_cfg = MeshConfig {
                        max_edge_m: max_edge_um.map_or(0.0, |u| u * 1.0e-6),
                        ..MeshConfig::default()
                    };
                    match build_rwg_mesh(&scene, &mesh_cfg, &limits) {
                        Ok(mesh) => {
                            let dev = ExecutionDeviceInfo::resolve(
                                device_choice,
                                mesh.num_unknowns(),
                                768,
                            );
                            let payload = InspectPayload {
                                scene_name: scene.name.clone(),
                                stackup: scene.stackup.name.clone(),
                                conductors: scene.conductors.len(),
                                vias: scene.vias.len(),
                                bondwires: scene.bondwires.len(),
                                ports: scene.ports.len(),
                                mesh_vertices: mesh.vertices.len(),
                                mesh_triangles: mesh.triangles.len(),
                                mesh_rwg_edges: mesh.edges.len(),
                                mesh_wire_segments: mesh.wire_segments.len(),
                                total_unknowns: mesh.num_unknowns(),
                            };
                            let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                            match cli.format {
                                OutputFormat::Json => emit_json(&Envelope {
                                    schema: "rusteda.v1",
                                    ok: true,
                                    status: "ok",
                                    command: "inspect",
                                    device: dev,
                                    wall_ms,
                                    payload: Some(payload),
                                    diagnostic: None,
                                }),
                                OutputFormat::Text if !cli.quiet => {
                                    println!(
                                        "scene={} stackup={} conductors={} vias={} ports={} tris={} rwg_edges={} unknowns={}",
                                        payload.scene_name,
                                        payload.stackup,
                                        payload.conductors,
                                        payload.vias,
                                        payload.ports,
                                        payload.mesh_triangles,
                                        payload.mesh_rwg_edges,
                                        payload.total_unknowns
                                    );
                                }
                                OutputFormat::Text => {}
                            }
                            ExitCode::SUCCESS
                        }
                        Err(e) => fail_with(
                            cli.format,
                            "inspect",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            "EMS_MESH_ERROR",
                            &e.to_string(),
                            ExitCode::from(2),
                        ),
                    }
                }
                Err((code, msg)) => fail_with(
                    cli.format,
                    "inspect",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    &code,
                    &msg,
                    ExitCode::from(2),
                ),
            }
        }
        Commands::Stitch {
            topology,
            out,
            z0,
            v2,
        } => {
            let raw = match fs::read_to_string(&topology) {
                Ok(s) => s,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "stitch",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_STITCH_IO",
                        &format!("{}: {e}", topology.display()),
                        ExitCode::from(2),
                    );
                }
            };
            let topo: StitchTopology = match serde_json::from_str(&raw) {
                Ok(t) => t,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "stitch",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_STITCH_PARSE",
                        &format!("invalid stitch topology: {e}"),
                        ExitCode::from(2),
                    );
                }
            };
            if topo.schema != STITCH_TOPOLOGY_SCHEMA {
                return fail_with(
                    cli.format,
                    "stitch",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_STITCH_SCHEMA",
                    &format!(
                        "expected schema '{STITCH_TOPOLOGY_SCHEMA}', got '{}'",
                        topo.schema
                    ),
                    ExitCode::from(2),
                );
            }
            let base_dir = topology.parent().unwrap_or_else(|| Path::new("."));
            let mut loaded = Vec::with_capacity(topo.blocks.len());
            for blk in &topo.blocks {
                let p = Path::new(&blk.file);
                let resolved = if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    base_dir.join(p)
                };
                match read_touchstone_file(&resolved) {
                    Ok(n) => loaded.push(n),
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "stitch",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            "EMS_TOUCHSTONE_ERROR",
                            &format!("block '{}' ({}): {e}", blk.name, resolved.display()),
                            ExitCode::from(2),
                        );
                    }
                }
            }
            let refs: Vec<&_> = loaded.iter().collect();
            match stitch_networks(&topo, &refs, z0).and_then(|net| {
                let inv = verify_physical_invariants(&net)?;
                write_touchstone_file(&out, &net, TouchstoneFormat::Ri, v2)?;
                Ok((net, inv))
            }) {
                Ok((stitched, inv)) => {
                    let ok = inv.passed;
                    let dev = ExecutionDeviceInfo::resolve(device_choice, stitched.num_ports, 768);
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    let payload = CascadePayload {
                        blocks_cascaded: loaded.len(),
                        num_ports: stitched.num_ports,
                        num_frequencies: stitched.frequencies_hz.len(),
                        out_path: out.display().to_string(),
                        invariants: inv,
                    };
                    if cli.format == OutputFormat::Json {
                        emit_json(&Envelope {
                            schema: "rusteda.v1",
                            ok,
                            status: if ok { "ok" } else { "invariant_failed" },
                            command: "stitch",
                            device: dev,
                            wall_ms,
                            payload: Some(payload),
                            diagnostic: None,
                        });
                    } else if !cli.quiet {
                        println!(
                            "stitched {} blocks -> {} ({} ports, {} freqs, passive={}, reciprocal={})",
                            payload.blocks_cascaded,
                            payload.out_path,
                            payload.num_ports,
                            payload.num_frequencies,
                            payload.invariants.passive,
                            payload.invariants.reciprocal
                        );
                    }
                    if ok {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => fail_with(
                    cli.format,
                    "stitch",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_STITCH_ERROR",
                    &e.to_string(),
                    ExitCode::from(2),
                ),
            }
        }
        Commands::Cascade { inputs, out, v2 } => {
            let mut nets = Vec::with_capacity(inputs.len());
            for p in &inputs {
                match read_touchstone_file(p) {
                    Ok(n) => nets.push(n),
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "cascade",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            "EMS_TOUCHSTONE_ERROR",
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                }
            }
            let refs: Vec<&_> = nets.iter().collect();
            match cascade_2port_chain(&refs, None).and_then(|c| {
                let inv = verify_physical_invariants(&c)?;
                write_touchstone_file(&out, &c, TouchstoneFormat::Ri, v2)?;
                Ok((c, inv))
            }) {
                Ok((cascaded, inv)) => {
                    let ok = inv.passed;
                    let dev = ExecutionDeviceInfo::resolve(device_choice, 2, 768);
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    let payload = CascadePayload {
                        blocks_cascaded: inputs.len(),
                        num_ports: cascaded.num_ports,
                        num_frequencies: cascaded.frequencies_hz.len(),
                        out_path: out.display().to_string(),
                        invariants: inv,
                    };
                    if cli.format == OutputFormat::Json {
                        emit_json(&Envelope {
                            schema: "rusteda.v1",
                            ok,
                            status: if ok { "ok" } else { "invariant_failed" },
                            command: "cascade",
                            device: dev,
                            wall_ms,
                            payload: Some(payload),
                            diagnostic: None,
                        });
                    } else if !cli.quiet {
                        println!(
                            "cascaded {} blocks -> {} ({} freqs, passive={}, reciprocal={})",
                            payload.blocks_cascaded,
                            payload.out_path,
                            payload.num_frequencies,
                            payload.invariants.passive,
                            payload.invariants.reciprocal
                        );
                    }
                    if ok {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => fail_with(
                    cli.format,
                    "cascade",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_CASCADE_ERROR",
                    &e.to_string(),
                    ExitCode::from(2),
                ),
            }
        }
        Commands::Fit {
            input,
            out_spice,
            subckt,
            poles,
            iterations,
            dc_s,
            dc_enforce,
        } => {
            let cfg = VectorFitConfig {
                num_poles: poles,
                iterations,
                ..VectorFitConfig::default()
            };
            match read_touchstone_file(&input).and_then(|net| {
                let model = if let Some(path) = dc_s {
                    let measured = read_touchstone_file(&path)?;
                    if measured.z0_ohm != net.z0_ohm || measured.s_matrices.is_empty() {
                        return Err(rustems_network::NetworkError::Coded {
                            code: "EMS_VF_DC",
                            message: "DC reference impedances must match input".into(),
                        });
                    }
                    vector_fit_with_dc(&net, &cfg, &measured.s_matrices[0])?
                } else if dc_enforce {
                    vector_fit_with_dc(&net, &cfg, &infer_dc(&net)?)?
                } else {
                    vector_fit_network(&net, &cfg)?
                };
                let sp = model.to_spice_subckt(&subckt)?;
                fs::write(&out_spice, sp).map_err(|source| rustems_network::NetworkError::Io {
                    path: out_spice.display().to_string(),
                    source,
                })?;
                Ok(model)
            }) {
                Ok(model) => {
                    let passive = model.max_broadband_sv <= 1.0 + rustems_network::PASSIVITY_TOL
                        && model.hamiltonian_passive;
                    let dev = ExecutionDeviceInfo::resolve(device_choice, poles, 768);
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    let payload = FitPayload::from_model(&model, &out_spice);
                    if cli.format == OutputFormat::Json {
                        emit_json(&Envelope {
                            schema: "rusteda.v1",
                            ok: passive,
                            status: if passive { "ok" } else { "invariant_failed" },
                            command: "fit",
                            device: dev,
                            wall_ms,
                            payload: Some(payload),
                            diagnostic: None,
                        });
                    } else if !cli.quiet {
                        println!(
                            "vector-fit {} -> {} ({} poles, rms={:.2} dB, max_sv={:.8}, hamiltonian_passive={}, imag_eigs={})",
                            input.display(),
                            payload.out_spice,
                            payload.poles,
                            payload.rms_error_db,
                            payload.max_broadband_sv,
                            payload.hamiltonian_passive,
                            payload.imag_eig_count,
                        );
                    }
                    if passive {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => fail_with(
                    cli.format,
                    "fit",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_VF_ERROR",
                    &e.to_string(),
                    ExitCode::from(2),
                ),
            }
        }
        Commands::KicadEdit { input, ops, out } => {
            let ops_res: Result<Vec<KicadEditOp>, String> = fs::read_to_string(&ops)
                .map_err(|e| e.to_string())
                .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()));
            match ops_res.and_then(|op_list| {
                edit_kicad_pcb_file(&input, &out, &op_list).map_err(|e| e.to_string())
            }) {
                Ok(receipt) => {
                    let dev = ExecutionDeviceInfo::resolve(device_choice, 1, 768);
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    let payload = KicadEditPayload {
                        edits_applied: receipt.edits_applied,
                        bytes_before: receipt.bytes_before,
                        bytes_after: receipt.bytes_after,
                        out_path: out.display().to_string(),
                    };
                    if cli.format == OutputFormat::Json {
                        emit_json(&Envelope {
                            schema: "rusteda.v1",
                            ok: true,
                            status: "ok",
                            command: "kicad-edit",
                            device: dev,
                            wall_ms,
                            payload: Some(payload),
                            diagnostic: None,
                        });
                    } else if !cli.quiet {
                        println!(
                            "kicad-edit applied {} edits -> {}",
                            payload.edits_applied, payload.out_path
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(msg) => fail_with(
                    cli.format,
                    "kicad-edit",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_KICAD_EDIT_ERROR",
                    &msg,
                    ExitCode::from(2),
                ),
            }
        }
        Commands::Solve {
            input,
            stackup,
            top_cell,
            ports,
            roi_halo_um,
            tier,
            f_start_ghz,
            f_stop_ghz,
            points,
            afs,
            max_edge_um,
            gpu_crossover,
            iterative_threshold,
            linear_mode,
            out,
            v2,
            out_overlay,
            out_spice,
            max_unknowns,
        } => {
            let limits = ResourceLimits {
                max_unknowns,
                ..ResourceLimits::default()
            };
            let mut scene = match load_scene_input(
                &input,
                stackup.as_deref(),
                top_cell.as_deref(),
                ports.as_deref(),
                &limits,
            ) {
                Ok(s) => s,
                Err((code, msg)) => {
                    return fail_with(
                        cli.format,
                        "solve",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        &code,
                        &msg,
                        ExitCode::from(2),
                    );
                }
            };
            if scene.ports.is_empty() {
                return fail_with(
                    cli.format,
                    "solve",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_NO_PORTS",
                    "scene contains no resolved EM ports; supply an explicit `--ports <file.json>` (rustems.ports.v1)",
                    ExitCode::from(2),
                );
            }
            if let Some(halo_um) = roi_halo_um {
                let halo_nm = (halo_um * 1000.0).round() as i64;
                scene = crop_scene_to_roi(&scene, &[], halo_nm);
            }
            let mesh_cfg = MeshConfig {
                max_edge_m: max_edge_um.map_or(0.0, |u| u * 1.0e-6),
                ..MeshConfig::default()
            };
            let solve_cfg = SolveConfig {
                tier: tier.into(),
                linear_mode: linear_mode.into(),
                sweep: FrequencySweep {
                    f_start_hz: f_start_ghz * 1.0e9,
                    f_stop_hz: f_stop_ghz * 1.0e9,
                    num_points: points,
                    adaptive_afs: afs,
                    explicit_freqs_hz: None,
                },
                mesh: mesh_cfg,
                limits,
                gpu_crossover_n: gpu_crossover,
                iterative_threshold,
            };
            let solve_out = match solve_scene(&scene, &solve_cfg, device_choice) {
                Ok(o) => o,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "solve",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        e.code(),
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
            };
            let inv = match verify_physical_invariants(&solve_out.network) {
                Ok(r) => r,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "solve",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_VERIFY_ERROR",
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
            };
            let out_touchstone = if let Some(out_path) = &out {
                if let Err(e) =
                    write_touchstone_file(out_path, &solve_out.network, TouchstoneFormat::Ri, v2)
                {
                    return fail_with(
                        cli.format,
                        "solve",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_TOUCHSTONE_WRITE",
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
                Some(out_path.display().to_string())
            } else {
                None
            };
            let out_overlay_str = if let Some(ov_path) = &out_overlay {
                let title = format!(
                    "{} current density @ {:.2} GHz",
                    scene.name,
                    solve_out.sample_freq_hz * 1.0e-9
                );
                let ov_res = match solve_out.resolved_tier {
                    SolverTier::Peec => build_peec_model(&scene, &solve_cfg)
                        .map(|m| m.build_current_overlay(title, &solve_out.sample_branch_currents)),
                    SolverTier::FullWave | SolverTier::Auto => {
                        build_rwg_mpie_mesh(&scene, &solve_cfg).map(|m| {
                            build_rwg_current_overlay(&m, title, &solve_out.sample_branch_currents)
                        })
                    }
                };
                let ov = match ov_res {
                    Ok(o) => o,
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "solve",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            e.code(),
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                };
                if let Err(e) = ov.write_json(ov_path) {
                    return fail_with(
                        cli.format,
                        "solve",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_OVERLAY_WRITE",
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
                Some(ov_path.display().to_string())
            } else {
                None
            };
            let mut dc_s = None;
            let mut vector_fit = None;
            let out_spice_str = if let Some(sp_path) = &out_spice {
                let vf_cfg = VectorFitConfig::default();
                let dc = match rustems_solver::dc::solve_dc_scattering(
                    &scene,
                    &solve_cfg,
                    solve_out.resolved_tier,
                    device_choice,
                ) {
                    Ok(dc) => dc,
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "solve",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            e.code(),
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                };
                dc_s = Some(dc.data.iter().map(|x| x.re).collect());
                let vf = match vector_fit_with_dc(&solve_out.network, &vf_cfg, &dc) {
                    Ok(v) => v,
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "solve",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            "EMS_VF_ERROR",
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                };
                let sp_text = match vf.to_spice_subckt(&scene.name) {
                    Ok(t) => t,
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "solve",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            "EMS_SPICE_WRITE",
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                };
                if let Err(e) = fs::write(sp_path, sp_text) {
                    return fail_with(
                        cli.format,
                        "solve",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_SPICE_WRITE",
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
                vector_fit = Some(FitPayload::from_model(&vf, sp_path));
                Some(sp_path.display().to_string())
            } else {
                None
            };

            let metrics = solve_out.network.extract_passive_metrics().ok();
            let l_low = metrics
                .as_ref()
                .and_then(|m| m.points.first().map(|p| p.l_nh));
            let r_low = metrics
                .as_ref()
                .and_then(|m| m.points.first().map(|p| p.r_eff_ohm));
            let q_peak = metrics.as_ref().and_then(|m| m.q_peak);
            let q_peak_freq_ghz = metrics
                .as_ref()
                .and_then(|m| m.q_peak_freq_hz.map(|f| f * 1.0e-9));
            let srf_ghz = metrics.as_ref().and_then(|m| m.srf_hz.map(|f| f * 1.0e-9));

            let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
            let ok = inv.passed;
            let tier_str = match solve_out.resolved_tier {
                SolverTier::Peec => "peec",
                SolverTier::FullWave | SolverTier::Auto => "full_wave",
            };
            let payload = SolvePayload {
                transformer: solve_out.network.transformer_metrics(),
                vector_fit,
                dc_s,
                scene_name: scene.name.clone(),
                tier: tier_str.into(),
                num_ports: solve_out.network.num_ports,
                num_frequencies: solve_out.network.frequencies_hz.len(),
                actual_freq_solves: solve_out.actual_freq_solves,
                afs_used: solve_out.afs_used,
                iterative_pfft_used: solve_out.iterative_pfft_used,
                num_nodes: solve_out.num_nodes,
                num_branches: solve_out.num_branches,
                out_touchstone,
                out_overlay: out_overlay_str,
                out_spice: out_spice_str,
                invariants: inv.clone(),
                l_low_freq_nh: l_low,
                r_low_freq_ohm: r_low,
                q_peak,
                q_peak_freq_ghz,
                srf_ghz,
            };
            if cli.format == OutputFormat::Json {
                emit_json(&Envelope {
                    schema: "rusteda.v1",
                    ok,
                    status: if ok { "pass" } else { "fail" },
                    command: "solve",
                    device: solve_out.device_info,
                    wall_ms,
                    payload: Some(payload),
                    diagnostic: None,
                });
            } else if !cli.quiet {
                println!(
                    "solve {} [{}]: {} ports, {} freqs, {} nodes, {} branches | passive={} (sv={:.6}) recip={:.2e} | L0={:?} nH, Q_peak={:?}, SRF={:?} GHz",
                    payload.scene_name,
                    payload.tier,
                    payload.num_ports,
                    payload.num_frequencies,
                    payload.num_nodes,
                    payload.num_branches,
                    inv.passive,
                    inv.max_singular_value,
                    inv.max_reciprocity_error,
                    payload.l_low_freq_nh,
                    payload.q_peak,
                    payload.srf_ghz,
                );
                print_transformer(&payload.transformer);
            }
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Commands::Overlay {
            input,
            stackup,
            top_cell,
            ports,
            freq_ghz,
            freqs_ghz,
            per_layer,
            out,
        } => {
            let multi_freqs: Vec<f64> = if freqs_ghz.is_empty() {
                vec![freq_ghz]
            } else {
                freqs_ghz
            };
            if multi_freqs.iter().any(|f| !f.is_finite() || *f <= 0.0) {
                return fail_with(
                    cli.format,
                    "overlay",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_OVERLAY_FREQ",
                    "overlay frequencies must be finite and positive (GHz)",
                    ExitCode::from(2),
                );
            }
            let limits = ResourceLimits::default();
            let scene = match load_scene_input(
                &input,
                stackup.as_deref(),
                top_cell.as_deref(),
                ports.as_deref(),
                &limits,
            ) {
                Ok(s) => s,
                Err((code, msg)) => {
                    return fail_with(
                        cli.format,
                        "overlay",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        &code,
                        &msg,
                        ExitCode::from(2),
                    );
                }
            };
            let primary_freq = multi_freqs[0];
            let base_cfg = SolveConfig {
                tier: SolverTier::Peec,
                sweep: FrequencySweep {
                    f_start_hz: primary_freq * 1.0e9,
                    f_stop_hz: primary_freq * 1.0e9,
                    num_points: 1,
                    adaptive_afs: false,
                    explicit_freqs_hz: None,
                },
                ..SolveConfig::default()
            };
            let model = match build_peec_model(&scene, &base_cfg) {
                Ok(m) => m,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "overlay",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        e.code(),
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
            };
            let mut primary_ov = None;
            let mut last_dev = None;
            let mut frames = Vec::new();
            let active_layers: Vec<usize> = if per_layer {
                model
                    .branches
                    .iter()
                    .filter_map(|b| b.layer_idx)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect()
            } else {
                Vec::new()
            };
            for &fg in &multi_freqs {
                let solve_cfg = SolveConfig {
                    tier: SolverTier::Peec,
                    sweep: FrequencySweep {
                        f_start_hz: fg * 1.0e9,
                        f_stop_hz: fg * 1.0e9,
                        num_points: 1,
                        adaptive_afs: false,
                        explicit_freqs_hz: None,
                    },
                    ..SolveConfig::default()
                };
                let solve_out = match solve_peec(&scene, &solve_cfg, device_choice) {
                    Ok(o) => o,
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "overlay",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            e.code(),
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                };
                let snap = model.build_current_overlay(
                    format!("{} current density @ {fg:.2} GHz", scene.name),
                    &solve_out.sample_branch_currents,
                );
                if multi_freqs.len() > 1 || per_layer {
                    frames.push(OverlayFrame {
                        freq_ghz: fg,
                        layer: None,
                        heatmap: snap.heatmap.clone(),
                        markers: snap.markers.clone(),
                    });
                }
                for &li in &active_layers {
                    let layer_name = scene
                        .stackup
                        .conductors
                        .get(li)
                        .map_or_else(|| format!("layer_{li}"), |c| c.name.clone());
                    let lsnap = model.build_current_overlay_for_layer(
                        format!("{} {layer_name} current density @ {fg:.2} GHz", scene.name),
                        &solve_out.sample_branch_currents,
                        Some(li),
                    );
                    if lsnap.heatmap.is_some() {
                        frames.push(OverlayFrame {
                            freq_ghz: fg,
                            layer: Some(layer_name),
                            heatmap: lsnap.heatmap,
                            markers: lsnap.markers,
                        });
                    }
                }
                if primary_ov.is_none() {
                    primary_ov = Some(snap);
                    last_dev = Some(solve_out.device_info);
                }
            }
            let mut ov = primary_ov.expect("at least one frequency");
            let n_frames = frames.len();
            ov.frames = frames;
            let n_tiles = ov.heatmap.as_ref().map_or(0, |h| h.tiles.len());
            let n_markers = ov.markers.len();
            if let Err(e) = ov.write_json(&out) {
                return fail_with(
                    cli.format,
                    "overlay",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_OVERLAY_WRITE",
                    &e.to_string(),
                    ExitCode::from(2),
                );
            }
            let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
            let payload = OverlayPayload {
                scene_name: scene.name,
                freq_ghz: primary_freq,
                tiles: n_tiles,
                markers: n_markers,
                frames: n_frames,
                out_path: out.display().to_string(),
            };
            if cli.format == OutputFormat::Json {
                emit_json(&Envelope {
                    schema: "rusteda.v1",
                    ok: true,
                    status: "ok",
                    command: "overlay",
                    device: last_dev.expect("device info"),
                    wall_ms,
                    payload: Some(payload),
                    diagnostic: None,
                });
            } else if !cli.quiet {
                println!(
                    "overlay {} @ {primary_freq:.2} GHz: {} tiles, {} markers -> {}",
                    payload.scene_name, payload.tiles, payload.markers, payload.out_path
                );
            }
            ExitCode::SUCCESS
        }
        Commands::Adjoint {
            input,
            params,
            stackup,
            top_cell,
            ports,
            roi_halo_um,
            tier,
            f_start_ghz,
            f_stop_ghz,
            points,
            max_edge_um,
            out,
            out_touchstone,
            verify_fd,
            fd_tol,
        } => {
            let limits = ResourceLimits::default();
            let mut scene = match load_scene_input(
                &input,
                stackup.as_deref(),
                top_cell.as_deref(),
                ports.as_deref(),
                &limits,
            ) {
                Ok(s) => s,
                Err((code, msg)) => {
                    return fail_with(
                        cli.format,
                        "adjoint",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        &code,
                        &msg,
                        ExitCode::from(2),
                    );
                }
            };
            if scene.ports.is_empty() {
                return fail_with(
                    cli.format,
                    "adjoint",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_NO_PORTS",
                    "scene contains no resolved EM ports; supply an explicit `--ports <file.json>` (rustems.ports.v1)",
                    ExitCode::from(2),
                );
            }
            if let Some(halo_um) = roi_halo_um {
                let halo_nm = (halo_um * 1_000.0).round() as i64;
                scene = crop_scene_to_roi(&scene, &[], halo_nm);
            }
            let spec_text = match fs::read_to_string(&params) {
                Ok(t) => t,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "adjoint",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_PARAMS_READ",
                        &format!("failed to read {}: {e}", params.display()),
                        ExitCode::from(2),
                    );
                }
            };
            let spec: AdjointParamSpec = match serde_json::from_str(&spec_text) {
                Ok(s) => s,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "adjoint",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_PARAMS_PARSE",
                        &format!("failed to parse {}: {e}", params.display()),
                        ExitCode::from(2),
                    );
                }
            };

            let mut cfg = SolveConfig {
                tier: tier.into(),
                sweep: FrequencySweep {
                    f_start_hz: f_start_ghz * 1.0e9,
                    f_stop_hz: f_stop_ghz * 1.0e9,
                    num_points: points.max(1),
                    adaptive_afs: false,
                    explicit_freqs_hz: None,
                },
                ..SolveConfig::default()
            };
            if let Some(edge_um) = max_edge_um {
                cfg.mesh.max_edge_m = edge_um * 1.0e-6;
            }

            // Resolve inputs relative to the specification, retaining the caller's original
            // paths in both JSON outputs.
            let mut resolved = spec.parameters.clone();
            let base = params.parent().unwrap_or_else(|| Path::new("."));
            for param in &mut resolved {
                if let AdjointParamKind::ScenePair {
                    plus_scene,
                    minus_scene,
                    ..
                } = &mut param.kind
                {
                    *plus_scene = base.join(&*plus_scene);
                    *minus_scene = base.join(&*minus_scene);
                }
            }
            let mut adj_out = match solve_with_adjoint(&scene, &cfg, &resolved, device_choice) {
                Ok(o) => o,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "adjoint",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        e.code(),
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
            };

            let fd_verification = if verify_fd {
                match verify_adjoint_vs_fd(&scene, &cfg, &resolved, &adj_out, fd_tol) {
                    Ok(v) => Some(v),
                    Err(e) => {
                        return fail_with(
                            cli.format,
                            "adjoint",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            e.code(),
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                }
            } else {
                None
            };

            for (g, param) in adj_out.gradients.iter_mut().zip(spec.parameters) {
                g.kind = param.kind;
            }
            let all_fd_ok = fd_verification
                .as_ref()
                .is_none_or(|v| v.iter().all(|e| e.passed));
            let tier_str = match adj_out.resolved_tier {
                SolverTier::Peec => "peec",
                SolverTier::FullWave | SolverTier::Auto => "full_wave",
            };
            if let Some(ts_path) = &out_touchstone
                && let Err(e) = fs::write(
                    ts_path,
                    rustems_network::touchstone::format_touchstone_precise_ri(&adj_out.network),
                )
            {
                return fail_with(
                    cli.format,
                    "adjoint",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_TOUCHSTONE_WRITE",
                    &e.to_string(),
                    ExitCode::from(2),
                );
            }
            let out_path = if let Some(p) = &out {
                let s = serde_json::to_string_pretty(&adj_out.gradients).unwrap_or_default();
                if let Err(e) = fs::write(p, s) {
                    return fail_with(
                        cli.format,
                        "adjoint",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_ADJOINT_WRITE",
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
                Some(p.display().to_string())
            } else {
                None
            };

            let overhead_pct = if cli.timing {
                Some(100.0 * adj_out.adjoint_wall_ms / adj_out.forward_wall_ms.max(1.0e-3))
            } else {
                None
            };
            let payload = AdjointPayload {
                scene_name: scene.name,
                tier: tier_str.into(),
                num_ports: adj_out.network.num_ports,
                num_frequencies: adj_out.network.frequencies_hz.len(),
                num_parameters: adj_out.gradients.len(),
                num_nodes: adj_out.num_nodes,
                num_branches: adj_out.num_branches,
                forward_wall_ms: cli.timing.then_some(adj_out.forward_wall_ms),
                adjoint_wall_ms: cli.timing.then_some(adj_out.adjoint_wall_ms),
                overhead_pct,
                out_path,
                gradients: adj_out.gradients,
                fd_verification,
            };
            let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
            if cli.format == OutputFormat::Json {
                emit_json(&Envelope {
                    schema: "rusteda.v1",
                    ok: all_fd_ok,
                    status: if all_fd_ok { "pass" } else { "fail" },
                    command: "adjoint",
                    device: adj_out.device_info,
                    wall_ms,
                    payload: Some(payload),
                    diagnostic: None,
                });
            } else if !cli.quiet {
                println!(
                    "adjoint {} [{}]: {} params x {} freqs | fd_ok={}",
                    payload.scene_name,
                    payload.tier,
                    payload.num_parameters,
                    payload.num_frequencies,
                    all_fd_ok
                );
            }
            if all_fd_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Commands::Verify { input } => {
            match read_touchstone_file(&input)
                .and_then(|net| Ok((verify_physical_invariants(&net)?, net.transformer_metrics())))
            {
                Ok((inv, transformer)) => {
                    let ok = inv.passed;
                    let dev = ExecutionDeviceInfo::resolve(device_choice, 1, 768);
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    if cli.format == OutputFormat::Json {
                        emit_json(&Envelope {
                            schema: "rusteda.v1",
                            ok,
                            status: if ok { "pass" } else { "fail" },
                            command: "verify",
                            device: dev,
                            wall_ms,
                            payload: Some(VerifyPayload {
                                invariants: inv,
                                transformer,
                            }),
                            diagnostic: None,
                        });
                    } else if !cli.quiet {
                        println!(
                            "verify {}: passed={} reciprocal={} (err={:.2e}) passive={} (max_sv={:.9}) causal={:?}",
                            input.display(),
                            inv.passed,
                            inv.reciprocal,
                            inv.max_reciprocity_error,
                            inv.passive,
                            inv.max_singular_value,
                            inv.causal
                        );
                        print_transformer(&transformer);
                    }
                    if ok {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => fail_with(
                    cli.format,
                    "verify",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_VERIFY_ERROR",
                    &e.to_string(),
                    ExitCode::from(2),
                ),
            }
        }
        Commands::Calibrate {
            input,
            target,
            params,
            stackup,
            top_cell,
            ports,
            roi_halo_um,
            tier,
            max_edge_um,
            max_iters,
            holdout_every,
            holdout_indices,
            huber_delta,
            out_stackup,
            out_scene,
        } => {
            let limits = ResourceLimits::default();
            let mut scene = match load_scene_input(
                &input,
                stackup.as_deref(),
                top_cell.as_deref(),
                ports.as_deref(),
                &limits,
            ) {
                Ok(s) => s,
                Err((code, msg)) => {
                    return fail_with(
                        cli.format,
                        "calibrate",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        &code,
                        &msg,
                        ExitCode::from(2),
                    );
                }
            };
            if scene.ports.is_empty() {
                return fail_with(
                    cli.format,
                    "calibrate",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    "EMS_NO_PORTS",
                    "scene contains no resolved EM ports; supply an explicit `--ports <file.json>` (rustems.ports.v1)",
                    ExitCode::from(2),
                );
            }
            if let Some(halo_um) = roi_halo_um {
                let halo_nm = (halo_um * 1_000.0).round() as i64;
                scene = crop_scene_to_roi(&scene, &[], halo_nm);
            }
            let target_net = match read_touchstone_file(&target) {
                Ok(n) => n,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "calibrate",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_TARGET_READ",
                        &e.to_string(),
                        ExitCode::from(2),
                    );
                }
            };
            let spec_text = match fs::read_to_string(&params) {
                Ok(t) => t,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "calibrate",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_PARAMS_READ",
                        &format!("failed to read {}: {e}", params.display()),
                        ExitCode::from(2),
                    );
                }
            };
            let spec: CalibrateParamSpec = match serde_json::from_str(&spec_text) {
                Ok(s) => s,
                Err(e) => {
                    return fail_with(
                        cli.format,
                        "calibrate",
                        device_choice,
                        cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                        "EMS_PARAMS_PARSE",
                        &format!("failed to parse {}: {e}", params.display()),
                        ExitCode::from(2),
                    );
                }
            };
            let parsed_holdout = match holdout_indices {
                Some(ref s) => {
                    let mut v = Vec::new();
                    for tok in s.split(',').filter(|t| !t.trim().is_empty()) {
                        match tok.trim().parse::<usize>() {
                            Ok(idx) => v.push(idx),
                            Err(e) => {
                                return fail_with(
                                    cli.format,
                                    "calibrate",
                                    device_choice,
                                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                                    "EMS_CALIBRATE_ARG",
                                    &format!("invalid holdout index '{tok}': {e}"),
                                    ExitCode::from(2),
                                );
                            }
                        }
                    }
                    Some(v)
                }
                None => None,
            };
            let mut solve_cfg = SolveConfig {
                tier: tier.into(),
                ..SolveConfig::default()
            };
            if let Some(edge_um) = max_edge_um {
                solve_cfg.mesh.max_edge_m = edge_um * 1.0e-6;
            }
            let cal_cfg = CalibrateConfig {
                solve: solve_cfg,
                max_iters,
                holdout_stride: holdout_every,
                holdout_indices: parsed_holdout,
                huber_delta,
                ..CalibrateConfig::default()
            };
            match calibrate_scene(
                &scene,
                &target_net,
                &spec.parameters,
                &cal_cfg,
                device_choice,
            ) {
                Ok(cal_out) => {
                    if let Some(parent) = out_stackup.parent() {
                        if !parent.as_os_str().is_empty() {
                            let _ = fs::create_dir_all(parent);
                        }
                    }
                    let stackup_json =
                        match serde_json::to_string_pretty(&cal_out.calibrated_stackup) {
                            Ok(s) => s,
                            Err(e) => {
                                return fail_with(
                                    cli.format,
                                    "calibrate",
                                    device_choice,
                                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                                    "EMS_IO_ERROR",
                                    &e.to_string(),
                                    ExitCode::from(2),
                                );
                            }
                        };
                    if let Err(e) = fs::write(&out_stackup, stackup_json) {
                        return fail_with(
                            cli.format,
                            "calibrate",
                            device_choice,
                            cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                            "EMS_IO_ERROR",
                            &e.to_string(),
                            ExitCode::from(2),
                        );
                    }
                    if let Some(ref sc_path) = out_scene {
                        if let Err(e) = cal_out.calibrated_scene.save_json(sc_path) {
                            return fail_with(
                                cli.format,
                                "calibrate",
                                device_choice,
                                cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                                "EMS_IO_ERROR",
                                &e.to_string(),
                                ExitCode::from(2),
                            );
                        }
                    }
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    let payload = CalibratePayload {
                        scene_name: scene.name,
                        converged: cal_out.converged,
                        iterations: cal_out.iterations,
                        train_frequencies: cal_out.train_freqs_hz.len(),
                        holdout_frequencies: cal_out.holdout_freqs_hz.len(),
                        train_rms_before: cal_out.train_rms_before,
                        train_rms_after: cal_out.train_rms_after,
                        holdout_rms_before: cal_out.holdout_rms_before,
                        holdout_rms_after: cal_out.holdout_rms_after,
                        holdout_rms_reduction_pct: cal_out.holdout_rms_reduction_pct,
                        out_stackup: out_stackup.display().to_string(),
                        out_scene: out_scene.map(|p| p.display().to_string()),
                        parameters: cal_out.parameters,
                    };
                    if cli.format == OutputFormat::Json {
                        emit_json(&Envelope {
                            schema: "rusteda.v1",
                            ok: cal_out.converged,
                            status: if cal_out.converged {
                                "ok"
                            } else {
                                "not_converged"
                            },
                            command: "calibrate",
                            device: cal_out.device_info,
                            wall_ms,
                            payload: Some(payload),
                            diagnostic: None,
                        });
                    } else if !cli.quiet {
                        println!(
                            "calibrate {} ({} iters): holdout RMS {:.5} -> {:.5} ({:.1}% reduction) -> {}",
                            payload.scene_name,
                            payload.iterations,
                            payload.holdout_rms_before,
                            payload.holdout_rms_after,
                            payload.holdout_rms_reduction_pct,
                            payload.out_stackup
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => fail_with(
                    cli.format,
                    "calibrate",
                    device_choice,
                    cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3),
                    e.code(),
                    &e.to_string(),
                    ExitCode::from(2),
                ),
            }
        }
    }
}

fn fail_with(
    format: OutputFormat,
    command: &'static str,
    choice: DeviceChoice,
    wall_ms: Option<f64>,
    code: &str,
    message: &str,
    exit_code: ExitCode,
) -> ExitCode {
    match format {
        OutputFormat::Json => emit_json(&Envelope::<()> {
            schema: "rusteda.v1",
            ok: false,
            status: "error",
            command,
            device: ExecutionDeviceInfo::resolve(choice, 0, 768),
            wall_ms,
            payload: None,
            diagnostic: Some(DiagnosticPayload {
                code: code.to_owned(),
                message: message.to_owned(),
            }),
        }),
        OutputFormat::Text => eprintln!("error[{code}]: {message}"),
    }
    exit_code
}

#[cfg(test)]
mod rf_tests;
