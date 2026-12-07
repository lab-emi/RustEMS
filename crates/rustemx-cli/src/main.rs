// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Unified `rustemx` CLI binary: `inspect`, `solve`, `adjoint`, `cascade`, `fit`,
//! `kicad-edit`, `overlay`, and `bench`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use rusteda_compute::device::DeviceChoice;
use rustemx_frontends::{
    KicadEditOp, KicadImportOptions, PortMap, UnfilledZonePolicy, edit_kicad_pcb_file,
    import_gds_scene, import_kicad_pcb,
};
use rustemx_geom::{MeshConfig, ResourceLimits, Scene, build_rwg_mesh, crop_scene_to_roi};
use rustemx_network::{
    TouchstoneFormat, VectorFitConfig, cascade_2port_chain, read_touchstone_file,
    vector_fit_network, verify_physical_invariants, write_touchstone_file,
};
use rustemx_solver::ExecutionDeviceInfo;
use rustemx_stack::{Stackup, preset_stackup};
use serde::Serialize;

const AFTER_HELP: &str = "\
Getting Started:
  # Inspect a GDSII, KiCad .kicad_pcb, or canonical rustemx.scene.v1 file:
  rustemx inspect fixtures/pcb/ro4350b_gcpw.kicad_pcb --format json

  # Cascade multi-port Touchstone blocks (e.g. Palace connector + PCB + IC):
  rustemx cascade conn.s2p pcb.s2p ic.s2p --out system.s2p --format json

  # Fit a strictly passive broadband SPICE macromodel from Touchstone:
  rustemx fit passive.s2p --out-spice passive.sp --poles 8 --format json

  # Format-preserving KiCad PCB geometry edit:
  rustemx kicad-edit board.kicad_pcb --ops edits.json --out board_opt.kicad_pcb --format json";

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

#[derive(Debug, Parser)]
#[command(
    name = "rustemx",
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
        /// Optional external port map JSON (`rustemx.ports.v1`).
        #[arg(long)]
        ports: Option<PathBuf>,
        /// Optional ROI halo in micrometers around ports/signal nets.
        #[arg(long)]
        roi_halo_um: Option<f64>,
        /// Optional target mesh edge length in micrometers.
        #[arg(long)]
        max_edge_um: Option<f64>,
        /// Optional output path to write canonical `rustemx.scene.v1` JSON.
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

    /// Fit a strictly passive broadband rational SPICE `.subckt` macromodel via Vector Fitting.
    Fit {
        /// Input Touchstone `.sNp` file.
        input: PathBuf,
        /// Output SPICE `.subckt` file path.
        #[arg(long)]
        out_spice: PathBuf,
        /// Subcircuit name.
        #[arg(long, default_value = "emx_macro")]
        subckt: String,
        /// Number of rational poles.
        #[arg(long, default_value_t = 8)]
        poles: usize,
        /// Vector Fitting pole-relocation iterations.
        #[arg(long, default_value_t = 8)]
        iterations: usize,
    },

    /// Apply format-preserving parametric geometry edits to a KiCad `.kicad_pcb` file.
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

    /// Verify physical invariants (Reciprocity, Passivity, Causality) of a Touchstone `.sNp` file.
    Verify {
        /// Input Touchstone `.sNp` file.
        input: PathBuf,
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
    invariants: rustemx_network::PhysicalInvariantReport,
}

#[derive(Debug, Serialize)]
struct FitPayload {
    num_ports: usize,
    poles: usize,
    rms_error: f64,
    rms_error_db: f64,
    max_broadband_sv: f64,
    passive: bool,
    out_spice: String,
}

#[derive(Debug, Serialize)]
struct KicadEditPayload {
    edits_applied: usize,
    bytes_before: usize,
    bytes_after: usize,
    out_path: String,
}

fn load_stackup_arg(arg: &str) -> Result<Stackup, (String, String)> {
    let p = Path::new(arg);
    if p.is_file() {
        Stackup::load_json(p).map_err(|e| ("EMX_STACK_ERROR".into(), e.to_string()))
    } else {
        preset_stackup(arg).map_err(|e| ("EMX_STACK_ERROR".into(), e.to_string()))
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
        import_gds_scene(input, top_cell, stackup, None, limits)
            .map_err(|e| (e.code().to_owned(), e.to_string()))
    } else {
        Scene::load_json(input, limits).map_err(|e| ("EMX_SCENE_ERROR".into(), e.to_string()))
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
                                "EMX_IO_ERROR",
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
                            "EMX_MESH_ERROR",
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
                            "EMX_TOUCHSTONE_ERROR",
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
                    "EMX_CASCADE_ERROR",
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
        } => {
            let cfg = VectorFitConfig {
                num_poles: poles,
                iterations,
                ..VectorFitConfig::default()
            };
            match read_touchstone_file(&input).and_then(|net| {
                let model = vector_fit_network(&net, &cfg)?;
                let sp = model.to_spice_subckt(&subckt)?;
                fs::write(&out_spice, sp).map_err(|source| rustemx_network::NetworkError::Io {
                    path: out_spice.display().to_string(),
                    source,
                })?;
                Ok(model)
            }) {
                Ok(model) => {
                    let passive = model.max_broadband_sv <= 1.0 + rustemx_network::PASSIVITY_TOL;
                    let dev = ExecutionDeviceInfo::resolve(device_choice, poles, 768);
                    let wall_ms = cli.timing.then(|| t0.elapsed().as_secs_f64() * 1e3);
                    let payload = FitPayload {
                        num_ports: model.num_ports,
                        poles: model.poles.len(),
                        rms_error: model.rms_error,
                        rms_error_db: 20.0 * model.rms_error.max(1.0e-15).log10(),
                        max_broadband_sv: model.max_broadband_sv,
                        passive,
                        out_spice: out_spice.display().to_string(),
                    };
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
                            "vector-fit {} -> {} ({} poles, rms={:.2} dB, max_sv={:.8})",
                            input.display(),
                            payload.out_spice,
                            payload.poles,
                            payload.rms_error_db,
                            payload.max_broadband_sv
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
                    "EMX_VF_ERROR",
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
                    "EMX_KICAD_EDIT_ERROR",
                    &msg,
                    ExitCode::from(2),
                ),
            }
        }
        Commands::Verify { input } => {
            match read_touchstone_file(&input).and_then(|net| verify_physical_invariants(&net)) {
                Ok(inv) => {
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
                            payload: Some(inv),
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
                    "EMX_VERIFY_ERROR",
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
