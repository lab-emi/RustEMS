// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors
#![deny(unsafe_code)]

//! Exercise the same mesh, frequency grid, fit and subcircuit as solve --out-spice.
//! Set RUSTSPICE_BIN and/or NGSPICE_BIN to check the synthesized circuit in
//! independent simulators. Neither executable is needed for the native tests.

use super::*;
use num_complex::Complex64;
use rustems_network::{CMat, NetworkData, RationalModel, y_to_s};
use std::fmt::Write;
use std::process::Command;

#[test]
fn isolated_balun_broadband_model() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ic/ihp_xfmr_1to1_balun.gds");
    let cfg = SolveConfig {
        sweep: FrequencySweep {
            f_start_hz: 1e8,
            f_stop_hz: 60e9,
            num_points: 60,
            adaptive_afs: true,
            explicit_freqs_hz: None,
        },
        ..Default::default()
    };
    let scene = load_scene_input(
        &path,
        Some("ihp-sg13g2"),
        None,
        Some(&path.with_extension("ports.json")),
        &cfg.limits,
    )
    .unwrap();
    let solve = solve_scene(&scene, &cfg, DeviceChoice::Cpu).unwrap();
    let dc = rustems_solver::dc::solve_dc_scattering(
        &scene,
        &cfg,
        solve.resolved_tier,
        DeviceChoice::Cpu,
    )
    .unwrap();
    let net = solve.network;
    let metrics = net.transformer_metrics().unwrap();
    assert!((0.6..0.7).contains(&metrics.k_coupling.unwrap()));
    let resistance = 100.0 * dc.get(0, 0).re / dc.get(0, 1).re;
    assert!((0.77..0.79).contains(&resistance));
    let inferred = infer_dc(&net).unwrap();
    for i in 0..2 {
        for j in 2..4 {
            assert_eq!(dc.get(i, j).re, 0.0);
            assert_eq!(inferred.get(i, j).re, 0.0);
        }
    }
    let vf = vector_fit_with_dc(&net, &VectorFitConfig::default(), &dc).unwrap();
    let zero = vf.eval_s(0.0);
    for (got, want) in zero.data.iter().zip(dc.data) {
        if want.re == 0.0 {
            assert_eq!(got.re, 0.0);
        }
        assert!((*got - want).norm() < 1e-12);
    }
    assert!(vf.poles.len() <= 6);
    check_spice("balun", &vf, &net);
}

#[test]
fn three_pole_lc_model() {
    let freq: Vec<_> = (1..=60).map(|k| f64::from(k) * 5e8).collect();
    let mats = freq
        .iter()
        .map(|f| {
            let s = Complex64::new(0.0, std::f64::consts::TAU * f);
            let y = 1.0 / (2.0 + s * 1e-9);
            let mut mat = CMat::zeros(2);
            for i in 0..2 {
                mat.set(i, i, y + s * 1e-13);
                mat.set(i, 1 - i, -y);
            }
            y_to_s(&mat, &[50.0; 2]).unwrap()
        })
        .collect();
    let net = NetworkData::new(2, 50.0, freq, mats);
    let vf = vector_fit_network(&net, &VectorFitConfig::default()).unwrap();
    assert_eq!(vf.poles.len(), 3);
    check_spice("lc", &vf, &net);
}

fn check_spice(name: &str, vf: &RationalModel, net: &NetworkData) {
    assert!(vf.hamiltonian_passive && vf.max_broadband_sv <= 1.0 + 1e-9);
    assert!(vf.rms_error <= 1e-3);
    let circuit = vf.to_spice_subckt("dut").unwrap();
    let (mut low, mut high) = (f64::INFINITY, 0.0_f64);
    for line in circuit
        .lines()
        .filter(|l| l.starts_with(['G', 'E', 'R', 'C']))
    {
        let v = line
            .split_whitespace()
            .last()
            .unwrap()
            .parse::<f64>()
            .unwrap()
            .abs();
        // Each C shares its diagonal with a state resistor, whose
        // conductance is <= 1 S. The largest magnitude is at 100 GHz.
        if line.starts_with('C') {
            high = high.max((std::f64::consts::TAU * 100e9 * v).hypot(1.0));
            continue;
        }
        let g = if line.starts_with('R') { v.recip() } else { v };
        low = low.min(g);
        high = high.max(g);
    }
    assert!(
        high / low < 1e6,
        "DC through 100 GHz matrix range {low}..{high}"
    );
    let n = net.num_ports;
    let mut deck = format!("* {name}\n{circuit}");
    let mut ports = String::new();
    let mut names = String::new();
    for i in 1..=n {
        writeln!(deck, "V{i} p{i} 0 dc 0 ac 1 portnum {i} z0 50").unwrap();
        write!(ports, " p{i}").unwrap();
        for j in 1..=n {
            write!(names, " s_{i}_{j}").unwrap();
        }
    }
    let freqs = &net.frequencies_hz;
    writeln!(
        deck,
        "X1{ports} 0 dut\n.sp lin {} {} {}",
        freqs.len(),
        freqs[0],
        freqs.last().unwrap()
    )
    .unwrap();
    for key in ["RUSTSPICE_BIN", "NGSPICE_BIN"] {
        let Some(bin) = std::env::var_os(key) else {
            continue;
        };
        let dir = std::env::temp_dir().join(format!("rustems-{name}-{key}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let rust = key == "RUSTSPICE_BIN";
        let mut cmd = Command::new(bin);
        let control = if rust {
            cmd.args(["run", "test.sp", "--sp-json", "sp.json"]);
            String::new()
        } else {
            cmd.args(["-b", "test.sp"]);
            format!(
                ".control\nset wr_singlescale\nset numdgt=17\nrun\nwrdata sp.txt{names}\n.endc\n"
            )
        };
        fs::write(dir.join("test.sp"), format!("{deck}{control}.end\n")).unwrap();
        let out = cmd.current_dir(&dir).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let values: Vec<Vec<[f64; 2]>> = if rust {
            let obj: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join("sp.json")).unwrap()).unwrap();
            serde_json::from_value(obj["s_matrices"].clone()).unwrap()
        } else {
            fs::read_to_string(dir.join("sp.txt"))
                .unwrap()
                .lines()
                .map(|line| {
                    let v: Vec<f64> = line
                        .split_whitespace()
                        .skip(1)
                        .map(|x| x.parse().unwrap())
                        .collect();
                    v.as_chunks::<2>().0.to_vec()
                })
                .collect()
        };
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(values.len(), freqs.len());
        let mut peak = 0.0_f64;
        for (row, &f) in values.iter().zip(freqs) {
            assert_eq!(row.len(), n * n);
            for (&[re, im], want) in row.iter().zip(vf.eval_s(f).data) {
                let error = (Complex64::new(re, im) - want).norm();
                assert!(error <= 1e-10, "{key} at {f} Hz: {error:e}");
                peak = peak.max(error);
            }
        }
        eprintln!("{key} {name} peak absolute S error {peak:e}");
    }
}
