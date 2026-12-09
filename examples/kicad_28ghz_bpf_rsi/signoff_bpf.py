#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Anti-Reward-Hacking External Signoff for the 28 GHz Native KiCad Coupled-Line BPF RSI.

Independently verifies the evolved `.kicad_pcb` (`evolved/bpf_28ghz_evolved.kicad_pcb`) via:
  1. Black-box `kicad-cli pcb drc` (`0` violations, `0` unconnected items)
  2. Black-box 3D-extruded AWS Palace v0.20.0 Order-2 (`--metal-mode 3d --order 2`):
       - `|Delta f0| <= 0.30 GHz`
       - `|Delta S21(28 GHz)| <= 0.35 dB`
  3. Algebraic Hamiltonian Vector-Fitted SPICE `.subckt` (`rustems fit`):
       - `hamiltonian_passive == true`, `imag_eig_count == 0`, `rms_db < -50 dB`
  4. `RustSpice` `.ac` frequency-domain verification & `100 ns` `.tran` step-ringdown stability.
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

THIS_DIR = Path(__file__).resolve().parent


def find_repo_root() -> Path:
    cur = THIS_DIR
    for _ in range(6):
        if (cur / ".work").is_dir() or (cur / "apps").is_dir():
            return cur
        cur = cur.parent
    return THIS_DIR.parents[3]


def resolve_tool(env_key: str, default_path: Path | None, bin_name: str) -> str:
    if os.environ.get(env_key):
        return os.environ[env_key]
    if default_path is not None and default_path.is_file():
        return str(default_path)
    found = shutil.which(bin_name)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {bin_name}; set ${env_key}")


def load_s2p(path: Path) -> list[tuple[float, list[list[complex]]]]:
    rows: list[tuple[float, list[list[complex]]]] = []
    unit = 1e9
    fmt = "RI"
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s or s.startswith("!"):
            continue
        if s.startswith("#"):
            for tok in s[1:].upper().split():
                if tok == "GHZ":
                    unit = 1e9
                elif tok == "MHZ":
                    unit = 1e6
                elif tok == "KHZ":
                    unit = 1e3
                elif tok == "HZ":
                    unit = 1.0
                elif tok in ("RI", "MA", "DB"):
                    fmt = tok
            continue
        v = [float(x) for x in s.split()]
        if len(v) < 9:
            continue

        def to_c(a: float, b: float) -> complex:
            if fmt == "RI":
                return complex(a, b)
            if fmt == "MA":
                return cmath.rect(a, math.radians(b))
            return cmath.rect(10.0 ** (a / 20.0), math.radians(b))

        rows.append((
            v[0] * unit * 1e-9,
            [[to_c(v[1], v[2]), to_c(v[5], v[6])], [to_c(v[3], v[4]), to_c(v[7], v[8])]],
        ))
    return rows


def extract_bpf_metrics(rows: list[tuple[float, list[list[complex]]]]) -> dict[str, float]:
    freqs = [r[0] for r in rows]
    s21_db = [20.0 * math.log10(max(abs(r[1][1][0]), 1e-12)) for r in rows]
    s11_db = [20.0 * math.log10(max(abs(r[1][0][0]), 1e-12)) for r in rows]

    ipk = max(range(len(freqs)), key=lambda i: s21_db[i])
    pk_db = s21_db[ipk]
    thresh = pk_db - 3.0

    # Linearly interpolate exact -3 dB lower and upper band edges
    f_lo = freqs[0]
    for i in range(ipk, 0, -1):
        if s21_db[i - 1] <= thresh <= s21_db[i]:
            t = (thresh - s21_db[i - 1]) / max(s21_db[i] - s21_db[i - 1], 1e-12)
            f_lo = freqs[i - 1] + t * (freqs[i] - freqs[i - 1])
            break
    f_hi = freqs[-1]
    for i in range(ipk, len(freqs) - 1):
        if s21_db[i] >= thresh >= s21_db[i + 1]:
            t = (s21_db[i] - thresh) / max(s21_db[i] - s21_db[i + 1], 1e-12)
            f_hi = freqs[i] + t * (freqs[i + 1] - freqs[i])
            break

    f0_ghz = 0.5 * (f_lo + f_hi)
    bw_3db_ghz = max(0.0, f_hi - f_lo)

    def at_freq(target: float, arr: list[float]) -> float:
        i = min(range(len(freqs)), key=lambda k: abs(freqs[k] - target))
        return arr[i]

    return {
        "f0_ghz": round(f0_ghz, 4),
        "f_low_3db_ghz": round(f_lo, 4),
        "f_high_3db_ghz": round(f_hi, 4),
        "bw_3db_ghz": round(bw_3db_ghz, 4),
        "il_peak_db": round(-pk_db, 4),
        "s21_28ghz_db": round(at_freq(28.0, s21_db), 4),
        "il_28ghz_db": round(-at_freq(28.0, s21_db), 4),
        "rl_28ghz_db": round(-at_freq(28.0, s11_db), 4),
        "rej_22ghz_db": round(-at_freq(22.0, s21_db), 4),
        "rej_34ghz_db": round(-at_freq(34.0, s21_db), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="External 3D Palace Order-2 + RustSpice signoff for 28 GHz KiCad BPF")
    ap.add_argument("--evolved-dir", default=str(THIS_DIR / "evolved"))
    ap.add_argument("--work-dir", default=str(find_repo_root() / ".work/tmp/bpf_28ghz_signoff"))
    ap.add_argument("--receipt", default=str(find_repo_root() / ".work/rustems-v02-gates/phase5_bpf_signoff.json"))
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--n-samples", type=int, default=13)
    ap.add_argument("--mesh-scale", type=float, default=1.0)
    ap.add_argument("--reuse-palace", action="store_true")
    args = ap.parse_args()

    repo_root = find_repo_root()
    evolved_dir = Path(args.evolved_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    rustems_bin = resolve_tool("RUSTEMS_BIN", repo_root / ".work/target/RustEMS/release/rustems", "rustems")
    rustspice_bin = resolve_tool("RUSTSPICE_BIN", repo_root / ".work/target/RustSpice/release/rustspice", "rustspice")
    palace_bin = resolve_tool("RUSTEMS_PALACE", repo_root / ".work/referee-tools/palace/bin/palace", "palace")
    kicad_cli_bin = resolve_tool("KICAD_CLI_BIN", None, "kicad-cli")
    referee_script = (repo_root / "modules/RustEMS/benchmarks/run_referee.py").resolve()

    pcb_p = evolved_dir / "bpf_28ghz_evolved.kicad_pcb"
    ports_p = THIS_DIR / "bpf_28ghz.ports.json"
    ems_s2p = evolved_dir / "bpf_28ghz_evolved.s2p"
    rsi_summary = json.loads((evolved_dir / "bpf_rsi_summary.json").read_text())

    # 1. Black-box KiCad PCB DRC
    print("=== [BPF Signoff 1/4] Black-Box KiCad PCB DRC ===")
    drc_json = work_dir / "bpf_signoff_drc.json"
    subprocess.run(
        [kicad_cli_bin, "pcb", "drc", "--format", "json", "--output", str(drc_json), str(pcb_p)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    drc_doc = json.loads(drc_json.read_text())
    kicad_viol = len(drc_doc.get("violations", []))
    kicad_unconn = len(drc_doc.get("unconnected_items", []))
    print(f"  kicad-cli pcb drc {pcb_p.name}: {kicad_viol} violations, {kicad_unconn} unconnected")

    # 2. Export canonical scene & run black-box 3D-extruded AWS Palace Order-2
    print(f"=== [BPF Signoff 2/4] Black-Box 3D-Extruded AWS Palace Order-{args.order} ({args.n_samples} pts, 22-34 GHz) ===")
    sc_p = work_dir / "bpf_evolved.scene.json"
    subprocess.run(
        [
            rustems_bin, "inspect", str(pcb_p),
            "--stackup", "ro4350b-2l", "--ports", str(ports_p),
            "--out-scene", str(sc_p), "--quiet",
        ],
        check=True,
    )
    pal_s2p = work_dir / "bpf_evolved.3d.palace.s2p"
    t0 = time.perf_counter()
    if args.reuse_palace and pal_s2p.is_file():
        pal_meta = {"reused": True}
    else:
        res = subprocess.run(
            [
                sys.executable, str(referee_script), str(sc_p),
                "--out", str(pal_s2p),
                "--f-start-ghz", "22", "--f-stop-ghz", "34", "--n-samples", str(args.n_samples),
                "--order", str(args.order), "--metal-mode", "3d", "--mesh-scale", str(args.mesh_scale),
            ],
            check=True, capture_output=True, text=True,
            env={**os.environ, "RUSTEMS_PALACE": palace_bin},
        )
        m_js = res.stdout[res.stdout.rfind("{"):]
        pal_meta = json.loads(m_js) if m_js.startswith("{") else {"wall_s": round(time.perf_counter() - t0, 2)}
        if isinstance(pal_meta.get("out_snp"), str):
            pal_meta["out_snp"] = Path(pal_meta["out_snp"]).name
    pal_wall_s = round(time.perf_counter() - t0, 2)

    ems_rows = load_s2p(ems_s2p)
    pal_rows = load_s2p(pal_s2p)
    ems_m = extract_bpf_metrics(ems_rows)
    pal_m = extract_bpf_metrics(pal_rows)

    df0_ghz = abs(ems_m["f0_ghz"] - pal_m["f0_ghz"])
    ds21_28_db = abs(ems_m["s21_28ghz_db"] - pal_m["s21_28ghz_db"])
    print(
        f"  RustEMS RWG-MPIE: f0={ems_m['f0_ghz']:.3f} GHz  BW={ems_m['bw_3db_ghz']:.3f} GHz  "
        f"IL(28G)={ems_m['il_28ghz_db']:.2f} dB  RL(28G)={ems_m['rl_28ghz_db']:.2f} dB  "
        f"Rej(22/34G)={ems_m['rej_22ghz_db']:.1f}/{ems_m['rej_34ghz_db']:.1f} dB"
    )
    print(
        f"  Palace 3D O{args.order}   : f0={pal_m['f0_ghz']:.3f} GHz  BW={pal_m['bw_3db_ghz']:.3f} GHz  "
        f"IL(28G)={pal_m['il_28ghz_db']:.2f} dB  RL(28G)={pal_m['rl_28ghz_db']:.2f} dB  "
        f"Rej(22/34G)={pal_m['rej_22ghz_db']:.1f}/{pal_m['rej_34ghz_db']:.1f} dB ({pal_wall_s:.1f} s)"
    )
    print(f"  DELTA vs 3D Palace O{args.order}: |df0|={df0_ghz:.3f} GHz (<=0.30), |dS21(28G)|={ds21_28_db:.3f} dB (<=0.35)")

    # 3. Algebraic Hamiltonian Passive Vector Fitting (`rustems fit`)
    print("=== [BPF Signoff 3/4] Algebraic Hamiltonian Vector Fitting ===")
    vf_sp = evolved_dir / "bpf_28ghz_evolved_vf.sp"
    vf_res = subprocess.run(
        [
            rustems_bin, "fit", str(ems_s2p),
            "--out-spice", str(vf_sp), "--subckt", "BPF_28GHZ_VF",
            "--poles", "12", "--iterations", "12", "--format", "json",
        ],
        check=True, capture_output=True, text=True,
    )
    vf_pl = json.loads(vf_res.stdout)["payload"]
    if isinstance(vf_pl.get("out_spice"), str):
        vf_pl["out_spice"] = Path(vf_pl["out_spice"]).name
    print(
        f"  VF: poles={vf_pl['poles']} rms_db={vf_pl['rms_error_db']:.2f} dB "
        f"hamiltonian_passive={vf_pl['hamiltonian_passive']} imag_eig_count={vf_pl['imag_eig_count']}"
    )

    # 4. RustSpice .ac & 100 ns .tran Verification
    print("=== [BPF Signoff 4/4] RustSpice .ac & 100 ns .tran Ringdown Verification ===")

    def parse_raw(raw_p: Path) -> tuple[bool, list[str], list[list]]:
        data = raw_p.read_bytes()
        marker = b"Binary:\n"
        idx = data.index(marker)
        hdr = data[:idx].decode("utf-8", errors="replace").splitlines()
        nvars = npts = 0
        is_complex = False
        vnames: list[str] = []
        in_vars = False
        for ln in hdr:
            if ln.startswith("Flags:"):
                is_complex = "complex" in ln.lower()
            elif ln.startswith("No. Variables:"):
                nvars = int(ln.split(":")[1].strip())
            elif ln.startswith("No. Points:"):
                npts = int(ln.split(":")[1].strip())
            elif ln.startswith("Variables:"):
                in_vars = True
            elif in_vars:
                parts = ln.strip().split()
                if len(parts) >= 2 and parts[0].isdigit():
                    vnames.append(parts[1].lower())
        buf = data[idx + len(marker):]
        if is_complex:
            raw_vals = struct.unpack(f"<{npts * nvars * 2}d", buf[: npts * nvars * 16])
            cols = [
                [complex(raw_vals[(pt * nvars + v) * 2], raw_vals[(pt * nvars + v) * 2 + 1]) for pt in range(npts)]
                for v in range(nvars)
            ]
        else:
            raw_vals = struct.unpack(f"<{npts * nvars}d", buf[: npts * nvars * 8])
            cols = [[raw_vals[pt * nvars + v] for pt in range(npts)] for v in range(nvars)]
        return is_complex, vnames, cols

    ac_deck = work_dir / "bpf_vf_ac.sp"
    ac_raw = work_dir / "bpf_vf_ac.raw"
    ac_deck.write_text(f"""* 28 GHz KiCad BPF Vector-Fitted .ac Verification
.include "{vf_sp}"
Vin src 0 dc 0 ac 2
Rs src p1 50
Xbpf p1 p2 0 BPF_28GHZ_VF
Rl p2 0 50
.ac lin 25 22e9 34e9
.end
""")
    subprocess.run(
        [rustspice_bin, "run", "-q", "--raw", str(ac_raw), str(ac_deck)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _, ac_vars, ac_cols = parse_raw(ac_raw)
    ac_map = dict(zip(ac_vars, ac_cols))
    ac_freqs = [float(x.real if isinstance(x, complex) else x) for x in ac_cols[0]]
    vp2_ac = ac_map.get("v(p2)") or ac_map.get("p2") or []
    i28_ac = min(range(len(ac_freqs)), key=lambda i: abs(ac_freqs[i] - 28e9))
    ac_s21_28_db = 20.0 * math.log10(max(abs(vp2_ac[i28_ac]), 1e-12)) if vp2_ac else float("nan")
    ac_vs_ems_db = abs(ac_s21_28_db - ems_m["s21_28ghz_db"])

    tran_deck = work_dir / "bpf_vf_tran.sp"
    tran_raw = work_dir / "bpf_vf_tran.raw"
    tran_deck.write_text(f"""* 28 GHz KiCad BPF Vector-Fitted 100 ns .tran Passive Ringdown
.include "{vf_sp}"
Vin src 0 pulse(0 1 0.1n 0.05n 0.05n 0.5n 200n)
Rs src p1 50
Xbpf p1 p2 0 BPF_28GHZ_VF
Rl p2 0 50
.tran 0.05n 100n
.end
""")
    subprocess.run(
        [rustspice_bin, "run", "-q", "--raw", str(tran_raw), str(tran_deck)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _, t_vars, t_cols = parse_raw(tran_raw)
    t_map = dict(zip(t_vars, t_cols))
    vp2_t = [float(x) for x in (t_map.get("v(p2)") or t_map.get("p2") or [])]
    tran_max_abs = max((abs(x) for x in vp2_t), default=float("nan"))
    tran_tail_max = max((abs(x) for x in vp2_t[-50:]), default=float("nan"))
    tran_stable = (
        len(vp2_t) >= 100
        and all(math.isfinite(x) for x in vp2_t)
        and tran_max_abs < 5.0
        and tran_tail_max < 0.05
    )
    print(
        f"  RustSpice .ac @28G: S21={ac_s21_28_db:.2f} dB (|d|={ac_vs_ems_db:.3f} dB vs Touchstone) | "
        f"100 ns .tran: max|V|={tran_max_abs:.4f} V, tail_max={tran_tail_max:.2e} V, stable={tran_stable}"
    )

    checks = {
        "kicad_drc_zero": kicad_viol == 0 and kicad_unconn == 0,
        "delta_f0_le_0p30ghz": df0_ghz <= 0.30,
        "delta_s21_28ghz_le_0p35db": ds21_28_db <= 0.35,
        "vf_hamiltonian_passive": bool(vf_pl.get("hamiltonian_passive", False)) and int(vf_pl.get("imag_eig_count", 1)) == 0,
        "vf_rms_lt_m50db": float(vf_pl.get("rms_error_db", 0.0)) < -50.0,
        "rustspice_ac_matches_s2p": math.isfinite(ac_vs_ems_db) and ac_vs_ems_db < 0.10,
        "rustspice_tran_100ns_stable": tran_stable,
    }
    receipt = {
        "schema": "rustems.phase5_bpf_signoff.v1",
        "rsi": rsi_summary,
        "external_drc": {"kicad_cli_violations": kicad_viol, "kicad_cli_unconnected": kicad_unconn},
        "rustems_evolved_metrics": ems_m,
        "palace_3d_order2_metrics": pal_m,
        "palace_meta": pal_meta,
        "abs_delta_f0_ghz": round(df0_ghz, 4),
        "abs_delta_s21_28ghz_db": round(ds21_28_db, 4),
        "vector_fit": vf_pl,
        "rustspice_verify": {
            "ac_s21_28ghz_db": round(ac_s21_28_db, 4) if math.isfinite(ac_s21_28_db) else None,
            "ac_vs_touchstone_db": round(ac_vs_ems_db, 4) if math.isfinite(ac_vs_ems_db) else None,
            "tran_100ns_points": len(vp2_t),
            "tran_100ns_max_abs_v": round(tran_max_abs, 5) if math.isfinite(tran_max_abs) else None,
            "tran_100ns_tail_max_v": round(tran_tail_max, 6) if math.isfinite(tran_tail_max) else None,
            "tran_100ns_stable": tran_stable,
        },
        "checks": checks,
        "all_passed": bool(rsi_summary.get("all_passed", False)) and all(checks.values()),
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n")
    (evolved_dir / "bpf_signoff_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("BPF Signoff Checks:", json.dumps(checks, indent=2))
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
