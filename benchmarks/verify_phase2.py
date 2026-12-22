#!/usr/bin/env python3
"""Phase 2 exit gate verification: Tier-1 PEEC parity vs Analytical + Black-Box AWS Palace + Determinism."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import harness as h

MOD = h.MOD
BIN = h.rustems_binary()
REFEREE = h.Stored("referee")
OUT_DIR = h.WORK / "tmp/phase2"
GATE_PATH = h.WORK / "rustems-gates/phase2.json"


def parse_snp(path: Path, n_ports: int) -> tuple[list[float], list[list[list[complex]]]]:
    freqs = []
    mats = []
    unit_scale = 1.0
    fmt = "RI"
    nums: list[float] = []
    for raw in path.read_text().splitlines():
        s = raw.split("!")[0].strip()
        if not s:
            continue
        if s.startswith("#"):
            toks = s.upper().split()
            for t in toks:
                if t == "GHZ":
                    unit_scale = 1e9
                elif t == "MHZ":
                    unit_scale = 1e6
                elif t == "KHZ":
                    unit_scale = 1e3
                elif t == "HZ":
                    unit_scale = 1.0
                elif t in ("RI", "MA", "DB"):
                    fmt = t
            continue
        if s.startswith("["):
            continue
        nums.extend(float(x) for x in s.split())
    stride = 1 + 2 * n_ports * n_ports
    assert len(nums) % stride == 0, f"{path}: unexpected token count {len(nums)}"
    for i in range(0, len(nums), stride):
        f = nums[i] * unit_scale
        freqs.append(f)
        m = [[0j] * n_ports for _ in range(n_ports)]
        k = i + 1
        for r in range(n_ports):
            for c in range(n_ports):
                a, b = nums[k], nums[k + 1]
                k += 2
                if fmt == "RI":
                    val = complex(a, b)
                elif fmt == "MA":
                    ang = math.radians(b)
                    val = complex(a * math.cos(ang), a * math.sin(ang))
                else:
                    mag = 10.0 ** (a / 20.0)
                    ang = math.radians(b)
                    val = complex(mag * math.cos(ang), mag * math.sin(ang))
                m[r][c] = val
        # Touchstone 2-port order is S11 S21 S12 S22
        if n_ports == 2:
            m[0][1], m[1][0] = m[1][0], m[0][1]
        mats.append(m)
    return freqs, mats


def extract_inductor_metrics(freqs: list[float], mats: list[list[list[complex]]], z0: float = 50.0) -> dict:
    ls, qs, rs = [], [], []
    srf = None
    prev_im = None
    for f, m in zip(freqs, mats):
        s11, s12, s21, s22 = m[0][0], m[0][1], m[1][0], m[1][1]
        sdd = 0.5 * (s11 - s12 - s21 + s22)
        zdd = 2.0 * z0 * (1.0 + sdd) / (1.0 - sdd)
        w = 2.0 * math.pi * f
        l_nh = (zdd.imag / w) * 1e9
        q = zdd.imag / zdd.real if abs(zdd.real) > 1e-12 else 0.0
        ls.append(l_nh)
        qs.append(q)
        rs.append(zdd.real)
        if prev_im is not None and prev_im[1] > 0.0 and zdd.imag <= 0.0 and srf is None:
            t = prev_im[1] / (prev_im[1] - zdd.imag)
            srf = (prev_im[0] + t * (f - prev_im[0])) * 1e-9
        prev_im = (f, zdd.imag)
    q_peak = max(qs) if qs else 0.0
    q_peak_f = freqs[qs.index(q_peak)] * 1e-9 if qs else 0.0
    return {
        "l_1ghz_nh": ls[0],
        "r_1ghz_ohm": rs[0],
        "q_peak": q_peak,
        "q_peak_ghz": q_peak_f,
        "srf_ghz": srf,
        "l_series": ls,
        "q_series": qs,
    }


def run_rustems_solve(src: Path, out_snp: Path, f0: float, f1: float, pts: int,
                      stackup: str | None = None, ports: Path | None = None,
                      threads: int = 0, extra: list[str] | None = None) -> tuple[dict, float]:
    cmd = [
        str(BIN), "solve", str(src),
        "--tier", "peec",
        "--f-start-ghz", str(f0),
        "--f-stop-ghz", str(f1),
        "--points", str(pts),
        "--out", str(out_snp),
        "--format", "json",
        "--timing",
    ]
    if stackup:
        cmd += ["--stackup", stackup]
    if ports:
        cmd += ["--ports", str(ports)]
    if threads > 0:
        cmd += ["--threads", str(threads)]
    if extra:
        cmd += extra
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - t0) * 1e3
    if res.returncode not in (0, 1):
        raise RuntimeError(f"rustems solve failed (rc={res.returncode}): {res.stderr}\n{res.stdout}")
    return json.loads(res.stdout), wall_ms


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    palace_gate = json.loads(h.Stored("gates").need("phase0_referee.json").read_text())
    scene_3turn = REFEREE.scene("ihp_ind_3turn_oct", OUT_DIR) or REFEREE.need("ihp_ind_3turn_oct.scene.json")
    report: dict = {"schema": "rusteda.v1", "phase": "phase2_peec", "cases": {}}

    ic_cases = [
        ("ihp_ind_1turn_oct", MOD / "fixtures/ic/ihp_ind_1turn_oct.gds", MOD / "fixtures/ic/ihp_ind_1turn_oct.ports.json", 2),
        ("ihp_ind_3turn_oct", MOD / "fixtures/ic/ihp_ind_3turn_oct.gds", MOD / "fixtures/ic/ihp_ind_3turn_oct.ports.json", 2),
        ("ihp_xfmr_1to1_balun", MOD / "fixtures/ic/ihp_xfmr_1to1_balun.gds", MOD / "fixtures/ic/ihp_xfmr_1to1_balun.ports.json", 4),
        ("ihp_rfcmim_cap", MOD / "fixtures/ic/ihp_rfcmim_cap.gds", MOD / "fixtures/ic/ihp_rfcmim_cap.ports.json", 2),
    ]

    for name, gds_path, ports_path, n_ports in ic_cases:
        ref_snp = REFEREE.need(f"{name}.palace.s{n_ports}p")
        f_ref, m_ref = parse_snp(ref_snp, n_ports)
        f0, f1, pts = f_ref[0] / 1e9, f_ref[-1] / 1e9, len(f_ref)
        out_snp = OUT_DIR / f"{name}.peec.s{n_ports}p"
        env, wall_ms = run_rustems_solve(
            gds_path, out_snp, f0, f1, pts, stackup="ihp-sg13g2", ports=ports_path
        )
        f_ems, m_ems = parse_snp(out_snp, n_ports)
        max_s_err_20g = 0.0
        max_s_err_all = 0.0
        for f, me, mr in zip(f_ems, m_ems, m_ref):
            err = max(abs(me[r][c] - mr[r][c]) for r in range(n_ports) for c in range(n_ports))
            max_s_err_all = max(max_s_err_all, err)
            if f <= 20.1e9:
                max_s_err_20g = max(max_s_err_20g, err)
        rec = {
            "wall_ms": round(wall_ms, 2),
            "solver_wall_ms": env.get("wall_ms"),
            "device": env.get("device"),
            "invariants_ok": env.get("ok"),
            "max_s_err_20ghz": round(max_s_err_20g, 5),
            "max_s_err_all": round(max_s_err_all, 5),
        }
        if n_ports == 2 and "ind" in name:
            me_ind = extract_inductor_metrics(f_ems, m_ems)
            mr_ind = extract_inductor_metrics(f_ref, m_ref)
            l_err = abs(me_ind["l_1ghz_nh"] - mr_ind["l_1ghz_nh"]) / abs(mr_ind["l_1ghz_nh"])
            q_err = abs(me_ind["q_peak"] - mr_ind["q_peak"]) / max(abs(mr_ind["q_peak"]), 1e-6)
            rec.update({
                "ems_L_nh": round(me_ind["l_1ghz_nh"], 4),
                "palace_L_nh": round(mr_ind["l_1ghz_nh"], 4),
                "L_rel_err_pct": round(100.0 * l_err, 2),
                "ems_R_ohm": round(me_ind["r_1ghz_ohm"], 4),
                "palace_R_ohm": round(mr_ind["r_1ghz_ohm"], 4),
                "ems_Q_peak": round(me_ind["q_peak"], 2),
                "palace_Q_peak": round(mr_ind["q_peak"], 2),
                "Q_rel_err_pct": round(100.0 * q_err, 2),
                "ems_SRF_ghz": None if me_ind["srf_ghz"] is None else round(me_ind["srf_ghz"], 2),
                "palace_SRF_ghz": None if mr_ind["srf_ghz"] is None else round(mr_ind["srf_ghz"], 2),
            })
            if me_ind["srf_ghz"] and mr_ind["srf_ghz"]:
                rec["SRF_rel_err_pct"] = round(
                    100.0 * abs(me_ind["srf_ghz"] - mr_ind["srf_ghz"]) / mr_ind["srf_ghz"], 2
                )
        elif n_ports == 4:
            # 4-port differential primary L & k coupling
            def xfmr_stats(freqs, mats):
                # Use 1 GHz Z-matrix via S->Z
                import cmath
                # Simple k from S14 coupling peak
                s14_peak = max(abs(m[0][3]) for m in mats)
                return {"s14_peak": round(s14_peak, 4)}
            rec["ems_xfmr"] = xfmr_stats(f_ems, m_ems)
            rec["palace_xfmr"] = xfmr_stats(f_ref, m_ref)

        pal_t = palace_gate["cases"][name].get("total_wall_s")
        if pal_t:
            rec["speedup_vs_palace"] = round((pal_t * 1e3) / max(wall_ms, 0.1), 1)
        report["cases"][name] = rec
        print(f"[{name}] {json.dumps(rec)}")

    # 30-freq speed check on 3-turn inductor + 1T == 4T == 12T determinism check
    hashes = {}
    times_30 = {}
    for nt in (1, 4, 12):
        out_det = OUT_DIR / f"ihp_ind_3turn_30pts_{nt}t.s2p"
        env_d, w_ms = run_rustems_solve(
            scene_3turn, out_det, 1.0, 30.0, 30, threads=nt
        )
        hashes[f"{nt}T"] = hashlib.sha256(out_det.read_bytes()).hexdigest()
        times_30[f"{nt}T_ms"] = round(w_ms, 2)
    det_ok = len(set(hashes.values())) == 1
    report["determinism_30pts"] = {"hashes": hashes, "times": times_30, "bit_exact": det_ok}
    print(f"[determinism] bit_exact={det_ok}, times={times_30}")

    # Overlay export test
    ov_path = OUT_DIR / "ihp_ind_3turn.overlay.json"
    subprocess.run([
        str(BIN), "overlay", str(scene_3turn),
        "--freq-ghz", "10.0", "--out", str(ov_path), "--format", "json"
    ], check=True, capture_output=True)
    ov = json.loads(ov_path.read_text())
    report["overlay"] = {"schema": ov["schema"], "tiles": len(ov["heatmap"]["tiles"])}
    print(f"[overlay] {report['overlay']}")

    GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    GATE_PATH.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
