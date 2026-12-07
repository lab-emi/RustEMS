#!/usr/bin/env python3
"""Phase 3 verification: Tier-2 Full-Wave MPIE/MoM + AFS parity vs black-box AWS Palace Order 2."""
from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT / "modules/RustEMX"
BIN = ROOT / ".work/target/RustEMX/release/rustemx"
REF_DIR = ROOT / ".work/rustemx-referee"
OUT_DIR = ROOT / ".work/tmp/phase3"
sys.path.insert(0, str(MOD / "benchmarks"))
import verify_phase2 as vp  # noqa: E402


def run_fw(src: Path, out_snp: Path, f0: float, f1: float, pts: int,
           afs: bool = False, ports: Path | None = None, extra: list[str] | None = None) -> tuple[dict, float]:
    cmd = [
        str(BIN), "solve", str(src), "--tier", "full-wave",
        "--f-start-ghz", str(f0), "--f-stop-ghz", str(f1), "--points", str(pts),
        "--out", str(out_snp), "--format", "json", "--timing",
    ]
    if afs:
        cmd.append("--afs")
    if ports:
        cmd += ["--ports", str(ports)]
    if extra:
        cmd += extra
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    ms = (time.perf_counter() - t0) * 1e3
    if res.returncode not in (0, 1):
        raise RuntimeError(f"rustemx solve failed ({res.returncode}): {res.stderr}\n{res.stdout}")
    return json.loads(res.stdout), ms


def compare_case(name: str, sc: Path, ref_snp: Path, n_ports: int, f0: float, f1: float, pts: int,
                 extra: list[str] | None = None) -> dict:
    out = OUT_DIR / f"{name}.fw.s{n_ports}p"
    env, ms = run_fw(sc, out, f0, f1, pts, extra=extra)
    fe, me = vp.parse_snp(out, n_ports)
    fr, mr = vp.parse_snp(ref_snp, n_ports)
    pl = env["payload"]
    print(f"=== {name} Full-Wave ({ms:.1f} ms, Nn={pl['num_nodes']}, Nb={pl['num_branches']}, inv_ok={env['ok']}) ===")
    max_s = 0.0
    max_s_60 = 0.0
    max_ph = 0.0
    for f, a, b in zip(fe, me, mr):
        ds = max(abs(a[r][c] - b[r][c]) for r in range(n_ports) for c in range(n_ports))
        max_s = max(max_s, ds)
        if f <= 60.1e9:
            max_s_60 = max(max_s_60, ds)
        s21e, s21r = a[1][0], b[1][0]
        ph_diff = abs((math.degrees(cmath.phase(s21e / s21r)) + 180) % 360 - 180) if abs(s21r) > 0.1 else 0.0
        max_ph = max(max_ph, ph_diff)
        s11e_db = 20 * math.log10(max(abs(a[0][0]), 1e-12))
        s11r_db = 20 * math.log10(max(abs(b[0][0]), 1e-12))
        s21e_db = 20 * math.log10(max(abs(s21e), 1e-12))
        s21r_db = 20 * math.log10(max(abs(s21r), 1e-12))
        print(f"  f={f/1e9:6.2f}G: |S11|={s11e_db:6.2f}/{s11r_db:6.2f}dB | |S21|={s21e_db:6.2f}/{s21r_db:6.2f}dB | dPh={ph_diff:5.2f}deg | dS={ds:.4f}")
    print(f"  --> max|dS|={max_s:.4f} (<=60G: {max_s_60:.4f}), max|dPhase|={max_ph:.2f} deg")
    return {"wall_ms": round(ms, 1), "inv_ok": env["ok"], "max_s": round(max_s, 4),
            "max_s_60": round(max_s_60, 4), "max_ph_deg": round(max_ph, 2)}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("microstrip_50ohm_ro4350b", MOD / "fixtures/analytical/microstrip_50ohm_ro4350b.scene.json",
         REF_DIR / "microstrip_50ohm_ro4350b.palace.s2p", 2, 1.0, 40.0, 9),
        ("gcpw_50ohm_ro4350b", MOD / "fixtures/analytical/gcpw_50ohm_ro4350b.scene.json",
         REF_DIR / "gcpw_50ohm_ro4350b.palace.s2p", 2, 1.0, 40.0, 9),
        ("via_cylindrical_ro4350b", MOD / "fixtures/analytical/via_cylindrical_ro4350b.scene.json",
         REF_DIR / "via_cylindrical_ro4350b.palace.s2p", 2, 1.0, 40.0, 9),
        ("ihp_ind_1turn_oct", REF_DIR / "ihp_ind_1turn_oct.scene.json",
         REF_DIR / "ihp_ind_1turn_oct.palace.s2p", 2, 1.0, 40.0, 7),
        ("ihp_cpw_50ohm_tm2", REF_DIR / "ihp_cpw_50ohm_tm2.scene.json",
         REF_DIR / "ihp_cpw_50ohm_tm2.palace.s2p", 2, 1.0, 110.0, 9),
    ]
    for name, sc, ref, np_, f0, f1, pts in cases:
        if sc.is_file() and ref.is_file():
            compare_case(name, sc, ref, np_, f0, f1, pts)

    # Also test broadband 201-pt AFS speed & accuracy on microstrip_50ohm_ro4350b
    out_afs = OUT_DIR / "microstrip_afs_201.s2p"
    env_afs, ms_afs = run_fw(
        MOD / "fixtures/analytical/microstrip_50ohm_ro4350b.scene.json",
        out_afs, 1.0, 40.0, 201, afs=True
    )
    pl_afs = env_afs["payload"]
    print(f"=== AFS 201-pt microstrip: {ms_afs:.1f} ms, evals={pl_afs['actual_freq_solves']}, inv_ok={env_afs['ok']} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
