#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Run 6-parameter Sim-to-Real stackup calibration via `rustemx calibrate` (bounded L-BFGS-B)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

THIS_DIR = Path(__file__).resolve().parent


def find_repo_root() -> Path:
    cur = THIS_DIR
    for _ in range(6):
        if (cur / ".work").is_dir() or (cur / "apps").is_dir():
            return cur
        cur = cur.parent
    return THIS_DIR.parents[3]


def resolve_rustemx(repo_root: Path) -> str:
    if os.environ.get("RUSTEMX_BIN"):
        return os.environ["RUSTEMX_BIN"]
    cand = repo_root / ".work/target/RustEMX/release/rustemx"
    if cand.is_file():
        return str(cand)
    found = shutil.which("rustemx")
    if found:
        return found
    raise FileNotFoundError("Could not find rustemx; set $RUSTEMX_BIN")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 6-parameter IHP Sim-to-Real calibration via rustemx calibrate")
    ap.add_argument("--max-iters", type=int, default=24)
    ap.add_argument("--holdout-every", type=int, default=3)
    ap.add_argument("--tier", default="peec", choices=("peec", "full-wave"))
    ap.add_argument("--out-receipt", default=str(THIS_DIR / "calibration_receipt.json"))
    args = ap.parse_args()

    repo_root = find_repo_root()
    rustemx_bin = resolve_rustemx(repo_root)
    mod_root = THIS_DIR.parents[1]
    gds_path = mod_root / "fixtures/ic/ihp_ind_1turn_oct.gds"
    ports_path = mod_root / "fixtures/ic/ihp_ind_1turn_oct.ports.json"
    nom_stackup = THIS_DIR / "nominal_stackup.json"
    target_s2p = THIS_DIR / "target_corner_palace_o2.s2p"
    params_json = THIS_DIR / "params.json"
    out_stackup = THIS_DIR / "calibrated_stackup.json"

    t0 = time.perf_counter()
    res = subprocess.run(
        [
            rustemx_bin, "calibrate", str(gds_path),
            "--stackup", str(nom_stackup),
            "--ports", str(ports_path),
            "--target", str(target_s2p),
            "--params", str(params_json),
            "--tier", args.tier,
            "--max-iters", str(args.max_iters),
            "--holdout-every", str(args.holdout_every),
            "--out-stackup", str(out_stackup),
            "--format", "json", "--timing",
        ],
        check=True, capture_output=True, text=True,
    )
    wall_s = time.perf_counter() - t0
    env = json.loads(res.stdout)
    pl = env["payload"]

    checks = {
        "iters_lt_25": int(pl["iterations"]) < 25,
        "wall_lt_10s": wall_s < 10.0,
        "holdout_reduction_ge_50pct": float(pl["holdout_rms_reduction_pct"]) >= 50.0,
        "holdout_rms_after_le_0p025": float(pl["holdout_rms_after"]) <= 0.025,
        "out_stackup_written": out_stackup.is_file(),
    }
    receipt = {
        "schema": "rustemx.sim2real_calibrate_receipt.v1",
        "device": env["device"],
        "wall_s": round(wall_s, 3),
        "tier": args.tier,
        "iterations": pl["iterations"],
        "converged": pl["converged"],
        "train_frequencies": pl["train_frequencies"],
        "holdout_frequencies": pl["holdout_frequencies"],
        "train_rms_before": pl["train_rms_before"],
        "train_rms_after": pl["train_rms_after"],
        "holdout_rms_before": pl["holdout_rms_before"],
        "holdout_rms_after": pl["holdout_rms_after"],
        "holdout_rms_reduction_pct": pl["holdout_rms_reduction_pct"],
        "parameters": pl["parameters"],
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    Path(args.out_receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"Sim2Real Calibrate ({wall_s:.2f}s, {pl['iterations']} iters): "
        f"train RMS {pl['train_rms_before']:.4f} -> {pl['train_rms_after']:.5f} | "
        f"holdout RMS {pl['holdout_rms_before']:.4f} -> {pl['holdout_rms_after']:.5f} "
        f"(-{pl['holdout_rms_reduction_pct']:.1f}%)"
    )
    for p in pl["parameters"]:
        print(f"  {p['name']:18s}: {p['initial']:.5g} -> {p['calibrated']:.5g}  (bounds [{p['min']:.4g}, {p['max']:.4g}])")
    print("Checks:", json.dumps(checks, indent=2))
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
