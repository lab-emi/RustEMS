# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Shared parts of the RustEMS benchmark scripts.

Finds the release binary and the stored referee data, times commands, compares
Touchstone files and writes receipts. A value that was not measured is `null`
or an error here, never a remembered number.
"""
from __future__ import annotations

import cmath
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import time

MOD = Path(__file__).resolve().parents[1]
# Build outputs and referee data live next to the suite when RustEMS is its submodule.
SUITE = MOD.parents[1] if (MOD.parents[1] / "modules" / MOD.name).is_dir() else MOD
WORK = SUITE / ".work"


class HarnessError(RuntimeError):
    """A missing input or a failed run. The caller stops without writing a receipt."""


# ---------------------------------------------------------------- discovery


def rustems_binary(named: str | None = None) -> Path:
    """The release binary: `named`, `$RUSTEMS_BIN`, or the newest build location that has one."""
    named = named or os.environ.get("RUSTEMS_BIN")
    if named:
        places = [Path(named).expanduser()]
    else:
        targets = [os.environ.get("CARGO_TARGET_DIR"), WORK / "target" / "RustEMS", MOD / "target"]
        places = [Path(t) / "release" / "rustems" for t in targets if t]
    for place in places:
        if place.is_file() and os.access(place, os.X_OK):
            return place.resolve()
    raise HarnessError(
        "no release `rustems` binary at " + " or ".join(map(str, places))
        + "; run `cargo build --release --bin rustems` or pass --bin"
    )


class Stored:
    """Referee data and earlier results kept outside git, for example `v02-referee`.

    They live in `.work/rustems-<kind>`. Files from before the RustEMX -> RustEMS rename
    are still in `.work/rustemx-<kind>` and are found there.
    """

    def __init__(self, kind: str, named: str | None = None):
        if named and not Path(named).expanduser().is_dir():
            raise HarnessError(f"{named} is not a directory")
        self.places = [Path(named).expanduser()] if named else [WORK / f"rustems-{kind}", WORK / f"rustemx-{kind}"]

    def __str__(self) -> str:
        return " and ".join(str(p) for p in self.places if p.is_dir()) or f"none ({self.places[0]} does not exist)"

    def file(self, name: str) -> Path | None:
        return next((p / name for p in self.places if (p / name).is_file()), None)

    def need(self, name: str) -> Path:
        path = self.file(name)
        if path is None:
            raise HarnessError(f"{name} is not in {' or '.join(map(str, self.places))}")
        return path

    def json(self, name: str) -> dict | None:
        path = self.file(name)
        return load_json(path) if path else None

    def scene(self, name: str, into: Path) -> Path | None:
        """A copy of the stored layout `<name>.scene.json` with today's schema names."""
        path = self.file(f"{name}.scene.json")
        if path is None:
            return None
        copy = into / path.name
        copy.write_text(path.read_text().replace('"rustemx.', '"rustems.'))
        return copy


def load_json(path: Path) -> dict:
    """A stored JSON result with today's key names."""

    def rename(value):
        if isinstance(value, dict):
            return {re.sub(r"emx(?=_|$)", "ems", k): rename(v) for k, v in value.items()}
        return [rename(v) for v in value] if isinstance(value, list) else value

    return rename(json.loads(path.read_text()))


# -------------------------------------------------------------- provenance


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tool_version(cmd: list[str]) -> str | None:
    """First line of a tool's version output, or `None` if the tool does not run."""
    if shutil.which(cmd[0]) is None:
        return None
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    text = (res.stdout or res.stderr).strip()
    return text.splitlines()[0] if res.returncode == 0 and text else None


def host() -> dict:
    mem = tool_version(["sysctl", "-n", "hw.memsize"])
    mac = platform.mac_ver()[0]
    return {
        "cpu": tool_version(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "logical_cores": os.cpu_count(),
        "ram_gib": int(mem) // 1024**3 if mem else None,
        "os": f"macOS {mac} {platform.machine()}" if mac else platform.platform(),
        "rustc": tool_version([os.environ.get("RUSTC", "rustc"), "--version"]),
        "load_average_1min": round(os.getloadavg()[0], 2),
    }


def binary_facts(binary: Path) -> dict:
    def git(*args: str) -> str | None:
        res = subprocess.run(["git", "-C", str(MOD), *args], capture_output=True, text=True, check=False)
        return res.stdout.strip() if res.returncode == 0 else None

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {
        "version": tool_version([str(binary), "--version"]),
        "sha256": sha256_file(binary),
        "source_commit": git("rev-parse", "HEAD"),
        "source_modified": None if dirty is None else bool(dirty),
    }


def today() -> str:
    return datetime.date.today().isoformat()


# ------------------------------------------------------------------ timing


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, **kwargs)
    if res.returncode != 0:
        raise HarnessError(f"exit {res.returncode}: {' '.join(cmd)}\n{(res.stderr or res.stdout)[-2000:]}")
    return res


def json_of(res: subprocess.CompletedProcess) -> dict:
    return json.loads(res.stdout)


def timed(cmd: list[str], reps: int = 3) -> tuple[float, dict]:
    """Median wall time in ms of `reps` runs after one warmup, and the last JSON envelope."""
    times = []
    for i in range(reps + 1):
        t0 = time.perf_counter()
        res = run(cmd)
        if i > 0:
            times.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(times), 2), json_of(res)


def once_with_rss(cmd: list[str]) -> tuple[float, float | None, dict]:
    """Wall time in s and peak RSS in MiB of one run, and its JSON envelope."""
    t0 = time.perf_counter()
    res = run(["/usr/bin/time", "-l", *cmd])
    wall_s = round(time.perf_counter() - t0, 3)
    rss = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
    return wall_s, round(int(rss.group(1)) / 1024.0**2, 2) if rss else None, json_of(res)


# ---------------------------------------------------------------- networks

Matrix = list[list[complex]]


class Network:
    """S-parameters of one Touchstone 1.x file; frequencies in GHz."""

    def __init__(self, path: Path, ports: int | None = None):
        if ports is None:
            m = re.fullmatch(r"\.s(\d+)p", path.suffix.lower())
            if not m:
                raise HarnessError(f"{path}: the number of ports is not in the file name")
            ports = int(m.group(1))
        unit, form, self.z0 = 1.0, "MA", 50.0
        numbers: list[float] = []
        for raw in path.read_text().splitlines():
            line = raw.split("!")[0].strip()
            if line.startswith("#"):
                tokens = line[1:].upper().split()
                unit = next((u for n, u in (("GHZ", 1.0), ("MHZ", 1e-3), ("KHZ", 1e-6), ("HZ", 1e-9)) if n in tokens), 1.0)
                form = next((t for t in tokens if t in ("RI", "MA", "DB")), "MA")
                if "R" in tokens:
                    self.z0 = float(tokens[tokens.index("R") + 1])
            elif line and not line.startswith("["):
                numbers.extend(float(x) for x in line.split())
        stride = 1 + 2 * ports * ports
        if not numbers or len(numbers) % stride:
            raise HarnessError(f"{path}: {len(numbers)} numbers do not make {ports}-port rows")
        self.path, self.ports = path, ports
        self.freqs: list[float] = []
        self.s: list[Matrix] = []
        for i in range(0, len(numbers), stride):
            pairs = zip(numbers[i + 1 : i + stride : 2], numbers[i + 2 : i + stride : 2])
            if form == "RI":
                flat = [complex(a, b) for a, b in pairs]
            else:
                flat = [cmath.rect(a if form == "MA" else 10 ** (a / 20), math.radians(b)) for a, b in pairs]
            m = [flat[r * ports : (r + 1) * ports] for r in range(ports)]
            if ports == 2:  # two-port files list S21 before S12
                m = [[m[0][0], m[1][0]], [m[0][1], m[1][1]]]
            self.freqs.append(numbers[i] * unit)
            self.s.append(m)

    def z(self, k: int) -> Matrix:
        n = range(self.ports)
        s = self.s[k]
        a = [[(i == j) - s[i][j] for j in n] for i in n]
        b = [[self.z0 * ((i == j) + s[i][j]) for j in n] for i in n]
        return _solve(a, b)


def _solve(a: Matrix, b: Matrix) -> Matrix:
    """`a^-1 b` by Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    m = [list(map(complex, ra)) + list(map(complex, rb)) for ra, rb in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        pivot = m[i][i]
        m[i] = [x / pivot for x in m[i]]
        for r in range(n):
            if r != i and m[r][i]:
                f = m[r][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [row[n:] for row in m]


def shared_points(a: Network, b: Network, f_max_ghz: float = math.inf) -> list[tuple[int, int]]:
    """Index pairs of the frequencies both sweeps contain. Neighbours are never substituted."""
    if a.ports != b.ports:
        raise HarnessError(f"{a.path} has {a.ports} ports, {b.path} has {b.ports}")
    at = {round(f, 4): j for j, f in enumerate(b.freqs)}
    pairs = [(i, at[round(f, 4)]) for i, f in enumerate(a.freqs) if f <= f_max_ghz and round(f, 4) in at]
    if not pairs:
        raise HarnessError(f"{a.path} and {b.path} share no frequency")
    return pairs


def driven_ports(net: Network) -> list[int]:
    """Ports the file has data for; a referee run that drove only some leaves the other columns zero."""
    return [c for c in range(net.ports) if any(s[r][c] for s in net.s for r in range(net.ports))]


def max_ds(
    a: Network, b: Network, f_max_ghz: float = math.inf,
    into: list[int] | None = None, driven: list[int] | None = None,
) -> float:
    """Largest `|S_a - S_b|` over the shared frequencies, `b` being the reference.

    Compares the waves `into` every port (default) from each `driven` port the reference has.
    """
    rows = range(a.ports) if into is None else into
    cols = driven_ports(b) if driven is None else driven
    return max(
        abs(a.s[i][r][c] - b.s[j][r][c])
        for i, j in shared_points(a, b, f_max_ghz) for r in rows for c in cols
    )


def max_phase_deg(a: Network, b: Network, f_max_ghz: float = math.inf) -> float:
    """Largest phase difference of `S21` over the shared frequencies."""
    return max(
        abs(math.degrees(cmath.phase(a.s[i][1][0] / b.s[j][1][0])))
        for i, j in shared_points(a, b, f_max_ghz)
    )


def max_line_z0_error_pct(a: Network, b: Network, f_max_ghz: float = math.inf) -> float:
    """Largest difference of the line impedance `Re sqrt(B/C)` of two two-ports, in percent."""

    def z0(net: Network, k: int) -> float:
        (s11, s12), (s21, s22) = net.s[k]
        b_c = ((1 + s11) * (1 + s22) - s12 * s21) / ((1 - s11) * (1 - s22) - s12 * s21)
        return abs((net.z0 * cmath.sqrt(b_c)).real)

    return max(abs(100.0 * (z0(a, i) / z0(b, j) - 1.0)) for i, j in shared_points(a, b, f_max_ghz))


def coil_metrics(net: Network) -> dict:
    """Differential L at the lowest frequency, highest sampled Q and first self-resonance.

    The coil is between ports 1 and 2; every other port is open.
    """
    impedance = []
    for k in range(len(net.freqs)):
        z = net.z(k)
        y = _solve([row[:2] for row in z[:2]], [[1.0, 0.0], [0.0, 1.0]])
        impedance.append(4.0 / (y[0][0] + y[1][1] - y[0][1] - y[1][0]))
    srf = None
    for (fa, za), (fb, zb) in zip(zip(net.freqs, impedance), zip(net.freqs[1:], impedance[1:])):
        if za.imag > 0.0 >= zb.imag:
            srf = round(fa + (fb - fa) * za.imag / (za.imag - zb.imag), 3)
            break
    return {
        "l_nh": round(impedance[0].imag / (2.0 * math.pi * net.freqs[0]), 4),
        "q_peak": round(max(z.imag / z.real for z in impedance), 2),
        "srf_ghz": srf,
    }


def percent(value: float | None, reference: float | None) -> float | None:
    return None if value is None or not reference else round(100.0 * (value / reference - 1.0), 2)


# ----------------------------------------------------------------- output


def write_receipt(receipt: dict, outputs: list[Path], cap_bytes: int = 65536) -> None:
    text = json.dumps(receipt, indent=2) + "\n"
    size = len(text.encode())
    if size > cap_bytes:
        raise HarnessError(f"the receipt has {size} bytes, more than the {cap_bytes} allowed")
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path} ({size} bytes)")
