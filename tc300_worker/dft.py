"""Quantum ESPRESSO runner for Stage 3: one plain PBE energy at a fixed geometry.

Settings tested on 10 known materials (trial, 2026-12-16): PBE, SSSP 1.3.0 efficiency pseudopotentials, k-spacing
0.20 1/Angstrom, cold smearing 0.01 Ry, non-magnetic. Cutoffs are the largest any element of the chemical system
asks for, so every energy on one hull is comparable.

Nothing is bundled: Quantum ESPRESSO (GPL-2.0-or-later) is installed by the volunteer, and the pseudopotentials
(SSSP 1.3.0, CC BY 4.0, Materials Cloud) are fetched by `tc300-worker stage3 setup`.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

RY_EV = 13.605693123
KSPACE = 0.20            # 1/Angstrom, 2 pi included
DEGAUSS_RY = 0.01        # cold (Marzari-Vanderbilt) smearing
SETTINGS_ID = "qe-pbe-sssp1.3e-k020-mv001-nm"      # part of every cache key: change it with the settings
SSSP_URL = "https://archive.materialscloud.org/api/records/rcyfm-68h65/files/{}/content"
SSSP_FILES = {   # name -> SHA-256
    "SSSP_1.3.0_PBE_efficiency.json": "2c8642a70308ecd072a209a30c160bf51423560bb202116cb31fd5275eff814a",
    "SSSP_1.3.0_PBE_efficiency.tar.gz": "7a85b71fa3d68df1b5ed33c55c7057681fbf10377ae3b3eac9392924d9189f12"}


class DftError(RuntimeError):
    """The calculation could not be done on this computer (missing program, too big, not converged)."""


class DftTooBig(DftError):
    """Needs more memory than this computer offers."""


@dataclass
class DftSettings:
    pw: str | None = None            # path of pw.x; default: TC300_PW, then PATH
    pseudo_dir: Path | None = None   # default: <cache>/dft/pseudo
    jobs: int = 1                    # calculations at once, one core each
    max_gb: float = 4.0              # memory limit of ONE calculation
    max_minutes: float = 360.0       # time limit of one calculation
    cancel: threading.Event = field(default_factory=threading.Event)   # set: stop running calculations


def find_pw(explicit: str | None = None) -> Path:
    p = explicit or os.environ.get("TC300_PW") or shutil.which("pw.x") or shutil.which("pw")
    if not p or not Path(p).is_file():
        raise DftError("Quantum ESPRESSO (pw.x) not found: install it and pass --pw PATH or set TC300_PW (see README, Stage 3)")
    return Path(p).resolve()


# ---------------------------------------------------------------- pseudopotentials
def setup_pseudos(target: Path, log=print) -> None:
    """Download SSSP 1.3.0 efficiency (about 60 MB) from Materials Cloud and unpack it, checksums verified."""
    import requests
    target.mkdir(parents=True, exist_ok=True)
    for name, want in SSSP_FILES.items():
        f = target / name
        if not (f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == want):
            log(f"  downloading {name} from Materials Cloud…")
            r = requests.get(SSSP_URL.format(name), timeout=600, headers={"User-Agent": "tc300-worker"})
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != want:
                raise DftError(f"{name}: wrong checksum, not used")
            f.write_bytes(r.content)
    with tarfile.open(target / "SSSP_1.3.0_PBE_efficiency.tar.gz") as t:
        for m in t.getmembers():
            name = Path(m.name).name                 # flat: never write outside the target folder
            if m.isfile() and name.lower().endswith(".upf"):
                (target / name).write_bytes(t.extractfile(m).read())
    log(f"  pseudopotentials ready in {target} (SSSP 1.3.0 PBE efficiency, CC BY 4.0)")


def load_sssp(pseudo_dir: Path) -> dict:
    f = pseudo_dir / "SSSP_1.3.0_PBE_efficiency.json"
    if not f.exists():
        raise DftError("pseudopotentials missing: run `tc300-worker stage3 setup` first")
    return json.loads(f.read_text())


def check_pseudos(sssp: dict, pseudo_dir: Path, elements) -> None:
    for el in elements:
        if el not in sssp:
            raise DftError(f"no pseudopotential for {el}")
        f = pseudo_dir / sssp[el]["filename"]
        if not f.exists() or hashlib.md5(f.read_bytes()).hexdigest() != sssp[el]["md5"]:
            raise DftError(f"pseudopotential of {el} missing or changed: run `tc300-worker stage3 setup`")


def cutoffs(sssp: dict, elements) -> tuple[float, float]:
    return max(sssp[e]["cutoff_wfc"] for e in elements), max(sssp[e]["cutoff_rho"] for e in elements)


# ---------------------------------------------------------------- one calculation
def kgrid(structure) -> list[int]:
    return [max(1, math.ceil(x / KSPACE - 1e-9)) for x in structure.lattice.reciprocal_lattice.abc]


def pw_input(s, sssp: dict, pseudo_dir: Path, ecut: float, erho: float) -> str:
    els = sorted({x.specie.symbol for x in s})
    L = ["&control", f" calculation='scf', prefix='x', outdir='./tmp', pseudo_dir='{Path(pseudo_dir).as_posix()}',",
         " tprnfor=.true., tstress=.true., disk_io='none'", "/", "&system",
         f" ibrav=0, nat={len(s)}, ntyp={len(els)}, ecutwfc={ecut:g}, ecutrho={erho:g},",
         f" occupations='smearing', smearing='mv', degauss={DEGAUSS_RY}", "/", "&electrons",
         f" conv_thr={1e-8 * len(s):.1e}, mixing_beta=0.4, electron_maxstep=150", "/", "ATOMIC_SPECIES"]
    L += [f" {e} 1.0 {sssp[e]['filename']}" for e in els]
    L += ["CELL_PARAMETERS angstrom"] + [" " + " ".join(f"{v:.8f}" for v in r) for r in s.lattice.matrix]
    L += ["ATOMIC_POSITIONS crystal"]
    L += [f" {x.specie.symbol} " + " ".join(f"{v:.8f}" for v in x.frac_coords) for x in s]
    return "\n".join(L + ["K_POINTS automatic", " {} {} {} 0 0 0".format(*kgrid(s))]) + "\n"


def parse_output(txt: str, natoms: int) -> dict:
    e = re.findall(r"^!\s+total energy\s+=\s+(\S+) Ry", txt, re.M)
    pr = re.findall(r"P=\s*(-?[\d.]+)", txt)
    kp = re.search(r"number of k points=\s*(\d+)", txt)
    ver = re.search(r"Program PWSCF v\.(\S+)", txt)
    return {"ok": bool(e) and "JOB DONE" in txt and "convergence NOT achieved" not in txt,
            "ePerAtom": float(e[-1]) * RY_EV / natoms if e else None,
            "pressureGPa": float(pr[-1]) / 10 if pr else None, "kpoints": int(kp[1]) if kp else None,
            "qeVersion": ver[1] if ver else "?"}


def _peak_mb(p) -> float:
    """Peak memory of a running or just finished process; 0 when this system cannot tell (macOS)."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage")]
        m = PMC()
        m.cb = ctypes.sizeof(m)
        ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(p._handle)), ctypes.byref(m), m.cb)
        return m.PeakWorkingSetSize / 1e6
    try:
        return int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{p.pid}/status").read_text())[1]) / 1e3
    except (OSError, TypeError):
        return 0.0


def run_pw(s, ecut: float, erho: float, sssp: dict, pseudo_dir: Path, pw: Path, workdir: Path, st: DftSettings) -> dict:
    """Energy of structure s. One core, below-normal priority. Raises DftError when it fails or breaks a limit."""
    if st.cancel.is_set():
        raise DftError("stopped")
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    (workdir / "pw.in").write_text(pw_input(s, sssp, pseudo_dir, ecut, erho), encoding="ascii")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_STACKSIZE="256M")
    kw = {"creationflags": 0x4000 | 0x08000000} if sys.platform == "win32" else {"preexec_fn": lambda: os.nice(10)}
    t, peak, why = time.time(), 0.0, None
    with open(workdir / "pw.out", "w") as out:
        p = subprocess.Popen([str(pw), "-in", "pw.in"], cwd=workdir, env=env, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, **kw)
        try:
            while True:
                try:
                    rc = p.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    peak = max(peak, _peak_mb(p))
                    if peak > 1000 * st.max_gb:
                        why = f"needs more than {st.max_gb:g} GB of memory"
                    elif time.time() - t > 60 * st.max_minutes:
                        why = f"takes longer than {st.max_minutes:g} minutes"
                    elif st.cancel.is_set():
                        why = "stopped"
                    if why:
                        p.kill()
        finally:
            if p.poll() is None:      # Ctrl+C or a crash here: never leave a calculation running
                p.kill()
        if sys.platform == "win32":
            peak = max(peak, _peak_mb(p))
    r = parse_output((workdir / "pw.out").read_text(errors="replace"), len(s))
    shutil.rmtree(workdir / "tmp", ignore_errors=True)
    if why and "memory" in why:
        raise DftTooBig(why)
    if why or rc != 0 or not r["ok"]:
        raise DftError(why or f"Quantum ESPRESSO failed or did not converge (exit code {rc}; see {workdir / 'pw.out'})")
    r.update(natoms=len(s), ecut=ecut, erho=erho, minutes=round((time.time() - t) / 60, 2), peakMB=round(peak),
             settings=SETTINGS_ID)
    return r
