"""Does the written blueprint separate real superconductors from similar non-superconductors?

Rules, materials and pass marks: benchmark/blueprint/RULES.md (fixed before any result).
    python scripts/blueprint_test.py run --set A [--jobs 7]   # Quantum ESPRESSO: pw.x; resumable
    python scripts/blueprint_test.py judge --set A
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "benchmark" / "blueprint"
LIGHT = {"H", "B", "C"}
KSPACE, DEGAUSS = 0.12, 0.01
N_REF, N_METAL = 0.5, 0.02
# formula: (Materials Project space group, Tc in K; 0 = none found or below the decoy limit of 2.2 K)
SETS = {
    "A": {"MgB2": ("P6/mmm", 39), "NbC": ("Fm-3m", 11), "YNi2B2C": ("I4/mmm", 15.5), "YB6": ("Pm-3m", 8),
          "CaC6": ("R-3m", 11.5), "PdH": ("Fm-3m", 9), "Y2C3": ("I-43d", 18), "Mo2B": ("I4/mcm", 5),
          "AlB2": ("P6/mmm", 0), "TiB2": ("P6/mmm", 0), "HfB2": ("P6/mmm", 0), "TiC": ("Fm-3m", 0),
          "LaNi2B2C": ("I4/mmm", 0), "LaB6": ("Pm-3m", 0), "LiC6": ("P6/mmm", 0), "RuB2": ("Pmmn", 0),
          "LaC2": ("I4/mmm", 0)},
    "B": {"TaC": ("Fm-3m", 10), "LuNi2B2C": ("I4/mmm", 16.6), "ZrB12": ("Fm-3m", 6), "MgNi3C": ("Pm-3m", 8),
          "La2C3": ("I-43d", 13), "Li2Pd3B": ("P4_332", 7), "Re3B": ("Cmcm", 4.7),
          "ZrB2": ("P6/mmm", 0), "VB2": ("P6/mmm", 0), "HfC": ("Fm-3m", 0), "LuB12": ("Fm-3m", 0),
          "BaC6": ("P6_3/mmc", 0), "ZnNi3C": ("Pm-3m", 0), "OsB2": ("Pmmn", 0)},
}


def structure(formula, sg):
    from tc_benchmark import cac6_structure, mp_structure
    from tc300_worker.pipeline import Settings
    if formula == "CaC6":
        s, src = cac6_structure(), "Emery et al., PRL 95, 087003 (2005)"
    else:
        s, src, _ = mp_structure(formula, sg, Settings().cache_dir)
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    # standard axes: otherwise pw.x misses most symmetries
    return SpacegroupAnalyzer(s, symprec=0.01).get_primitive_standard_structure(), src


def fermi_states(s, work, pw, sssp, pseudo_dir):
    """N(E_F) per atom (both spins) and the share of it on H, B, C atoms."""
    from tc300_worker import dft
    els = {x.specie.symbol for x in s}
    dft.check_pseudos(sssp, pseudo_dir, els)
    txt = dft.pw_input(s, sssp, pseudo_dir, *dft.cutoffs(sssp, els))
    k = [max(1, math.ceil(x / KSPACE - 1e-9)) for x in s.lattice.reciprocal_lattice.abc]
    txt = txt.replace("disk_io='none'", "disk_io='low'").replace(" tprnfor=.true., tstress=.true.,", "")
    txt = re.sub(r"K_POINTS automatic\n.*", "K_POINTS automatic\n {} {} {} 0 0 0".format(*k), txt)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_STACKSIZE="256M")
    kw = {"creationflags": 0x4000 | 0x08000000} if sys.platform == "win32" else {}

    def call(exe, name, inp):
        (work / f"{name}.in").write_text(inp, encoding="ascii")
        with open(work / f"{name}.out", "w") as f:
            subprocess.run([str(exe), "-in", f"{name}.in"], cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, timeout=3 * 3600, **kw)
        t = (work / f"{name}.out").read_text(errors="replace")
        if "JOB DONE" not in t or "convergence NOT achieved" in t:
            raise RuntimeError(f"{name} failed: {t[-300:]}")
        return t
    call(pw, "pw", txt)
    from fermi_projection import fermi_projection
    r = fermi_projection(work / "tmp" / "x.save", DEGAUSS, LIGHT)
    if r["normError"] > 0.01:
        raise RuntimeError(f"projection check failed: states normalised to within {r['normError']:.3f} only")
    shutil.rmtree(work / "tmp", ignore_errors=True)
    return dict(r, kgrid=k)


def score(r):
    if r["nEf"] < N_METAL:
        return 0.0
    return (r["L"] * min(1.0, r["nEf"] / N_REF) * r["lightShareEf"]) ** (1 / 3)


def score2(r):
    """The one allowed revision (RULES.md)."""
    return 0.0 if r["nEf"] < N_METAL else r["nEf"] ** 2 * r["lightShareEf"]


def run(name, jobs):
    from tc300_worker import dft
    from tc300_worker.pipeline import Settings
    pw = dft.find_pw()
    pdir = Path(Settings().cache_dir) / "dft" / "pseudo"
    sssp = dft.load_sssp(pdir)
    todo = []
    for f, (sg, tc) in SETS[name].items():
        if (OUT / "rows" / f"{f}.json").exists():
            continue
        try:
            s, src = structure(f, sg)
            todo.append((f, tc, s, src))
        except Exception as e:
            print(f, "NO STRUCTURE", e, flush=True)

    def one(a):
        f, tc, s, src = a
        t = time.time()
        try:
            r = fermi_states(s, Path(Settings().cache_dir) / "blueprint" / f, pw, sssp, pdir)
        except Exception as e:
            print(f, "FAILED", str(e)[:400], flush=True)
            return
        r.update(formula=f, tcK=tc, L=sum(x.specie.symbol in LIGHT for x in s) / len(s), natoms=len(s), source=src,
                 minutes=round((time.time() - t) / 60, 1))
        (OUT / "rows").mkdir(parents=True, exist_ok=True)
        (OUT / "rows" / f"{f}.json").write_text(json.dumps(r, indent=1))
        print(f, "done", r["minutes"], "min", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, sorted(todo, key=lambda a: -len(a[2]))))


def auc(pos, neg):
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg) / (len(pos) * len(neg))


def perm_p(pos, neg):
    """Exact one-sided chance of an AUC at least this good with shuffled labels."""
    v, obs, hit, tot = pos + neg, auc(pos, neg), 0, 0
    for c in itertools.combinations(range(len(v)), len(pos)):
        c = set(c)
        hit += auc([v[i] for i in c], [v[i] for i in range(len(v)) if i not in c]) >= obs - 1e-12
        tot += 1
    return hit / tot


def judge(name):
    rows, missing = [], []
    for f in SETS[name]:
        p = OUT / "rows" / f"{f}.json"
        rows.append(json.loads(p.read_text())) if p.exists() else missing.append(f)
    rows.sort(key=lambda r: -score2(r))
    md = [f"# Blueprint test, set {name}", "", "Rules: RULES.md. Plain DFT at fixed geometry.", "",
          "| rank | material | Tc (K) | L | N(E_F) /eV/atom | P | score 1 | score 2 |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        md.append(f"| {i} | {r['formula']} | {r['tcK'] or 'decoy'} | {r['L']:.2f} | {r['nEf']:.3f} | "
                  f"{r['lightShareEf']:.2f} | {score(r):.3f} | {score2(r):.4f} |")
    rest = [r for r in rows if r["formula"] != "MgB2"]
    md += ["", "| measure (without MgB2) | AUC | permutation p |", "|---|---|---|"]
    for lab, fn in (("score 1 (original)", score), ("**score 2 (revised)**", score2), ("L alone", lambda r: r["L"]), ("N alone", lambda r: r["nEf"]),
                    ("P alone", lambda r: r["lightShareEf"])):
        pos, neg = [fn(r) for r in rest if r["tcK"]], [fn(r) for r in rest if not r["tcK"]]
        md.append(f"| {lab} | {auc(pos, neg):.3f} | {perm_p(pos, neg):.3f} |")
    md += ["", f"Not computed: {', '.join(missing) or 'none'}."]
    (OUT / f"set_{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "judge"])
    ap.add_argument("--set", default="A", choices=list(SETS))
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    run(a.set, a.jobs) if a.cmd == "run" else judge(a.set)
