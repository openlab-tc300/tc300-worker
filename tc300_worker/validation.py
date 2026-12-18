"""Offline validation set: known answers the Stage-1 pipeline must reproduce.

Structures are built with pymatgen from published lattice parameters (sources below).
Nothing here touches the database.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

CASES = [
    {
        "name": "MgB2", "sg": "P6/mmm", "lattice": ("hexagonal", 3.086, 3.524),
        "species": ["Mg", "B"], "coords": [[0, 0, 0], [1 / 3, 2 / 3, 0.5]],
        "expect": "ml_stable (on/near hull, no imaginary modes)", "expect_status": "ml_stable",
        "source": "a=3.086, c=3.524 Å: Nagamatsu et al., Nature 410, 63 (2001)",
    },
    {
        "name": "MgH2", "sg": "P4_2/mnm", "lattice": ("tetragonal", 4.5025, 3.0123),
        "species": ["Mg", "H"], "coords": [[0, 0, 0], [0.3046, 0.3046, 0]],
        "expect": "ml_stable (known stable hydride at 0 GPa)", "expect_status": "ml_stable",
        "source": "rutile type, a=4.5025, c=3.0123 Å, x(H)=0.3046: Bortz et al., J. Alloys Compd. 287, L4 (1999)",
    },
    {
        "name": "H3S", "sg": "Im-3m", "lattice": ("cubic", 3.09),
        "species": ["S", "H"], "coords": [[0, 0, 0], [0, 0.5, 0.5]],
        "expect": "refuted (only exists near 150 GPa; at 0 GPa above hull and/or imaginary modes)",
        "expect_status": "refuted",
        "source": "Im-3m, a≈3.09 Å near 150 GPa: Einaga et al., Nature Physics 12, 835 (2016)",
    },
    {
        "name": "Mg (simple cubic, made up)", "sg": "Pm-3m", "lattice": ("cubic", 2.84),
        "species": ["Mg"], "coords": [[0, 0, 0]],
        "expect": "refuted (simple-cubic Mg is not a real phase: above hcp Mg, shear-unstable)",
        "expect_status": "refuted",
        "source": "made up: Mg on a simple-cubic lattice at hcp-Mg's volume (a=2.84 Å)",
    },
]


def build_cif(case: dict) -> str:
    from pymatgen.core import Lattice, Structure
    kind, *p = case["lattice"]
    lat = getattr(Lattice, kind)(*p)
    s = Structure.from_spacegroup(case["sg"], lat, case["species"], case["coords"])
    return s.to(fmt="cif", symprec=0.01)


def main(settings, out: str = "validation-results.json", names: list[str] | None = None) -> list[dict]:
    from .model import stored_numbers
    from .pipeline import Skip, run_stage1
    rows = []
    outdir = Path(out).resolve().parent
    for case in CASES:
        if names and case["name"] not in names:
            continue
        cif = build_cif(case)
        (outdir / "validation-cifs").mkdir(parents=True, exist_ok=True)
        (outdir / "validation-cifs" / (case["name"].split()[0] + ".cif")).write_text(cif)
        print(f"\n### {case['name']} ({case['sg']}) — expected: {case['expect']}")
        row = {"name": case["name"], "sg": case["sg"], "expected": case["expect"], "source": case["source"]}
        t = time.time()
        try:
            res = run_stage1(cif, None, settings)
            e, n = stored_numbers(res)
            row.update({"eHullMeV": e, "hullDistMeV": round(res["provenance"]["hullDistMeV"], 1),
                        "imaginaryModes": n, "minFreqTHz": round(res["provenance"]["minFreqTHz"], 2),
                        "status": res["status"], "stage": res["stage"],
                        "statusV3": res["statusV3"], "pStable": res["probabilities"]["pStable"],
                        "model": res["provenance"]["model"], "softMode": res["provenance"]["softMode"],
                        "relaxedSpaceGroup": res["provenance"]["relaxedSpaceGroup"],
                        "volumeChangePct": round(res["provenance"]["volumeChangePct"], 1),
                        "inputPressureGPa": res["details"]["inputPressureGPa"],
                        "supercell": res["provenance"]["supercell"], "qMesh": res["provenance"]["qMesh"],
                        "nRefPhases": res["provenance"]["nRefPhases"], "refsUsed": res["details"]["refsUsed"],
                        "device": res["provenance"]["device"], "runtimeS": res["provenance"]["runtimeS"],
                        # both verdicts must be right: the live fixed rule and the calibrated one
                        "pass": res["status"] == case["expect_status"] and res["statusV3"] == case["expect_status"]})
            if len(case["species"]) > 1:
                # Non-circular check: hull built WITHOUT any phase of the same composition.
                res2 = run_stage1(cif, None, replace(settings, exclude_same_composition=True))
                row["hullDistExclSameCompMeV"] = round(res2["provenance"]["hullDistMeV"], 1)
        except Skip as ex:
            row.update({"status": "skipped", "stage": str(ex), "pass": False})
        row["wallS"] = round(time.time() - t)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "refsUsed"}, indent=1))
    Path(out).write_text(json.dumps(rows, indent=2))
    print("\n=== Validation summary ===")
    for r in rows:
        print(f"{r['name']:<28} E_hull {r.get('eHullMeV', '-'):>7}  imag {r.get('imaginaryModes', '-'):>3}  "
              f"{r['status']:<10} {r.get('statusV3', '-'):<12} P={r.get('pStable', '-')}  "
              f"{'PASS' if r['pass'] else 'FAIL'}  {r.get('runtimeS', '-')} s")
    return rows
