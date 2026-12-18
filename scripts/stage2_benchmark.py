"""Stage 2 validation (known answers + controls) and Stage 2 on the current Stage-1 passes (offline).

    python scripts/stage2_benchmark.py [--ideas DIR] [--only NAME ...]

Writes benchmark/stage2_benchmark.json and benchmark/stage2_benchmark.md.
Validation cases: Stage 1 numbers come from a fresh MACE run (current code, hull completion on).
Ideas: Stage 1 numbers are the recorded completed-hull results (benchmark/hull_completion.json), so the
MACE reproduction check is tested against what was actually reported.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

from tc300_worker.model import stage2_record, stored_numbers  # noqa: E402
from tc300_worker.pipeline import Settings, Skip, run_stage1  # noqa: E402
from tc300_worker.stage2 import run_stage2  # noqa: E402

VALIDATION = [  # name, cif path (relative to ROOT or ideas dir), expected
    ("MgB2", "validation/validation-cifs/MgB2.cif", "stable"),
    ("MgH2", "validation/validation-cifs/MgH2.cif", "stable"),
    ("H3S (150 GPa geometry)", "validation/validation-cifs/H3S.cif", "unstable at 0 GPa"),
    ("Mg simple cubic (made up)", "validation/validation-cifs/Mg.cif", "unstable"),
    ("Mg2IrH6 (control)", "@structures/control_Mg2IrH6.cif", "not made (Mg2IrH5 is)"),
    ("SrB3C3 (control)", "@structures/control_SrB3C3.cif", "made at high pressure, metastable"),
    ("Ca2AuH6 (control)", "@structures/gem_Ca2H6Au.cif", "idea (best hydride pass)"),
]
IDEAS = [  # name, cif, key in hull_completion.json
    ("CaCuO2", "@structures/gem_CaCuO2.cif", "gem_CaCuO2"),
    ("CaFe2As2", "@structures/gem_Ca_FeAs_2.cif", "gem_Ca_FeAs_2"),
    ("Ca2AuH6", "@structures/gem_Ca2H6Au.cif", "gem_Ca2H6Au"),
    ("Sr2AuH6", "@structures/gem_Sr2H6Au.cif", "gem_Sr2H6Au"),
    ("Mg2CoH6", "@structures/sub_Mg2CoH6.cif", "sub_Mg2CoH6"),
    ("Ca2IrH6", "@structures/sub_Ca2H6Ir.cif", "sub_Ca2H6Ir"),
    ("BaV3Sb5", "@structures/gem_BaV3Sb5.cif", "gem_BaV3Sb5"),
]


def path_of(p: str, ideas: Path) -> Path:
    return ideas / p[1:] if p.startswith("@") else ROOT / p


def row_for(name, cif, stage1, st, extra):
    t = time.time()
    try:
        r2 = run_stage2(cif, None, "offline:" + name, stage1, st)
    except Skip as e:
        return {"name": name, **extra, "stage2": f"skipped: {e}", "wallS": round(time.time() - t)}
    rec = stage2_record(r2, stage1["eHullMeV"], stage1["imaginaryModes"], "offline", "@offline")
    return {"name": name, **extra, "stage1": stage1,
            "orb": {"eHullMeV": rec["eHullMeV"], "hullDistMeV": rec["hullDistMeV"], "imag": rec["imaginaryModes"],
                    "minFreqTHz": rec["minFreqTHz"], "supercell": rec["supercell"],
                    "supercellDiffers": r2["provenance"]["supercellDiffers"], "qMesh": rec["qMesh"],
                    "relaxedSG": rec["relaxedSpaceGroup"], "inSG": r2["details"]["spaceGroupIn"],
                    "volumeChangePct": rec["volumeChangePct"], "nRefPhases": rec["nRefPhases"],
                    "hullConfidence": rec["hullConfidence"], "inputPressureGPa": r2["details"]["inputPressureGPa"],
                    "eHullMPOnlyMeV": round(r2["details"]["eHullMPOnlyMeV"], 1)},
            "repro": r2["repro"], "reproOk": rec["reproOk"], "deltaEHullMeV": rec["deltaEHullMeV"],
            "status": r2["status"], "disputeReason": rec["disputeReason"],
            "runtimeS": rec["runtimeS"], "wallS": round(time.time() - t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ideas", default=str(ROOT.parent / "tc300-ideas"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "benchmark" / "stage2_benchmark.json"))
    a = ap.parse_args()
    ideas = Path(a.ideas)
    out = Path(a.out)
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["set"], r["name"]) for r in rows}
    st = Settings()
    hc = json.loads((ROOT / "benchmark" / "hull_completion.json").read_text())
    t_all = time.time()
    for name, p, expect in VALIDATION:
        if ("validation", name) in done or (a.only and name not in a.only):
            continue
        print(f"\n### validation: {name}", flush=True)
        cif = path_of(p, ideas).read_text()
        t = time.time()
        try:
            r1 = run_stage1(cif, None, st)
            e1, n1 = stored_numbers(r1)
            stage1 = {"eHullMeV": e1, "imaginaryModes": n1, "supercell": r1["provenance"]["supercell"],
                      "refSource": r1["provenance"]["refSource"]}
            mace = {"eHullMeV": e1, "imag": n1, "status": r1["status"], "hullDistMeV": round(r1["provenance"]["hullDistMeV"], 1),
                    "supercell": r1["provenance"]["supercell"], "seconds": round(time.time() - t)}
        except Skip as e:
            rows.append({"set": "validation", "name": name, "expected": expect, "mace": f"skipped: {e}"})
            continue
        rows.append(row_for(name, cif, stage1, st, {"set": "validation", "expected": expect, "mace": mace}))
        out.write_text(json.dumps(rows, indent=1, default=str))
    for name, p, key in IDEAS:
        if ("ideas", name) in done or (a.only and name not in a.only):
            continue
        print(f"\n### idea: {name}", flush=True)
        cif = path_of(p, ideas).read_text()
        h = hc[key]
        stage1 = {"eHullMeV": h["eHullCompletedMeV"], "imaginaryModes": h["imaginaryModes"],
                  "refSource": "MP OPTIMADE + generated (hull completion)" if h["nGenerated"] else "MP OPTIMADE",
                  "hullConfidence": h["hullConfidence"]}
        rows.append(row_for(name, cif, stage1, st, {"set": "ideas", "stage1Recorded": stage1}))
        out.write_text(json.dumps(rows, indent=1, default=str))
    print(f"\nall done in {round(time.time() - t_all)} s")
    write_md(rows, out.with_suffix(".md"))


def write_md(rows, path):
    L = ["# Stage 2 benchmark (Orb v3 vs MACE-MP-0b3), ML-computed, approximate — not DFT", ""]
    L += ["## Validation (known answers and controls)", "",
          "| material | expected | MACE E_hull / imag | Orb E_hull / imag (signed) | Orb supercell | agree? | Orb verdict |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["set"] != "validation" or "orb" not in r:
            continue
        m, o = r["mace"], r["orb"]
        p1 = m["eHullMeV"] <= 50 and m["imag"] == 0
        p2 = o["eHullMeV"] <= 50 and o["imag"] == 0
        L.append(f"| {r['name']} | {r['expected']} | {m['eHullMeV']} / {m['imag']} | {o['eHullMeV']} / {o['imag']} "
                 f"({o['hullDistMeV']:+.1f}) | {o['supercell']} | {'yes' if p1 == p2 else 'NO'} | "
                 f"{'stable' if p2 else 'unstable'} |")
    L += ["", "## Stage 2 on the Stage-1 passes", "",
          "| candidate | Stage 1 (MACE) E_hull / imag | MACE re-run | Orb E_hull / imag (signed) | ΔE (Orb−MACE) | Orb hull confidence | status | reason |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["set"] != "ideas":
            continue
        if "orb" not in r:
            L.append(f"| {r['name']} | | | {r.get('stage2')} | | | | |")
            continue
        s1, o, rp = r["stage1"], r["orb"], r["repro"]
        L.append(f"| {r['name']} | {s1['eHullMeV']} / {s1['imaginaryModes']} | {rp.get('eHullMeV')} / {rp.get('imaginaryModes')} "
                 f"| {o['eHullMeV']} / {o['imag']} ({o['hullDistMeV']:+.1f}) | {r['deltaEHullMeV']:+.1f} | "
                 f"{o['hullConfidence'].split(':')[0]} | {r['status']} | {r['disputeReason'] or '–'} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
