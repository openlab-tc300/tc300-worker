"""Expanded validation (review F8): known DFT answers beyond the 4 built-in cases, before vs after.

    python scripts/validation_extra.py [--models mace-mp-0b3 orb-v3] [--max-minutes N]

Cases: for each chemical system below (NONE of them is in the calibration set of
scripts/calibrate_probability.py), one DFT-stable compound and one compound 20-150 meV/atom above the
Materials Project hull (nsites <= 16), plus the 4 built-in known answers and the two controls.
Each case is run through the full Stage 1 (relaxation, hull, phonons, soft-mode following; thermodynamic
extras off) with its own MP entry left out of the reference hull.
"Before" = legacy MACE-MP-0b3 with the fixed 50 meV/atom rule; "after" = Orb v3 with the calibrated verdict.
Training-set note: every MP entry is in MPtrj (training data of both models); Mg2IrH6 is not in MP.
Writes benchmark/validation_extra.json and benchmark/validation_extra.md (resumable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
OUT = ROOT / "benchmark" / "validation_extra.json"
IDEAS = ROOT.parent / "tc300-ideas" / "structures"

VAL_SYSTEMS = ["H-Rb", "H-Sc", "H-Nb", "H-V", "B-H-K", "H-Li-N", "Al-Ca-H", "B-Cr", "B-V", "B-Zr", "B-Hf", "B-Mo",
               "B-Sc", "C-V", "C-Ta", "C-Zr", "C-Cr", "Al-C", "Ga-V", "Ge-Mo", "Nb-Si"]
DFT_STABLE_MEV = 50.0


def pick(recs, els):
    full = sorted((r for r in recs if sorted(r["elements"]) == sorted(els) and r["nsites"] <= 16),
                  key=lambda r: (r["ehull"], r["nsites"], r["id"]))
    st = [r for r in full if r["ehull"] <= 1e-6][:1]
    un = sorted((r for r in full if 0.02 <= r["ehull"] <= 0.15), key=lambda r: (r["nsites"], r["ehull"], r["id"]))[:1]
    return st + un


def cases():
    from tc300_worker.references import fetch_chemsys, to_structure
    from tc300_worker.pipeline import MAX_REF_SITES, Settings
    from tc300_worker.validation import CASES, build_cif
    out = []
    for c in CASES:
        out.append({"name": c["name"], "cif": build_cif(c), "dftMeV": None, "source": c["source"],
                    "expectStable": c["expect_status"] == "ml_stable", "kind": "built-in", "excl": ()})
    cache = Settings().cache_dir
    for system in VAL_SYSTEMS:
        els = system.split("-")
        for r in pick(fetch_chemsys(els, cache, max_nsites=MAX_REF_SITES), els):
            out.append({"name": f"{r['formula']} ({r['id']})", "cif": to_structure(r).to(fmt="cif"),
                        "dftMeV": round(1000 * r["ehull"], 1), "source": f"Materials Project {r['id']} (gga_gga+u)",
                        "expectStable": r["ehull"] * 1000 <= DFT_STABLE_MEV, "kind": "MP", "excl": (r["id"],)})
    for name, f, dft, src in (
            ("Mg2IrH6 (control)", "control_Mg2IrH6.cif", 60.0,
             "DFT about +60 meV/atom (review, citing Hansen et al. arXiv:2406.09538; number not in the abstract, n.v.); "
             "not in MP; not made (Mg2IrH5 is)"),
            ("SrB3C3 (control)", "control_SrB3C3.cif", None, "made at ~50 GPa, metastable at 0 GPa (Zhu 2020)")):
        if (IDEAS / f).exists():
            out.append({"name": name, "cif": (IDEAS / f).read_text(encoding="utf-8"), "dftMeV": dft, "source": src,
                        "expectStable": False, "kind": "control", "excl": ()})
    return out


def main(models, max_minutes):
    from tc300_worker.model import stored_numbers
    from tc300_worker.pipeline import Settings, Skip, run_stage1
    t0 = time.time()
    done = json.loads(OUT.read_text()) if OUT.exists() else {"rows": {}}
    cs = cases()
    for mk in models:
        st = Settings(model=mk, thermo=False, log=lambda *a, **k: None)
        for c in cs:
            key = f"{mk}|{c['name']}"
            if key in done["rows"]:
                continue
            if (time.time() - t0) / 60 > max_minutes:
                print("time budget reached; stopping (resumable)")
                OUT.write_text(json.dumps(done, indent=1))
                return
            t = time.time()
            try:
                r = run_stage1(c["cif"], None, replace(st, exclude_ids=c["excl"]))
                e, n = stored_numbers(r)
                row = {"eHullMeV": e, "imag": n, "status": r["status"], "statusV3": r["statusV3"],
                       "pStable": r["probabilities"]["pStable"], "pMetastable": r["probabilities"]["pMetastable"],
                       "softMode": r["provenance"]["softMode"], "spaceGroup": r["provenance"]["relaxedSpaceGroup"]}
            except Skip as ex:
                row = {"skipped": str(ex)}
            row.update({"model": mk, "name": c["name"], "dftMeV": c["dftMeV"], "expectStable": c["expectStable"],
                        "kind": c["kind"], "source": c["source"], "seconds": round(time.time() - t)})
            done["rows"][key] = row
            OUT.write_text(json.dumps(done, indent=1))
            print(f"{mk:12} {c['name']:<28} DFT {c['dftMeV']}  ML {row.get('eHullMeV')} imag {row.get('imag')} "
                  f"{row.get('status')} / {row.get('statusV3')} P={row.get('pStable')} ({row['seconds']} s)", flush=True)
    report(done)


def report(done):
    rows = list(done["rows"].values())
    names = list(dict.fromkeys(r["name"] for r in rows))
    by = {(r["model"], r["name"]): r for r in rows}
    md = ["# Expanded validation: before (MACE-MP-0b3, fixed 50 meV rule) vs after (Orb v3, calibrated)", "",
          "ML-computed, approximate — not DFT. Generated by `scripts/validation_extra.py`. Each MP case is run with",
          "its own MP entry left out of the reference hull. Expected 'stable' = DFT E_hull <= 50 meV/atom (built-in",
          "cases: the known answer). All MP entries are in MPtrj, i.e. in the training data of both models.", "",
          "| case | DFT E_hull | expected | before: E_hull / imag / status | after: E_hull / imag / P(stable) / status |",
          "|---|---|---|---|---|"]
    score = {"before": [0, 0], "after": [0, 0], "afterUncertain": 0}
    for nm in names:
        b, a = by.get(("mace-mp-0b3", nm)), by.get(("orb-v3", nm))
        ref = (b or a)
        exp = "stable" if ref["expectStable"] else "not stable"

        def cell(r, new):
            if r is None:
                return "not run"
            if "skipped" in r:
                return f"skipped ({r['skipped'][:40]})"
            if new:
                return f"{r['eHullMeV']} / {r['imag']} / {r['pStable']:.2f} / {r['statusV3']}"
            return f"{r['eHullMeV']} / {r['imag']} / {r['status']}"
        for tag, r, new in (("before", b, False), ("after", a, True)):
            if r and "skipped" not in r:
                st = r["statusV3"] if new else r["status"]
                if new and st == "ml_uncertain":
                    score["afterUncertain"] += 1
                score[tag][0] += int((st == "ml_stable") == ref["expectStable"])
                score[tag][1] += 1
        md.append(f"| {nm} | {'-' if ref['dftMeV'] is None else ref['dftMeV']} | {exp} | {cell(b, False)} | {cell(a, True)} |")
    md += ["", f"Accuracy (verdict 'ml_stable' vs expected): before {score['before'][0]}/{score['before'][1]}, "
               f"after {score['after'][0]}/{score['after'][1]} (of which {score['afterUncertain']} flagged "
               f"'ml_uncertain', counted as 'not stable')."]
    (ROOT / "benchmark" / "validation_extra.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mace-mp-0b3", "orb-v3"])
    ap.add_argument("--max-minutes", type=float, default=90)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(json.loads(OUT.read_text()))
    else:
        main(a.models, a.max_minutes)
