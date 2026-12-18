"""Re-run the 7 earlier Stage-1 passes and the controls through the new pipeline (review fixes, 2026-12-12).

    python scripts/review_rerun.py [--stage2] [--only NAME ...] [--max-minutes N]

New Stage 1 = Orb v3, calibrated pStable, soft-mode following, ZPE / 300 K hulls for hydrides.
--stage2 adds the new Stage 2 (MACE-MPA-0, the Stage-1 numbers computed here are used as the reproduction).
"Before" numbers come from benchmark/stage2_benchmark.json (Stage 1 MACE-MP-0b3, Stage 2 Orb v3).
Writes benchmark/review_rerun.json and benchmark/review_rerun.md (resumable).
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
IDEAS = ROOT.parent / "tc300-ideas" / "structures"
OUT = ROOT / "benchmark" / "review_rerun.json"
CASES = [  # name, cif, key in stage2_benchmark.json
    ("CaCuO2", IDEAS / "gem_CaCuO2.cif", "CaCuO2"),
    ("CaFe2As2", IDEAS / "gem_Ca_FeAs_2.cif", "CaFe2As2"),
    ("Mg2CoH6", IDEAS / "sub_Mg2CoH6.cif", "Mg2CoH6"),
    ("Ca2IrH6", IDEAS / "sub_Ca2H6Ir.cif", "Ca2IrH6"),
    ("Ca2AuH6", IDEAS / "gem_Ca2H6Au.cif", "Ca2AuH6"),
    ("Sr2AuH6", IDEAS / "gem_Sr2H6Au.cif", "Sr2AuH6"),
    ("BaV3Sb5", IDEAS / "gem_BaV3Sb5.cif", "BaV3Sb5"),
    ("Mg2IrH6 (control)", IDEAS / "control_Mg2IrH6.cif", "Mg2IrH6 (control)"),
    ("SrB3C3 (control)", IDEAS / "control_SrB3C3.cif", "SrB3C3 (control)"),
    ("H3S (0 GPa, soft-mode test)", ROOT / "validation" / "validation-cifs" / "H3S.cif", "H3S (150 GPa geometry)"),
]


def before_numbers() -> dict:
    f = ROOT / "benchmark" / "stage2_benchmark.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for r in (d.get("validation", []) + d.get("ideas", [])) if isinstance(d, dict) else d:
        out[r["name"]] = r
    return out


def main(stage2: bool, only, max_minutes: float):
    from tc300_worker.model import stored_numbers
    from tc300_worker.pipeline import MODELS, Settings, Skip, run_stage1
    from tc300_worker.stage2 import run_stage2
    t0 = time.time()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, path, _ in CASES:
        if only and name not in only:
            continue
        if (time.time() - t0) / 60 > max_minutes:
            print("time budget reached; stopping (resumable)")
            break
        cif = path.read_text(encoding="utf-8")
        row = done.get(name, {"name": name})
        if "stage1" not in row:
            t = time.time()
            try:
                r = run_stage1(cif, None, Settings(log=print))
                e, n = stored_numbers(r)
                th = r["details"].get("thermo") or {}
                row["stage1"] = {
                    "model": r["provenance"]["model"], "eHullMeV": e, "imag": n, "hullDistMeV": round(r["provenance"]["hullDistMeV"], 1),
                    "spaceGroup": r["provenance"]["relaxedSpaceGroup"], "pStable": r["probabilities"]["pStable"],
                    "pMetastable": r["probabilities"]["pMetastable"], "status": r["status"], "statusV3": r["statusV3"],
                    "softMode": r["provenance"]["softMode"], "parent": {k: (round(v, 3) if isinstance(v, float) else v)
                                                                       for k, v in r["details"]["parent"].items()},
                    "softModeAttempts": (r["details"].get("softMode") or {}).get("attempts"),
                    "childCif": (r["details"].get("softMode") or {}).get("childCif"),
                    "thermo": {k: v for k, v in th.items()}, "hullConfidence": r["provenance"]["hullConfidence"]["summary"],
                    "supercell": r["provenance"]["supercell"], "refSource": r["provenance"]["refSource"],
                    "seconds": round(time.time() - t)}
            except Skip as ex:
                row["stage1"] = {"skipped": str(ex), "seconds": round(time.time() - t)}
            done[name] = row
            OUT.write_text(json.dumps(done, indent=1, default=str))
        if stage2 and "stage2" not in row and "skipped" not in row["stage1"]:
            s1 = row["stage1"]
            t = time.time()
            try:
                r2 = run_stage2(cif, None, "offline:" + name,
                                {"eHullMeV": s1["eHullMeV"], "imaginaryModes": s1["imag"], "supercell": s1["supercell"],
                                 "refSource": s1["refSource"], "model": s1["model"]},
                                Settings(log=print),
                                repro_result={"model": s1["model"], "eHullMeV": s1["eHullMeV"], "imaginaryModes": s1["imag"]})
                e2, n2 = stored_numbers(r2)
                row["stage2"] = {"model": r2["provenance"]["model"], "eHullMeV": e2, "imag": n2,
                                 "pStable": r2["probabilities"]["pStable"], "status": r2["status"],
                                 "softMode": r2["provenance"]["softMode"], "minFreqTHz": round(r2["provenance"]["minFreqTHz"], 2),
                                 "seconds": round(time.time() - t)}
            except Skip as ex:
                row["stage2"] = {"skipped": str(ex), "seconds": round(time.time() - t)}
            done[name] = row
            OUT.write_text(json.dumps(done, indent=1, default=str))
        print(json.dumps({k: v for k, v in row.items() if k != "stage1"} | {"stage1": {k: v for k, v in row["stage1"].items()
              if k not in ("childCif", "softModeAttempts", "thermo")}}, default=str)[:900], flush=True)
    report(done)


def report(done: dict):
    bef = before_numbers()
    md = ["# The 7 earlier Stage-1 passes and the controls: before vs after the review fixes", "",
          "ML-computed, approximate — not DFT. Before: Stage 1 MACE-MP-0b3 (fixed 50 meV/atom rule), Stage 2 Orb v3. "
          "After: Stage 1 Orb v3 with the calibrated P(stable) and soft-mode following, Stage 2 MACE-MPA-0. "
          "E_hull in meV/atom; 'imag' = imaginary phonon branches.", "",
          "| candidate | before: Stage 1 E / imag -> status | before: Stage 2 (Orb) | after: Stage 1 (Orb) E / imag, P(stable), P(band) | after: status | after: Stage 2 (MACE-MPA-0) |",
          "|---|---|---|---|---|---|"]
    for name, _, key in CASES:
        row = done.get(name)
        if not row:
            continue
        b = bef.get(key, {})
        b1 = b.get("stage1") or {}
        b2 = b.get("orb") or {}
        s1, s2 = row.get("stage1", {}), row.get("stage2")
        bs1 = f"{b1.get('eHullMeV', '-')} / {b1.get('imaginaryModes', '-')}" if b1 else "-"
        bs2 = f"{b2.get('eHullMeV', '-')} / {b2.get('imag', '-')} ({b.get('status', '')})" if b2 else "-"
        if "skipped" in s1:
            a1, ast = f"skipped: {s1['skipped'][:50]}", "-"
        else:
            a1 = f"{s1['eHullMeV']} / {s1['imag']}, {s1['pStable']:.2f}, {s1['pMetastable']:.2f}"
            ast = s1["statusV3"]
        a2 = "not run" if not s2 else (f"skipped" if "skipped" in s2 else
                                        f"{s2['eHullMeV']} / {s2['imag']}, P {s2['pStable']:.2f} -> {s2['status']}")
        if s2 and "skipped" not in s2 and s1.get("statusV3") != "ml_stable":
            # in real use Stage 2 only opens for a Stage-1 pass (worker and rules), so no Stage-2 status is given
            a2 = f"{s2['eHullMeV']} / {s2['imag']}, P {s2['pStable']:.2f} (information only: Stage 2 would not open)"
        md.append(f"| {name} | {bs1} | {bs2} | {a1} | {ast} | {a2} |")
    md += ["", "## Soft modes and hydride thermodynamics (after, Stage 1 = Orb v3)", "",
           "| candidate | parent imag (lowest THz) | soft-mode result | E_hull static | with ZPE | 300 K, H2 gas 1 atm | 300 K products |",
           "|---|---|---|---|---|---|---|"]
    for name, _, _ in CASES:
        s1 = (done.get(name) or {}).get("stage1") or {}
        if not s1 or "skipped" in s1:
            continue
        th = s1.get("thermo") or {}
        par = s1.get("parent") or {}
        md.append(f"| {name} | {par.get('imaginaryModes', '-')} ({par.get('minFreqTHz', '-')}) | {s1.get('softMode') or '-'} | "
                  f"{s1['eHullMeV']} | {th.get('eHullZpeMeV', '-')} | {th.get('eHull300KMeV', '-')} | "
                  f"{' + '.join(th.get('decomp300K', [])) or '-'} |")
    (ROOT / "benchmark" / "review_rerun.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-minutes", type=float, default=120)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(json.loads(OUT.read_text()))
    else:
        main(a.stage2, a.only, a.max_minutes)
