"""Calibrate the 'ml_metastable' band against compounds that HAVE been synthesized but sit above the hull.

Each control goes through the same Stage-1 pipeline as a candidate (MACE relax, MP references, hull
completion when triggered, phonons). For each family the limit is the largest ML E_hull among its
synthesized controls, rounded up to 10 meV ("as far above the ML hull as something that has been made").
Also reports the ML-vs-DFT difference where MP has a DFT E_hull for the same structure.
Writes tc300_worker/data/metastable_calibration.json and benchmark/metastable_calibration.md.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from tc300_worker.model import E_HULL_LIMIT_MEV, material_family
from tc300_worker.pipeline import Settings, Skip, run_stage1
from tc300_worker.references import fetch_chemsys, to_structure

MIN_CONTROLS = 3
IDEAS = Path.home() / "Desktop" / "tc300-ideas"
# (name, elements, MP id or None, how it was made / source)
CONTROLS = [
    ("SrB3C3", ["B", "C", "Sr"], None, "made at ~50 GPa, recovered to ambient: Zhu et al., Sci. Adv. 6, eaay8361 (2020); CIF from tc300-ideas control"),
    ("Fe3C (cementite)", ["C", "Fe"], "mp-510623", "cementite, in every steel"),
    ("Fe5C2 (Hagg carbide)", ["C", "Fe"], "mp-2794", "Hagg carbide, Fischer-Tropsch catalysts"),
    ("Co2C", ["C", "Co"], "mp-22488", "synthesized (e.g. Co2C nanoparticles), metastable carbide"),
    ("Co3C", ["C", "Co"], "mp-20925", "synthesized metastable carbide"),
    ("Ni3C", ["C", "Ni"], "mp-7586", "synthesized metastable carbide"),
    ("diamond C", ["C"], "mp-66", "diamond, metastable vs graphite at ambient"),
    ("cubic BN", ["B", "N"], "mp-1639", "c-BN, high-pressure synthesis, metastable at ambient"),
    ("Nb3Ge (A15)", ["Ge", "Nb"], "mp-1373", "A15 Nb3Ge (Tc 23 K), sputtered films, metastable"),
    ("Nb3Si (A15)", ["Nb", "Si"], "mp-10229", "A15 Nb3Si, high-pressure / explosive synthesis, metastable"),
    ("Nb3Al (A15)", ["Al", "Nb"], "mp-796", "A15 Nb3Al (Tc 18 K), quenched"),
    ("Ba8Si46 (clathrate I)", ["Ba", "Si"], "mp-640551", "high-pressure synthesized clathrate (Tc 8 K)"),
    ("Ge136 (clathrate II)", ["Ge"], "mp-1198022", "guest-free Ge clathrate, Guloy et al., Nature 443, 320 (2006)"),
    ("gamma-MgH2", ["H", "Mg"], "mp-23711", "high-pressure / ball-milled orthorhombic MgH2, metastable"),
    ("alpha-AlH3", ["Al", "H"], "mp-23933", "alane, synthesized, metastable at ambient (slow H2 loss)"),
    ("gamma-AlH3", ["Al", "H"], "mp-570130", "gamma-alane polymorph, synthesized"),
    ("LiAlH4", ["Al", "H", "Li"], "mp-27653", "lithium alanate, commercial reagent"),
]


def main():
    st = Settings(log=lambda *a, **k: None)
    out_rows = []
    t0 = time.time()
    rows_dir = Path("benchmark/metastable_rows")
    rows_dir.mkdir(parents=True, exist_ok=True)
    for name, els, mpid, how in CONTROLS:
        f = rows_dir / (name.split()[0] + ".json")
        if f.exists():
            out_rows.append(json.loads(f.read_text()))
            continue
        if mpid is None:
            cif = (IDEAS / "structures" / "control_SrB3C3.cif").read_text()
            dft = None
        else:
            rec = next(r for r in fetch_chemsys(els, st.cache_dir, max_nsites=60) if r["id"] == mpid)
            cif = to_structure(rec).to(fmt="cif")
            dft = round(1000 * rec["ehull"], 1)
        try:
            res = run_stage1(cif, None, st)
            hc = res["provenance"]["hullConfidence"]
            row = {"name": name, "mpId": mpid, "how": how, "formula": res["provenance"]["relaxedFormula"],
                   "family": material_family(res["provenance"]["relaxedFormula"]),
                   "mlEHullMeV": round(res["eHullMeV"], 1), "mlEHullMPOnlyMeV": round(res["details"]["eHullMPOnlyMeV"], 1),
                   "dftEHullMeV_MP": dft, "imaginaryModes": res["imaginaryModes"],
                   "nGenerated": hc["nGenerated"], "runtimeS": res["provenance"]["runtimeS"]}
        except Skip as ex:
            row = {"name": name, "mpId": mpid, "how": how, "skipped": str(ex)}
        f.write_text(json.dumps(row))
        out_rows.append(row)
        print(json.dumps(row), flush=True)
    ok = [r for r in out_rows if "mlEHullMeV" in r]
    limits, fam_stats = {}, {}
    for fam in ("hydride", "bc-framework", "other"):
        rs = [r for r in ok if r["family"] == fam]
        mx = max([r["mlEHullMeV"] for r in rs], default=0.0)
        # a band needs at least MIN_CONTROLS synthesized compounds above the 50 meV line; one compound is an anecdote
        n_above = sum(1 for r in rs if r["mlEHullMeV"] > E_HULL_LIMIT_MEV)
        cand_lim = max(E_HULL_LIMIT_MEV, math.ceil(mx / 10.0) * 10.0)
        limits[fam] = cand_lim if n_above >= MIN_CONTROLS else E_HULL_LIMIT_MEV
        fam_stats[fam] = {"nControls": len(rs), "nAbove50": n_above, "maxMLEHullMeV": mx,
                          "candidateLimitMeV": cand_lim, "applied": n_above >= MIN_CONTROLS,
                          "controls": [r["name"] for r in rs]}
    diffs = [r["mlEHullMeV"] - r["dftEHullMeV_MP"] for r in ok if r.get("dftEHullMeV_MP") is not None]
    err = {"n": len(diffs), "meanMLminusDFT": round(float(np.mean(diffs)), 1), "sd": round(float(np.std(diffs)), 1),
           "maxAbs": round(float(np.max(np.abs(diffs))), 1)} if diffs else {}
    cal = {"label": "ML-computed, approximate — not DFT", "rule": "limit = max ML E_hull of synthesized controls in the family, rounded up to 10 meV, never below 50; applied only when >= 3 controls of the family sit above 50 meV",
           "limitsMeV": limits, "families": fam_stats, "mlVsDftError": err, "controls": ok,
           "computeS": round(time.time() - t0)}
    Path("tc300_worker/data/metastable_calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    L = ["# Metastable-band calibration (ML-computed, approximate — not DFT)", "",
         "| control | family | ML E_hull (meV/atom) | ML E_hull, MP-only hull | MP DFT E_hull | imag. modes | how it was made |", "|---|---|---|---|---|---|---|"]
    for r in ok:
        L.append(f"| {r['name']} | {r['family']} | {r['mlEHullMeV']} | {r['mlEHullMPOnlyMeV']} | {r['dftEHullMeV_MP'] if r['dftEHullMeV_MP'] is not None else '-'} | {r['imaginaryModes']} | {r['how']} |")
    L += ["", f"Limits applied (meV/atom): {limits}", f"Per family: {json.dumps(fam_stats)}", f"ML minus DFT: {err}"]
    Path("benchmark/metastable_calibration.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"limitsMeV": limits, "err": err}, indent=1))


if __name__ == "__main__":
    main()
