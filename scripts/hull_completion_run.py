"""Run Stage 1 with hull completion on the hydride controls and the Stage-1 passes; compare old vs new E_hull.

Also computes the completed-hull position of every generated competitor, an ALIGNN2 Tc number
(diagnostic only, out of domain for hydrides) and the local-only statusV2. Writes benchmark/hull_completion.{json,md}.
Usage: python scripts/hull_completion_run.py [cif-stem ...]
"""
import json
import sys
import time
from pathlib import Path

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Structure

from tc300_worker import hull_completion as HC
from tc300_worker import pipeline as P
from tc300_worker import tc_estimate as T

IDEAS = Path.home() / "Desktop" / "tc300-ideas" / "structures"
DEFAULT = ["control_Mg2IrH6", "sub_Ca2H6Ir", "sub_Mg2CoH6", "sub_Na2H6Au", "gem_Sr2H6Au", "gem_Ca2H6Au",
           "gem_Ba2H6Au", "sub_Rb2CuH6", "gem_Ca_FeAs_2", "gem_BaV3Sb5", "gem_CaCuO2"]


def main():
    stems = sys.argv[1:] or DEFAULT
    out = Path("benchmark/hull_completion.json")
    done = json.loads(out.read_text()) if out.exists() else {}
    st = P.Settings(hull_completion=True, log=lambda *a: None)
    calc, _, _ = P.get_calculator(st.model, st.device)
    for stem in stems:
        if stem in done:
            continue
        t0 = time.time()
        cif = (IDEAS / f"{stem}.cif").read_text()
        r = P.run_stage1(cif, settings=st)
        pv, det = r["provenance"], r["details"]
        rel = Structure.from_str(det["relaxedCif"], fmt="cif")
        els = sorted(el.symbol for el in rel.composition.elements)
        refs, _, _ = P.reference_entries(els, calc, st.model, st.cache_dir, lambda *a: None)
        gen, recs = HC.generated_entries(els, {e.composition.reduced_formula for e in refs}, calc, st.model,
                                         st.cache_dir, lambda *a: None) if det["generatedCompetitors"] else ([], [])
        gen = HC.drop_candidate_duplicates(gen, rel.composition, det["ePerAtom"])
        cand = PDEntry(rel.composition, det["ePerAtom"] * rel.composition.num_atoms, name="candidate")
        pd = PhaseDiagram(refs + gen + [cand])
        gens = sorted(({"name": e.name, "formula": e.composition.reduced_formula,
                        "eHullMeV": round(1000 * pd.get_e_above_hull(e), 1)} for e in gen),
                      key=lambda d: d["eHullMeV"])
        a = T.alignn_tc(rel)
        row = {"stem": stem, "formula": rel.composition.reduced_formula,
               "eHullMPOnlyMeV": round(det["eHullMPOnlyMeV"], 1), "distMPMeV": pv["hullConfidence"]["distMPHullMeV"],
               "eHullCompletedMeV": round(r["eHullMeV"], 1), "distCompletedMeV": pv["hullConfidence"]["distCompletedHullMeV"],
               "nGenerated": len(gen), "eHullMg2IrH5": next((g["eHullMeV"] for g in gens if g["formula"] == "Mg2H5Ir"), None), "nGeneratedTried": len(det["generatedCompetitors"]),
               "generatedOnHull": [g for g in gens if g["eHullMeV"] <= 0.1],
               "generatedLowest": gens[:6], "imaginaryModes": r["imaginaryModes"], "status": r["status"],
               "statusV2": r["statusV2"], "hullConfidence": pv["hullConfidence"]["level"],
               "alignnTcK_outOfDomain": a["tcK"], "seconds": round(time.time() - t0)}
        done[stem] = row
        out.write_text(json.dumps(done, indent=1))
        print(f"{row['formula']:10s} MP-only {row['eHullMPOnlyMeV']:6.1f} (dist {row['distMPMeV']:+.0f}) -> completed "
              f"{row['eHullCompletedMeV']:6.1f} (dist {row['distCompletedMeV']}) gen {row['nGenerated']}/{row['nGeneratedTried']}"
              f" on-hull {[g['formula'] for g in row['generatedOnHull']]} imag {row['imaginaryModes']} {row['status']}/{row['statusV2']}"
              f" {row['seconds']} s", flush=True)
    L = ["# Hull completion: MP-only vs completed hull (ML-computed, approximate — not DFT)", "",
         "| candidate | E_hull MP-only | signed MP-only | E_hull completed | signed completed | generated (kept/tried) | generated phases on the completed hull | imag. | status (live) | statusV2 (local) | hull confidence |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in done.values():
        oh = ", ".join(f"{g['formula']} ({g['name']})" for g in r["generatedOnHull"]) or "none"
        L.append(f"| {r['formula']} | {r['eHullMPOnlyMeV']} | {r['distMPMeV']} | {r['eHullCompletedMeV']} | {r['distCompletedMeV']} | "
                 f"{r['nGenerated']}/{r['nGeneratedTried']} | {oh} | {r['imaginaryModes']} | {r['status']} | {r['statusV2']} | {r['hullConfidence']} |")
    Path("benchmark/hull_completion.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
