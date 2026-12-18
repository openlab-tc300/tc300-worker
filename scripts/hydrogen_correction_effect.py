"""Which hydrogen correction rule fits the known hydrides? The calibration rows under four rules.
Offline (cached energies), report only: python scripts/hydrogen_correction_effect.py"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram  # noqa: E402
from pymatgen.core import Composition  # noqa: E402
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility  # noqa: E402
from pymatgen.entries.computed_entries import ComputedEntry  # noqa: E402

from tc300_worker import pipeline as P  # noqa: E402
from tc300_worker.calibration import cal_family  # noqa: E402
from tc300_worker.corrections import correction_ev  # noqa: E402

scheme = MaterialsProject2020Compatibility(check_potcar=False)


def mp(c, h_last):
    """MP's own rule, with H written last or first: that decides the Ir/Pd/Ru ties."""
    if len(c.elements) < 2:
        return 0.0
    els = [e.symbol for e in c.elements if e.symbol != "H"]
    c = Composition({e: c[e] for e in (els + ["H"] if h_last else ["H"] + els)})
    return float(scheme.process_entries([ComputedEntry(c, 0.0, parameters={"run_type": "GGA", "is_hubbard": False,
                                                                          "hubbards": {}})], verbose=False)[0].correction)


RULES = {"no correction (before)": lambda c: 0.0, "MP's rule, ties uncorrected": lambda c: mp(c, False),
         "MP's rule, ties corrected": lambda c: mp(c, True), "every hydride alike (used)": correction_ev}
st = P.Settings()
out = ["# Hydrogen correction: which rule? (ML, not DFT)", "",
       "MP adds -0.179 eV per H to compounds where H is the anion. For Ir, Pd, Ru and Os, whose electronegativity equals",
       "that of H (2.20), the answer of its rule depends on the order of the elements in the formula; Rh, Pt and Au beat H.",
       "Some phases of one system then get the correction and their neighbours do not.", "",
       "'Step' rows: known hydrides whose hull distance depends on which of the three corrected rules is used. There the",
       "MP value itself contains the false step, so agreeing with it is not evidence of being right.", "",
       "| model | rule | n | mean error, no-step rows | right side of 50, no-step rows | mean error, step rows |", "|---|---|---|---|---|---|"]
for mk in ("orb-v3", "mace-mpa-0"):
    cache, hulls, res = P.MODELS[mk]["cache"], {}, []
    for r in json.loads((ROOT / f"benchmark/calibration_rows/{mk}.json").read_text())["rows"]:
        if cal_family(r["formula"]) != "hydride":
            continue
        if r["system"] not in hulls:
            hulls[r["system"]] = P.reference_entries(r["system"].split("-"), None, cache, st.cache_dir, print)[0]
        refs = hulls[r["system"]]
        hit = [e for e in refs if e.name == r["id"]]
        e = hit[0].energy_per_atom if hit else json.loads((st.cache_dir / "calib" / cache / f"{r['id']}.json").read_text())["e"]
        c, v = Composition(r["formula"]), {}
        for n, f in RULES.items():
            pd = PhaseDiagram([PDEntry(x.composition, x.energy + f(x.composition)) for x in refs if x.name != r["id"]])
            v[n] = max(0, 1000 * pd.get_decomp_and_e_above_hull(PDEntry(c, e * c.num_atoms + f(c)), allow_negative=True)[1])
            v[n, "raw"] = 1000 * pd.get_decomp_and_e_above_hull(PDEntry(c, e * c.num_atoms + f(c)), allow_negative=True)[1]
        names = list(RULES)[1:]
        step = max(v[n, "raw"] for n in names) - min(v[n, "raw"] for n in names) > 1
        res.append((step, r["dftEHullMeV"], v, r["formula"]))
    a, b = [x for x in res if not x[0]], [x for x in res if x[0]]
    for n in RULES:
        out.append(f"| {mk} | {n} | {len(a)} + {len(b)} | {sum(abs(x[2][n] - x[1]) for x in a) / len(a):.1f} | "
                   f"{sum((x[2][n] <= 50) == (x[1] <= 50) for x in a)} of {len(a)} | {sum(abs(x[2][n] - x[1]) for x in b) / len(b):.1f} |")
out += ["", "Step rows: " + ", ".join(sorted({x[3] for x in b})) + ".", "",
        "Example: under MP's rule with ties uncorrected, Ca2IrH6 goes from 10 to 103 meV/atom above the hull only because",
        "Ca3(IrH6)2 is corrected and Ca2IrH6 is not. Treated alike it stays at 10.", "",
        "The correction was fitted to measured formation enthalpies of simple hydrides; using it for Ir, Pd, Rh, Pt and Au",
        "hydrides is our choice, not MP's. The 300 K and zero-point hulls (thermo.py) leave it out, to avoid counting",
        "vibrations twice."]
(ROOT / "benchmark/hydrogen_correction.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
