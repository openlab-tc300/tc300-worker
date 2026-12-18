"""Known-answer benchmark for the fast Tc estimate (BETE-NET fed with MACE phonons).

Structures: Materials Project via OPTIMADE (no account), lowest-MP-energy entry of the named space
group; Mg2IrH6 from the tc300-ideas control CIF (not in MP). Literature Tc values are ambient-pressure
experiments (except Mg2IrH6: a prediction). Writes benchmark/tc_benchmark.json and .md.
Usage: python scripts/tc_benchmark.py [--ideas-dir C:/.../tc300-ideas]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from tc300_worker import tc_estimate as T
from tc300_worker.pipeline import Settings
from tc300_worker.references import fetch_chemsys, to_structure

# (formula, MP space group, literature Tc in K, note). Tc = 0: no superconductivity found at ambient.
CASES = [
    ("MgB2", "P6/mmm", 39.0, "Nagamatsu et al., Nature 410, 63 (2001)"),
    ("Nb3Sn", "Pm-3n", 18.3, "Matthias et al., Phys. Rev. 95, 1435 (1954)"),
    ("V3Si", "Pm-3n", 17.1, "Hardy & Hulm, Phys. Rev. 93, 1004 (1954)"),
    ("NbN", "Fm-3m", 16.0, "rocksalt delta-NbN; standard handbook value"),
    ("YNi2B2C", "I4/mmm", 15.5, "Cava et al., Nature 367, 252 (1994)"),
    ("CaC6", "R-3m", 11.5, "Weller et al., Nature Phys. 1, 39 (2005)"),
    ("NbC", "Fm-3m", 11.1, "handbook value (Toth, Transition Metal Carbides and Nitrides)"),
    ("TaC", "Fm-3m", 10.3, "handbook value (Toth)"),
    ("ZrN", "Fm-3m", 10.0, "handbook value (Toth)"),
    ("Nb", "Im-3m", 9.25, "elemental, handbook (Kittel)"),
    ("Pb", "Fm-3m", 7.19, "elemental, handbook (Kittel)"),
    ("TiN", "Fm-3m", 5.6, "handbook value (Toth)"),
    ("V", "Im-3m", 5.38, "elemental, handbook (Kittel)"),
    ("Ta", "Im-3m", 4.47, "elemental, handbook (Kittel)"),
    ("Sn", "I4_1/amd", 3.72, "beta-Sn, elemental, handbook (Kittel)"),
    ("In", "I4/mmm", 3.41, "elemental, handbook (Kittel)"),
    ("Tl", "P6_3/mmc", 2.38, "elemental, handbook (Kittel)"),
    ("Al", "Fm-3m", 1.18, "elemental, handbook (Kittel)"),
    ("Mo", "Im-3m", 0.92, "elemental, handbook (Kittel)"),
    ("Zn", "P6_3/mmc", 0.85, "elemental, handbook (Kittel)"),
    ("Cu", "Fm-3m", 0.0, "no superconductivity found"),
    ("Ag", "Fm-3m", 0.0, "no superconductivity found"),
    ("Au", "Fm-3m", 0.0, "no superconductivity found"),
    ("Na", "Im-3m", 0.0, "no superconductivity found (bcc, room-T phase)"),
    ("K", "Im-3m", 0.0, "no superconductivity found"),
    ("Mg", "P6_3/mmc", 0.0, "no superconductivity found"),
    ("AlB2", "P6/mmm", 0.0, "MgB2-type, not superconducting (no boron sigma holes)"),
    ("TiB2", "P6/mmm", 0.0, "MgB2-type, not superconducting"),
    ("ZrB2", "P6/mmm", 0.0, "MgB2-type; 5.5 K report not reproduced, treated as 0"),
    ("MgO", "Fm-3m", 0.0, "insulator"),
    ("NaCl", "Fm-3m", 0.0, "insulator"),
]
PREDICTION = ("Mg2IrH6", "Fm-3m", 160.0, "PREDICTION, not experiment: Dolui et al., PRL 132, 166001 (2024); Sanna et al., npj Comput. Mater. 10, 44 (2024)")


def mp_structure(formula, sg, cache):
    from pymatgen.core import Composition
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    els = sorted(el.symbol for el in Composition(formula).elements)
    rf = Composition(formula).reduced_formula
    recs = [r for r in fetch_chemsys(els, cache, max_nsites=60) if Composition(r["formula"]).reduced_formula == rf]
    for r in sorted(recs, key=lambda r: (r["ehull"], r["nsites"], r["id"])):
        s = to_structure(r)
        if SpacegroupAnalyzer(s, symprec=0.01).get_space_group_symbol() == sg:
            return s, r["id"], r["ehull"]
    raise RuntimeError(f"{formula} {sg} not found in MP OPTIMADE")


def cac6_structure():
    """CaC6 (R-3m): Ca at 3a, flat graphene layers midway, Ca above hexagon centres (AaAbAc stacking)."""
    from pymatgen.core import Lattice, Structure
    lat = Lattice.hexagonal(4.333, 13.572)
    sp, fc = [], []
    for (x0, y0), zc in (((0, 0), 0.0), ((2 / 3, 1 / 3), 1 / 3), ((1 / 3, 2 / 3), 2 / 3)):
        sp.append("Ca"); fc.append([x0, y0, zc])
    for zl in (1 / 6, 1 / 2, 5 / 6):
        for x, y in ((1 / 3, 0), (0, 1 / 3), (2 / 3, 2 / 3), (2 / 3, 0), (0, 2 / 3), (1 / 3, 1 / 3)):
            sp.append("C"); fc.append([x, y, zl])
    return Structure(lat, sp, fc)


def pair_accuracy(pred, lit):
    sc = [p for p, t in zip(pred, lit) if t > 0]
    no = [p for p, t in zip(pred, lit) if t == 0]
    pairs = [(a, b) for a in sc for b in no]
    return round(sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs), 3) if pairs else None


def metrics(rows, key):
    pred = [r[key] for r in rows]
    lit = [r["tcLitK"] for r in rows]
    rho = spearmanr(pred, lit)[0] if len(rows) > 2 else float("nan")
    return {"n": len(rows), "spearman": round(float(rho), 3), "scAboveNonSC": pair_accuracy(pred, lit)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ideas-dir", default=str(Path.home() / "Desktop" / "tc300-ideas"))
    ap.add_argument("--out", default="benchmark/tc_benchmark")
    a = ap.parse_args()
    st = Settings()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for formula, sg, tc, note in CASES + [PREDICTION]:
        cache_row = out.parent / "rows" / f"{formula}.json"
        if cache_row.exists():
            rows.append(json.loads(cache_row.read_text()))
            continue
        if formula == "CaC6":
            s = cac6_structure()
            src = "built from Emery et al., PRL 95, 087003 (2005): R-3m, a=4.333, c=13.572 A (MP lacks it)"
        elif formula == "Mg2IrH6":
            from pymatgen.core import Structure
            s = Structure.from_file(Path(a.ideas_dir) / "structures" / "control_Mg2IrH6.cif")
            src = "tc300-ideas control CIF (K2PtCl6 prototype)"
        else:
            s, mpid, eh = mp_structure(formula, sg, st.cache_dir)
            src = f"{mpid} (MP E_hull {1000 * eh:.0f} meV)"
        r = T.estimate_structure(s, st)
        row = {"formula": formula, "sg": sg, "tcLitK": tc, "litNote": note, "source": src,
               "isPrediction": formula == "Mg2IrH6",
               "lambda": r["lambda"], "lambdaStd": r["lambdaStd"], "omegaLogK": round(r["omegaLogK"], 1),
               "tcK_mu010": round(r["tcK_mu010"], 2), "tcK_mu013": round(r["tcK_mu013"], 2),
               "tcK_mu010_p10_p90": r["tcK_mu010_p10_p90"],
               "cso_lambda": r["cso"]["lambda"], "cso_tcK_mu010": round(r["cso"]["tcK_mu010"], 2),
               "rankScoreK": round(r["rankScoreK"], 2), "metal": r["metalCheck"]["verdict"],
               "inTrainingSet": r["inTrainingSet"], "imaginaryModes": r["structure"]["imaginaryModes"],
               "fracAbove100meV": r["phononInput"]["fracAbove100meV"], "flags": r["flags"], "runtimeS": r["runtimeS"]}
        row["cso_rank"] = 0.0 if row["metal"] == "likely-insulator" else row["cso_tcK_mu010"]
        rows.append(row)
        cache_row.parent.mkdir(parents=True, exist_ok=True)
        cache_row.write_text(json.dumps(row))
        print(f"{formula:8s} lit {tc:6.2f}  CPD lam {row['lambda']:.2f} Tc {row['tcK_mu010']:6.2f}-{row['tcK_mu013']:6.2f}"
              f"  CSO Tc {row['cso_tcK_mu010']:6.2f}  metal {row['metal']:16s} train {bool(row['inTrainingSet'])}"
              f"  imag {row['imaginaryModes']}  {row['runtimeS']} s", flush=True)
    exp = [r for r in rows if not r["isPrediction"]]
    unseen = [r for r in exp if not r["inTrainingSet"]]
    summary = {
        "label": T.LABEL, "model": T.MODEL_NAME, "nModels": T.N_MODELS_DEFAULT, "citation": T.CITATION,
        "wallS": round(time.time() - t0),
        "all_experimental": {k: metrics(exp, k) for k in ("rankScoreK", "tcK_mu010", "lambda", "cso_rank")},
        "not_in_training_set": {k: metrics(unseen, k) for k in ("rankScoreK", "tcK_mu010", "lambda", "cso_rank")},
        "MgB2_above_Cu": next(r for r in rows if r["formula"] == "MgB2")["rankScoreK"]
                         > next(r for r in rows if r["formula"] == "Cu")["rankScoreK"],
    }
    Path(str(out) + ".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    L = [f"# Tc estimate benchmark ({T.LABEL})", "",
         f"Model: {T.MODEL_NAME}, {T.N_MODELS_DEFAULT} members, fed with MACE-MP-0b3 phonons. {T.CITATION}.", "",
         "| material | lit. Tc (K) | in BETE-NET training data | lambda (CPD) | w_log (K) | Tc mu*=0.10 | Tc mu*=0.13 | CSO Tc mu*=0.10 | metal check | imag. modes | rank score |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        tr = "yes" if r["inTrainingSet"] else "no"
        L.append(f"| {r['formula']}{' (prediction)' if r['isPrediction'] else ''} | {r['tcLitK']:g} | {tr} | "
                 f"{r['lambda']:.2f} ± {r['lambdaStd']:.2f} | {r['omegaLogK']:.0f} | {r['tcK_mu010']:.1f} | {r['tcK_mu013']:.1f} | "
                 f"{r['cso_tcK_mu010']:.1f} | {r['metal']} | {r['imaginaryModes']} | {r['rankScoreK']:.1f} |")
    L += ["", "```", json.dumps(summary, indent=1), "```"]
    Path(str(out) + ".md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
