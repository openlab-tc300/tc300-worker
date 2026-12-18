"""Fit the stability-probability error model (tc300_worker/calibration.py) and test it.

    python scripts/calibrate_probability.py run  [--models orb-v3 mace-mpa-0 mace-mp-0b3] [--max-minutes N]
    python scripts/calibrate_probability.py rehull     (offline: hull distances again from the cached energies)
    python scripts/calibrate_probability.py fit

`run` relaxes Materials Project structures from the focus chemistries (hydrides, borides/carbides, a few
intermetallics) with each ML model, exactly as Stage 1 does (space group kept, competitors = MP phases within
50 meV/atom of MP's hull relaxed with the same model, cached), and stores ML vs DFT hull distances in
benchmark/calibration_rows/<model>.json (resumable).
`fit` fits bias and sigma per model and family (Tobit, Student-t errors), writes
tc300_worker/data/stability_calibration.json and benchmark/probability_calibration.md (reliability tables on
a held-out half of the chemical systems, MAE, classification at 50 meV/atom).

Labels: MP "gga_gga+u" energy_above_hull (MP2020-corrected GGA/GGA+U). Each entry's own structure is left out
of the reference hull it is measured against; DFT-stable entries (E_hull = 0) are censored (DFT distance <= 0).
LEAKAGE: every MP structure is in MPtrj, the training set of all three models. The fitted sigma is therefore
optimistic; calibration.LEAK_SIGMA is added in quadrature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

ROWS = ROOT / "benchmark" / "calibration_rows"
SYSTEMS = [
    # hydrides (hulls with the hydrogen correction)
    "H-Li", "H-Na", "H-K", "H-Mg", "H-Ca", "H-Sr", "H-Ba", "Al-H", "H-Y", "H-La", "H-Ti", "H-Zr", "H-Pd",
    "Al-H-Li", "Al-H-Na", "Fe-H-Mg", "Co-H-Mg", "H-Mg-Ni", "H-K-Pt", "H-Na-Pd",
    "H-Mg-Ru", "H-Ir-Na", "H-Rh-Sr",
    # (B-H systems dropped: borane molecular-crystal references take ~15 min each per model and do not converge)
    # borides / carbides / B-C
    "B-Mg", "B-Ca", "B-Sr", "Al-B", "B-Ti", "B-Nb", "B-Y", "B-La", "C-Ti", "C-Nb", "C-Fe", "C-Mo",
    "C-Ca", "C-Y", "B-C", "B-C-Mg", "B-C-Li", "B-C-Ca", "B-C-Sc", "B-C-Y",
    # other (intermetallics, pnictides)
    "Ge-Nb", "Al-Nb", "Nb-Sn", "Si-V", "Ba-Si", "As-Ca-Fe", "Ba-Sb-V",
    # oxides and fluorides (hulls with MP2020 corrections): cuprates, nickelates, iron and other +U metals, no-U controls
    "Cu-O", "Fe-O", "Ni-O", "Co-O", "Mn-O", "O-V", "Cr-O", "O-Ti", "F-Fe",
    "Ca-Cu-O", "Cu-O-Sr", "Ba-Cu-O", "Cu-La-O", "La-Ni-O", "Ni-O-Sr", "Nd-Ni-O", "Fe-O-Sr", "Fe-La-O",
    "Co-Na-O", "Mn-O-Sr", "O-Sr-V", "Li-O-Ti", "Ba-Bi-O", "Mo-Na-O", "O-Ru-Sr", "F-K-Ni",
    "As-Fe-La-O", "As-Fe-Nd-O",
]
MAX_ENTRY_SITES = 20
MAX_PER_SYSTEM = 7
EHULL_MAX_EV = 0.30


def split_of(system: str) -> str:
    """Deterministic half split by chemical system: 'fit' or 'test'."""
    return "fit" if int(hashlib.sha256(system.encode()).hexdigest(), 16) % 2 == 0 else "test"


def pick_entries(recs: list[dict], els: list[str]) -> list[dict]:
    full = [r for r in recs if sorted(r["elements"]) == sorted(els) and r["nsites"] <= MAX_ENTRY_SITES
            and r["ehull"] <= EHULL_MAX_EV]
    full.sort(key=lambda r: (r["ehull"], r["nsites"], r["id"]))
    stable = [r for r in full if r["ehull"] <= 1e-6][:3]
    chosen = list(stable)
    for lo, hi in ((1e-6, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, EHULL_MAX_EV)):
        b = [r for r in full if lo < r["ehull"] <= hi and r not in chosen]
        if b:
            chosen.append(min(b, key=lambda r: (r["nsites"], r["ehull"], r["id"])))
    for r in full:
        if len(chosen) >= MAX_PER_SYSTEM:
            break
        if r not in chosen:
            chosen.append(r)
    return chosen[:MAX_PER_SYSTEM]


def run(models: list[str], max_minutes: float) -> None:
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Composition
    from tc300_worker import pipeline as P
    from tc300_worker.corrections import oxide_kind
    from tc300_worker.references import ReferenceError_, fetch_chemsys, to_structure
    t_start = time.time()
    st = P.Settings()
    ROWS.mkdir(parents=True, exist_ok=True)
    for mk in models:
        m = P.MODELS[mk]
        f = ROWS / f"{mk}.json"
        done = json.loads(f.read_text()) if f.exists() else {"model": mk, "rows": [], "systemsDone": []}
        calc, dev, _ = P.get_calculator(mk, st.device)
        edir = st.cache_dir / "calib" / m["cache"]
        edir.mkdir(parents=True, exist_ok=True)
        for system in SYSTEMS:
            if system in done["systemsDone"]:
                continue
            if (time.time() - t_start) / 60 > max_minutes:
                print(f"time budget reached ({max_minutes} min); stopping (resumable)")
                return
            els = system.split("-")
            t = time.time()
            try:
                recs = fetch_chemsys(els, st.cache_dir, max_nsites=P.MAX_REF_SITES)
                entries = pick_entries(recs, els)
                if not entries:
                    done["systemsDone"].append(system)
                    continue
                refs, used, _ = P.reference_entries(els, calc, m["cache"], st.cache_dir, lambda *a: None)
            except ReferenceError_ as e:
                print(f"{mk} {system}: skipped ({e})")
                done["systemsDone"].append(system)
                continue
            for r in entries:
                g = edir / f"{r['id']}.json"
                ref_hit = [e for e in refs if e.name == r["id"]]
                if ref_hit:
                    e_pa = ref_hit[0].energy_per_atom
                elif g.exists():
                    e_pa = json.loads(g.read_text())["e"]
                else:
                    try:
                        _, e_pa, _ = P.relax(to_structure(r), calc)
                    except Exception as ex:  # noqa: BLE001
                        print(f"   {r['id']} relax failed: {ex}")
                        continue
                    g.write_text(json.dumps({"e": e_pa}))
                others = [e for e in refs if e.name != r["id"]]
                comp = Composition(r["formula"])
                kind = oxide_kind(to_structure(r)) if "O" in els and len(els) > 1 else None
                _, dist = P.e_above_hull(comp, e_pa, others, kind)
                done["rows"].append({"system": system, "id": r["id"], "formula": comp.reduced_formula,
                                     "nsites": r["nsites"], "dftEHullMeV": round(1000 * r["ehull"], 2),
                                     "mlSignedMeV": round(dist, 2), "split": split_of(system)})
            done["systemsDone"].append(system)
            f.write_text(json.dumps(done, indent=1))
            print(f"{mk} {system}: {len(entries)} entries, {len(refs)} refs, {time.time() - t:.0f} s "
                  f"(total {(time.time() - t_start) / 60:.1f} min)", flush=True)


def rehull() -> None:
    """Recompute every row from the cached energies, after a change of the energy corrections. No GPU, no network."""
    from pymatgen.core import Composition
    from tc300_worker import pipeline as P
    from tc300_worker.corrections import oxide_kind
    from tc300_worker.references import fetch_chemsys, to_structure
    st = P.Settings()
    for f in sorted(ROWS.glob("*.json")):
        d = json.loads(f.read_text())
        cache = P.MODELS[d["model"]]["cache"]
        refs, n = {}, 0
        for r in d["rows"]:
            els = r["system"].split("-")
            if r["system"] not in refs:
                refs[r["system"]] = P.reference_entries(els, None, cache, st.cache_dir, print)[0]
            hull = refs[r["system"]]
            hit = [e for e in hull if e.name == r["id"]]
            e_pa = hit[0].energy_per_atom if hit else json.loads(
                (st.cache_dir / "calib" / cache / f"{r['id']}.json").read_text())["e"]
            kind = None
            if "O" in els:
                rec = next(x for x in fetch_chemsys(els, st.cache_dir, max_nsites=P.MAX_REF_SITES) if x["id"] == r["id"])
                kind = oxide_kind(to_structure(rec))
            _, dist = P.e_above_hull(Composition(r["formula"]), e_pa, [e for e in hull if e.name != r["id"]], kind)
            n += abs(dist - r["mlSignedMeV"]) > 0.02
            r["mlSignedMeV"] = round(dist, 2)
        f.write_text(json.dumps(d, indent=1))
        print(f"{d['model']}: {n} of {len(d['rows'])} rows changed")


def fit() -> None:
    import numpy as np
    from tc300_worker import calibration as C
    out = {"id": "mp-2026-12-16", "label": "fitted on Materials Project DFT hull distances (in training data!)",
           "nu": C.NU, "leakSigma": C.LEAK_SIGMA, "stableLimitMeV": C.STABLE_LIMIT_MEV, "models": {}}
    md = ["# Stability-probability calibration (ML-computed, approximate — not DFT)", "",
          "Generated by `scripts/calibrate_probability.py fit`. Labels: Materials Project `gga_gga+u` "
          "energy_above_hull. **Leakage:** every structure here is in MPtrj (training data of all three models), "
          f"so the fitted sigma is optimistic; sigma_used = sqrt(sigma_fit^2 + {C.LEAK_SIGMA:.0f}^2). "
          "Error model: E_DFT = E_ML - bias + sigma * t(nu=4); DFT-stable entries are censored (Tobit).", ""]
    summary = []
    for f in sorted(ROWS.glob("*.json")):
        d = json.loads(f.read_text())
        mk, rows = d["model"], d["rows"]
        if not rows:
            continue
        res = {}
        fams = {"all": rows}
        for r in rows:
            fams.setdefault(C.cal_family(r["formula"]), []).append(r)
        md += [f"## {mk} ({len(rows)} entries, {len({r['system'] for r in rows})} systems)", "",
               "| family | n | censored | bias (meV/atom) | sigma fit | sigma used | MAE clipped (uncensored) |",
               "|---|---|---|---|---|---|---|"]
        for fam, rs in fams.items():
            if len(rs) < 8 and fam != "all":
                continue
            x = [r["mlSignedMeV"] for r in rs]
            y = [r["dftEHullMeV"] for r in rs]
            c = [r["dftEHullMeV"] <= 1e-3 for r in rs]
            p = C.fit_tobit_t(x, y, c)
            p["sigmaUsed"] = float(np.hypot(p["sigmaFit"], C.LEAK_SIGMA))
            unc = [(max(0, a), b) for a, b, cc in zip(x, y, c) if not cc]
            p["maeClippedMeV"] = round(float(np.mean([abs(a - b) for a, b in unc])), 1) if unc else None
            res[fam] = p
            md.append(f"| {fam} | {p['n']} | {p['nCensored']} | {p['bias']:+.1f} | {p['sigmaFit']:.1f} | "
                      f"{p['sigmaUsed']:.1f} | {p['maeClippedMeV']} |")
        out["models"][mk] = res
        # held-out check: fit on 'fit' systems, predict 'test' systems
        tr = [r for r in rows if r["split"] == "fit"]
        te = [r for r in rows if r["split"] == "test"]
        cal_tr = {"id": "split", "models": {mk: {}}}
        trf = {"all": tr}
        for r in tr:
            trf.setdefault(C.cal_family(r["formula"]), []).append(r)
        for fam, rs in trf.items():
            if len(rs) < 8 and fam != "all":
                continue
            p = C.fit_tobit_t([r["mlSignedMeV"] for r in rs], [r["dftEHullMeV"] for r in rs],
                              [r["dftEHullMeV"] <= 1e-3 for r in rs])
            p["sigmaUsed"] = float(np.hypot(p["sigmaFit"], C.LEAK_SIGMA))
            cal_tr["models"][mk][fam] = p
        probs = [C.params(mk, r["formula"], cal_tr) for r in te]
        ps = [C.p_below(50.0, max(0.0, r["mlSignedMeV"]), q["bias"], q["sigma"], q["nu"]) for r, q in zip(te, probs)]
        obs = [r["dftEHullMeV"] <= 50.0 for r in te]
        rel = C.reliability(ps, obs)
        md += ["", f"Held-out reliability (fit on {len(tr)} entries of half the systems, tested on the other "
               f"{len(te)}): P = P(DFT E_hull <= 50 | ML E_hull).", "",
               "| predicted P | n | mean P | observed fraction stable |", "|---|---|---|---|"]
        md += [f"| {b['bin']} | {b['n']} | {b['meanP']} | {b['observed']} |" for b in rel]
        hard = [(max(0, r["mlSignedMeV"]) <= 50) == o for r, o in zip(rows, [r["dftEHullMeV"] <= 50 for r in rows])]
        brier = float(np.mean([(p_ - o) ** 2 for p_, o in zip(ps, obs)])) if ps else None
        summary.append((mk, len(rows), res["all"]["bias"], res["all"]["sigmaFit"], res["all"].get("maeClippedMeV"),
                        sum(hard) / len(hard), brier))
        md.append("")
    md += ["## Summary (all families)", "",
           "| model | n | bias | sigma fit | MAE clipped | accuracy of the hard 50 meV cut | Brier (held-out) |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {a} | {b} | {c:+.1f} | {d:.1f} | {e} | {f_:.3f} | {'-' if g is None else f'{g:.3f}'} |"
           for a, b, c, d, e, f_, g in summary]
    (ROOT / "tc300_worker" / "data" / "stability_calibration.json").write_text(json.dumps(out, indent=1))
    (ROOT / "benchmark" / "probability_calibration.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "rehull", "fit"])
    ap.add_argument("--models", nargs="+", default=["orb-v3", "mace-mpa-0", "mace-mp-0b3"])
    ap.add_argument("--max-minutes", type=float, default=150)
    a = ap.parse_args()
    run(a.models, a.max_minutes) if a.cmd == "run" else rehull() if a.cmd == "rehull" else fit()
