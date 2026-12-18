"""Re-run the ideas that the OLD Stage 1 (MACE-MP-0b3) refuted through the current method.

    python scripts/rescreen_ideas.py [--max-minutes N] [--report] [--list]

Input: the first screen of ../tc300-ideas (data/screen/*.json, output/ideas.jsonl), minus the 7 earlier passes
already re-run by review_rerun.py. Each idea gets Stage 1 (Orb v3); only Stage-1 passes ('ml_stable',
'ml_metastable') go on to Stage 2 (MACE-MPA-0), as in the live pipeline. Resumable, one row saved at a time.
Writes benchmark/rescreen_ideas.json and .md. ML-computed, approximate - not DFT.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import review_rerun as R

ROOT = R.ROOT
IDEAS_ROOT = ROOT.parent / "tc300-ideas"
DONE_FORMULAS = {"CaCuO2", "CaFe2As2", "Mg2CoH6", "Ca2IrH6", "Ca2AuH6", "Sr2AuH6", "BaV3Sb5"}
OUT = ROOT / "benchmark" / "rescreen_ideas.json"
PASS = {"ml_stable", "ml_metastable"}


def load_ideas() -> dict:
    from pymatgen.core import Composition
    red = lambda f: Composition(f).reduced_formula
    skip = {red(f) for f in DONE_FORMULAS}
    meta = {}
    for ln in (IDEAS_ROOT / "output" / "ideas.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            i = json.loads(ln)
            meta[i["idea_id"]] = i
    out = {}
    for f in sorted((IDEAS_ROOT / "data" / "screen").glob("*.json")):
        old = json.loads(f.read_text(encoding="utf-8"))
        iid = old["idea_id"]
        if iid.startswith("control:") or red(old["formula"]) in skip:
            continue
        out[iid] = {"formula": old["formula"], "track": meta[iid]["track"], "novelty": meta[iid].get("novelty"),
                    "cif": IDEAS_ROOT / meta[iid]["cif_path"], "old": old}
    return out


def report(done: dict, ideas: dict):
    rows = [(ideas[k], done.get(k)) for k in ideas]
    ran = [r for r in rows if r[1]]
    n = {}
    for _, r in ran:
        s = r["stage1"].get("statusV3", "skipped")
        n[s] = n.get(s, 0) + 1
    md = ["# Re-screen of the ideas the old Stage 1 refuted", "",
          "ML-computed, approximate - not DFT. Old: MACE-MP-0b3, 50 meV/atom rule, no hull completion. New: Orb v3, calibrated",
          "P(stable), soft-mode following, hull completion; Stage 2 (MACE-MPA-0) only for Stage-1 passes.", "",
          f"{len(ran)} of {len(rows)} run. New Stage-1 statuses: " + (", ".join(f"{v} {k}" for k, v in sorted(n.items())) or "-") + ".", "",
          "| formula | track | novelty | old E_hull / imag | new E_hull / imag | P(stable) | new status | Stage 2 | hull confidence | soft mode |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"ml_stable": 0, "ml_metastable": 1, "ml_uncertain": 2, "refuted": 3}
    ran.sort(key=lambda x: (order.get(x[1]["stage1"].get("statusV3"), 9), x[1]["stage1"].get("eHullMeV", 9e9)))
    for i, r in ran:
        a, o, b = r["stage1"], i["old"], r.get("stage2")
        if "skipped" in a:
            md.append(f"| {i['formula']} | {i['track']} | {i['novelty']} | {o.get('mlEHullMeV')} / {o.get('imaginaryModes')} | skipped: {a['skipped'][:60]} | | | | | |")
            continue
        s2 = "-" if not b else ("skipped" if "skipped" in b else f"{b['eHullMeV']} / {b['imag']} -> {b['status']}")
        md.append(f"| {i['formula']} | {i['track']} | {i['novelty']} | {o.get('mlEHullMeV')} / {o.get('imaginaryModes')} | {a['eHullMeV']} / {a['imag']} | "
                  f"{a['pStable']:.2f} | {a['statusV3']} | {s2} | {a['hullConfidence'].split(':')[0]} | {a['softMode'] or '-'} |")
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=480)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    ideas = load_ideas()
    if a.list:
        for k, v in ideas.items():
            print(k, v["formula"], v["track"], v["novelty"], v["old"].get("mlEHullMeV"), v["old"].get("imaginaryModes"), v["old"].get("verdict"), v["cif"].exists())
        print(len(ideas))
    else:
        if not a.report:
            R.OUT, R.report = OUT, lambda d: None
            R.CASES = [(k, v["cif"], k) for k, v in ideas.items()]
            R.main(False, None, a.max_minutes)
            d = json.loads(OUT.read_text())
            ok = [k for k, r in d.items() if r["stage1"].get("statusV3") in PASS]
            if ok:
                R.main(True, ok, a.max_minutes)
        report(json.loads(OUT.read_text()), ideas)
