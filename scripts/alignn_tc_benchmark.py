"""Benchmark the ALIGNN2 Alexandria superconductor models on the same materials as tc_benchmark.py.

Structures: same sources as tc_benchmark.py, relaxed with MACE (Stage-1 settings) so they match what the
pipeline would feed in. Adds two-track checks (MgB2, CaC6, Mg2IrH6). Writes benchmark/alignn_benchmark.{json,md}.
Training-set overlap: the Alexandria supercon dataset (ids only shipped with the model) was not downloaded,
so overlap is reported as 'unknown'.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import tc_benchmark as B  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from pymatgen.io.ase import AseAtomsAdaptor  # noqa: E402

from tc300_worker import pipeline as P  # noqa: E402
from tc300_worker import tc_estimate as T  # noqa: E402

EXTRA = [("Mg2IrH6", "Fm-3m", 160.0, "PREDICTION (Dolui 2024; Sanna 2024)")]


def main():
    ideas = Path.home() / "Desktop" / "tc300-ideas"
    st = P.Settings()
    calc, _, _ = P.get_calculator(st.model, st.device)
    rows, t0 = [], time.time()
    for formula, sg, tc, note in B.CASES + EXTRA:
        if formula == "CaC6":
            s = B.cac6_structure()
        elif formula == "Mg2IrH6":
            s = Structure.from_file(ideas / "structures" / "control_Mg2IrH6.cif")
        else:
            s, _, _ = B.mp_structure(formula, sg, st.cache_dir)
        s = s.get_primitive_structure()
        atoms, _, _ = P.relax(s, calc)
        rel = AseAtomsAdaptor.get_structure(atoms)
        a_unrel = T.alignn_tc(s)
        a = T.alignn_tc(rel)
        bn = B.Path("benchmark/rows") / f"{formula}.json"
        bete = json.loads(bn.read_text())["rankScoreK"] if bn.exists() else None
        metal = T.metal_check(rel.composition.reduced_formula)["verdict"]
        rows.append({"formula": formula, "tcLitK": tc, "isPrediction": formula == "Mg2IrH6", "note": note,
                     "alignnTcK": a["tcK"], "alignnLambda": a["lambda"], "alignnWlog": a["omegaLogK"],
                     "alignnTcK_unrelaxedInput": a_unrel["tcK"], "betenetRankK": bete, "metal": metal,
                     "alignnRankK": 0.0 if metal == "likely-insulator" else a["tcK"]})
        print(f"{formula:8s} lit {tc:6.2f}  ALIGNN Tc {a['tcK']:6.2f} (unrelaxed {a_unrel['tcK']:6.2f}) "
              f"lam {a['lambda']:.2f} wlog {a['omegaLogK']:.0f}  BETE {bete}", flush=True)
    exp = [r for r in rows if not r["isPrediction"]]
    summ = {"model": T.ALIGNN_MODEL_NAME, "version": T.ALIGNN_VERSION, "label": T.LABEL,
            "trainingOverlap": "unknown (Alexandria supercon dataset not downloaded)", "wallS": round(time.time() - t0)}
    for k in ("alignnTcK", "alignnRankK", "alignnLambda", "betenetRankK"):
        summ[k] = B.metrics(exp, k)
    lit_sc = [r for r in exp if r["tcLitK"] > 0]
    summ["nonzeroOnly_alignnTcK"] = B.metrics(lit_sc, "alignnTcK")
    Path("benchmark/alignn_benchmark.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    L = [f"# ALIGNN2 Alexandria Tc benchmark ({T.LABEL})", "", f"Model: {T.ALIGNN_VERSION}. {T.ALIGNN_CITATION}.",
         "Structures relaxed with MACE first. Training-set overlap unknown (dataset not downloaded).", "",
         "| material | lit. Tc (K) | ALIGNN Tc (K) | ALIGNN Tc, unrelaxed input | lambda | w_log | BETE-NET rank (K) | metal check |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['formula']}{' (prediction)' if r['isPrediction'] else ''} | {r['tcLitK']:g} | {r['alignnTcK']:.1f} | "
                 f"{r['alignnTcK_unrelaxedInput']:.1f} | {r['alignnLambda']:.2f} | {r['alignnWlog']:.0f} | {r['betenetRankK']} | {r['metal']} |")
    L += ["", "```", json.dumps(summ, indent=1), "```"]
    Path("benchmark/alignn_benchmark.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
