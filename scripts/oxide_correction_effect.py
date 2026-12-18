"""How much the MP2020 corrections improve the oxide/fluoride hulls: the calibration rows with and without them.
Offline (cached energies), report only: python scripts/oxide_correction_effect.py"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram  # noqa: E402
from pymatgen.core import Composition  # noqa: E402

from tc300_worker import pipeline as P  # noqa: E402
from tc300_worker.calibration import cal_family  # noqa: E402

st = P.Settings()
out = ["# Oxide and fluoride hulls with and without MP2020 corrections (ML, not DFT)", "",
       "Known Materials Project entries (in the models' training data, so optimistic). Right = same side of "
       "50 meV/atom as DFT.", "", "| model | n | right before | right after | wrongly refuted before | wrongly refuted after "
       "| wrongly passed before | wrongly passed after | MAE before | MAE after |", "|---|---|---|---|---|---|---|---|---|---|"]
for mk in ("orb-v3", "mace-mpa-0"):
    cache = P.MODELS[mk]["cache"]
    rows = [r for r in json.loads((ROOT / f"benchmark/calibration_rows/{mk}.json").read_text())["rows"]
            if cal_family(r["formula"]) == "oxide"]
    hulls, t = {}, []
    for r in rows:
        if r["system"] not in hulls:
            hulls[r["system"]] = P.reference_entries(r["system"].split("-"), None, cache, st.cache_dir, print)[0]
        refs = hulls[r["system"]]
        hit = [e for e in refs if e.name == r["id"]]
        e = hit[0].energy_per_atom if hit else json.loads(
            (st.cache_dir / "calib" / cache / f"{r['id']}.json").read_text())["e"]
        c = Composition(r["formula"])
        _, d = PhaseDiagram([x for x in refs if x.name != r["id"]]).get_decomp_and_e_above_hull(
            PDEntry(c, e * c.num_atoms), allow_negative=True)
        t.append((r["dftEHullMeV"], max(0, 1000 * d), max(0, r["mlSignedMeV"])))
    n = len(t)
    f = [[sum((x[i] <= 50) == (x[0] <= 50) for x in t), sum(x[i] > 50 >= x[0] for x in t),
          sum(x[i] <= 50 < x[0] for x in t), sum(abs(x[i] - x[0]) for x in t) / n] for i in (1, 2)]
    out.append(f"| {mk} | {n} | {f[0][0]} | {f[1][0]} | {f[0][1]} | {f[1][1]} | {f[0][2]} | {f[1][2]} | {f[0][3]:.0f} | {f[1][3]:.0f} |")
(ROOT / "benchmark/oxide_correction_effect.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
