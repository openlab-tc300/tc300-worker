"""Check that our port of BETE-NET reproduces the authors' published predictions.

Feeds the authors' own inputs (training-database structures + DFT site-projected phonon DOS) to our
20-model CPD / CSO sub-ensembles and compares lambda with test_preds/{CPD,CSO}.json (100 models).
Usage: python scripts/check_betenet_port.py <betenet folder with database.json, repo/>
"""
import json
import sys
from pathlib import Path

import ase.io
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import pearsonr, spearmanr

from tc300_worker import tc_estimate as T

base = Path(sys.argv[1])
cache = base.parent
db = json.loads((base / "database.json").read_text())
keys = sorted(db["comp"], key=int)[::8]          # every 8th entry, ~100 materials
out = {}
for kind in ("cpd", "cso"):
    ref = json.loads((base / "repo" / "test_preds" / f"{kind.upper()}.json").read_text())
    ours, theirs, a2f_err = [], [], []
    for k in keys:
        atoms = ase.io.read(base / "repo" / "structures" / f"{k}.cif")
        feats = None
        if kind == "cpd":
            x = np.asarray(db["Ph_2x2x2_interpolated_Freq_meV"][k])
            xl = np.arange(0.25, 101, 0.1)
            feats = []
            for y in db["Ph_2x2x2_interpolated_Site_Proj_DOS"][k]:
                yl = savgol_filter(np.interp(xl, x, y), 101, 3, mode="interp")
                f = np.interp(T.FREQ_BINS, xl, yl)
                feats.append(np.where(f > 0, f, 0.0))
            feats = np.asarray(feats)
        p = T.predict_a2f(atoms, feats, cache, kind).mean(axis=0)
        ours.append(T.lambda_from_a2f(T.FREQ_BINS, p))
        theirs.append(ref["lamb_pred"][k])
        a2f_err.append(float(np.abs(p - np.asarray(ref["pred_avg"][k])).sum() / max(1e-9, np.abs(ref["pred_avg"][k]).sum())))
    out[kind] = {"n": len(keys), "pearson_lambda": round(pearsonr(ours, theirs)[0], 4),
                 "spearman_lambda": round(spearmanr(ours, theirs)[0], 4),
                 "median_abs_diff_lambda": round(float(np.median(np.abs(np.subtract(ours, theirs)))), 4),
                 "median_rel_a2F_L1_diff": round(float(np.median(a2f_err)), 4)}
    print(kind, out[kind], flush=True)
Path("benchmark/betenet_port_check.json").parent.mkdir(exist_ok=True)
Path("benchmark/betenet_port_check.json").write_text(json.dumps(out, indent=1))
