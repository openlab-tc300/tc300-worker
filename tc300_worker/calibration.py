"""Calibrated stability probability (review F2, recommendation 2).

Instead of a hard "E_hull <= 50 meV/atom" cut on the ML number we report

    pStable = P(E_hull_DFT <= 50 meV/atom | ML E_hull, model, family)

with an error model fitted on Materials Project structures that have a DFT hull distance
(scripts/calibrate_probability.py, benchmark/probability_calibration.md):

    E_hull_DFT = E_hull_ML - bias_family + sigma_family * t_nu

(Student-t errors, nu = NU, so the occasional 80-100 meV/atom miss is not "impossible"). Families:
'oxide' (contains O or F; hull with MP2020 corrections), 'hydride' (H), 'boride-carbide' (B or C), 'other'. Stable MP entries (DFT E_hull = 0) are
censored observations (the DFT distance is <= 0, not exactly 0), fitted with a Tobit likelihood.

Leakage: the MP structures are in the training data of all three models (MPtrj), so the fitted sigma is
optimistic. sigma_used = sqrt(sigma_fit^2 + LEAK_SIGMA^2) adds an allowance for compounds the model has
not seen (Matbench Discovery: Orb v3 MAE 23 meV/atom on WBM, i.e. sigma ~ 29 for a Gaussian).

Statuses (verdict_v3):
  imaginary modes (after soft-mode following)    -> 'refuted'
  pStable >= P_CUT                               -> 'ml_stable'
  pMetastable >= P_CUT (families with a band)    -> 'ml_metastable'
  max(pStable, pMetastable) >= P_UNCERTAIN       -> 'ml_uncertain'  (not refuted: worth a DFT look)
  otherwise                                      -> 'refuted'
pMetastable = P(E_hull_DFT <= METASTABLE_LIMIT_MEV[family]); for hydrides and B+C frameworks there is no band.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

STABLE_LIMIT_MEV = 50.0
# DFT (static) limits of the metastable band, by STATUS family (model.material_family):
# other: 150 (synthesised metastable carbides/A15/clathrates/diamond, metastable_calibration.md);
# hydride: none (user decision 2026-12-16, was 80: the hydrides known to be made and metastable sit at 13 or
#          below in DFT, so nothing supports a band; Mg2IrH6, never made, now reads "uncertain"); bc-framework: none.
METASTABLE_LIMIT_MEV = {"hydride": STABLE_LIMIT_MEV, "bc-framework": STABLE_LIMIT_MEV, "other": 150.0}
P_CUT = 0.5
P_UNCERTAIN = 0.2
NU = 4.0
LEAK_SIGMA = 20.0
CAL_FILE = Path(__file__).with_name("data") / "stability_calibration.json"
DEFAULT_PARAMS = {"bias": 0.0, "sigma": 45.0, "nu": NU, "n": 0, "source": "default (no calibration file)"}

_CACHE: dict = {}


def cal_family(formula: str) -> str:
    from pymatgen.core import Composition
    els = {e.symbol for e in Composition(formula).elements}
    if els & {"O", "F"}:
        return "oxide"
    if "H" in els:
        return "hydride"
    if els & {"B", "C"}:
        return "boride-carbide"
    return "other"


def t_cdf(x: float, nu: float) -> float:
    """Student-t CDF (nu = inf: normal)."""
    from scipy.stats import norm, t
    return float(norm.cdf(x) if math.isinf(nu) else t.cdf(x, nu))


def t_logpdf(x, nu: float):
    from scipy.stats import norm, t
    return norm.logpdf(x) if math.isinf(nu) else t.logpdf(x, nu)


def t_logcdf(x, nu: float):
    from scipy.stats import norm, t
    return norm.logcdf(x) if math.isinf(nu) else t.logcdf(x, nu)


def p_below(limit: float, e_ml: float, bias: float, sigma: float, nu: float = NU) -> float:
    """P(E_DFT <= limit | E_ML) for E_DFT = E_ML - bias + sigma * t_nu."""
    return t_cdf((limit - (e_ml - bias)) / sigma, nu)


def load(path: Path | None = None) -> dict:
    p = Path(path or CAL_FILE)
    if str(p) not in _CACHE:
        _CACHE[str(p)] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _CACHE[str(p)]


def params(model: str, formula: str, data: dict | None = None) -> dict:
    """Error-model parameters for (model key, family); sigma already includes the leakage allowance."""
    from .pipeline import model_key
    d = load() if data is None else data
    fam = cal_family(formula)
    m = (d.get("models") or {}).get(model_key(model), {})
    p = m.get(fam) or m.get("all")
    if not p:
        return dict(DEFAULT_PARAMS, family=fam, calibration="default")
    return {"bias": p["bias"], "sigma": p["sigmaUsed"], "nu": p.get("nu", NU), "n": p.get("n", 0),
            "family": fam, "calibration": f"{d.get('id', '?')}/{model_key(model)}/{fam if fam in m else 'all'}"}


def probabilities(e_ml: float, formula: str, model: str, data: dict | None = None) -> dict:
    from .model import material_family
    p = params(model, formula, data)
    fam = material_family(formula)
    ps = p_below(STABLE_LIMIT_MEV, e_ml, p["bias"], p["sigma"], p["nu"])
    lim = METASTABLE_LIMIT_MEV[fam]
    pm = p_below(lim, e_ml, p["bias"], p["sigma"], p["nu"]) if lim > STABLE_LIMIT_MEV else ps
    return {"pStable": round(ps, 3), "pMetastable": round(pm, 3), "family": fam, "calFamily": p["family"],
            "metastableLimitMeV": lim, "bias": round(p["bias"], 1), "sigma": round(p["sigma"], 1),
            "calibration": p["calibration"][:60]}


def verdict_v3(e_ml: float, imag: int, formula: str, model: str, data: dict | None = None) -> tuple[str, str, dict]:
    pr = probabilities(e_ml, formula, model, data)
    ps, pm = pr["pStable"], pr["pMetastable"]
    if imag > 0:
        return "refuted", "Unstable (ML): imaginary phonons", pr
    if ps >= P_CUT:
        return "ml_stable", f"Stable (ML, P={ps:.2f}), Tc not computed"[:40], pr
    if pm >= P_CUT and pr["metastableLimitMeV"] > STABLE_LIMIT_MEV:
        return "ml_metastable", f"Metastable (ML, P={pm:.2f})", pr
    if max(ps, pm) >= P_UNCERTAIN:
        return "ml_uncertain", f"Uncertain (ML, P={max(ps, pm):.2f})", pr
    return "refuted", "Unstable (ML): above hull", pr


# ---------------------------------------------------------------- fitting (used by the calibration script)
def fit_tobit_t(x, y, censored, nu: float = NU) -> dict:
    """Maximum-likelihood bias and sigma for y = x - bias + sigma * t_nu.
    censored[i] True: y[i] is only known to be <= 0 (stable MP entry). Deterministic (Nelder-Mead, fixed start)."""
    import numpy as np
    from scipy.optimize import minimize
    x, y, c = np.asarray(x, float), np.asarray(y, float), np.asarray(censored, bool)

    def nll(th):
        b, ls = th
        s = math.exp(ls)
        z = (y - (x - b)) / s
        ll = np.where(c, t_logcdf((0.0 - (x - b)) / s, nu), t_logpdf(z, nu) - ls)
        return -float(ll.sum())
    r = minimize(nll, x0=[0.0, math.log(30.0)], method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    b, ls = r.x
    return {"bias": float(b), "sigmaFit": float(math.exp(ls)), "nu": nu, "n": int(len(x)),
            "nCensored": int(c.sum()), "nll": float(r.fun)}


def reliability(probs, outcomes, edges=(0.0, 0.2, 0.5, 0.8, 0.95, 1.0001)) -> list[dict]:
    """Reliability table: per bin of predicted P, the mean prediction and the observed frequency."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [(p, o) for p, o in zip(probs, outcomes) if lo <= p < hi]
        rows.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": len(sel),
                     "meanP": round(sum(p for p, _ in sel) / len(sel), 3) if sel else None,
                     "observed": round(sum(1 for _, o in sel if o) / len(sel), 3) if sel else None})
    return rows
