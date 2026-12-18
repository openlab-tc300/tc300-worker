"""The shared data model between the worker, the website (app.js) and firestore.rules.

Keep these names and limits in sync with firestore.rules (see docs in README, "Data model").

AI-guess fields (written by the browser Gemini agent / contributors): eHullMeV, imaginaryModes,
predictedTcK, lambdaEP. The worker NEVER writes these.

ML Stage-1 fields (written only by this worker, only by the lease holder):
  mlEHullMeV        number, 0..10000, energy above the ML convex hull, meV/atom
  mlImaginaryModes  int, 0..1000, phonon branches that go imaginary (< -tol) somewhere on the q-mesh
  mlStage1          map, provenance (see STAGE1_KEYS)
Status after Stage 1: 'ml_stable' (E_hull <= 50 and no imaginary modes; Tc NOT computed)
                      or 'refuted' (archived to the graveyard with stage 'Unstable (ML)').
Proposed rules (rules_v2=True): the calibrated verdict (calibration.verdict_v3) with the top-level fields
  mlPStable, mlPMetastable  numbers 0..1, P(E_hull_DFT <= 50) and P(E_hull_DFT <= family band limit)
and the statuses 'ml_stable' / 'ml_metastable' / 'ml_uncertain' / 'refuted'.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

LABEL = "ML-computed, approximate — not DFT"
E_HULL_LIMIT_MEV = 50.0
E_HULL_MAX_STORED = 10000.0
IMAG_MAX_STORED = 1000

# Keys allowed in the mlStage1 provenance map (must match firestore.rules validStage1()).
STAGE1_KEYS = [
    "label", "model", "modelVersion", "packages", "device", "workerVersion",
    "workerUid", "workerHandle", "cifSha256", "relaxedFormula", "relaxedSpaceGroup",
    "volumeChangePct", "fmaxEvA", "hullDistMeV", "nRefPhases", "refSource", "supercell",
    "qMesh", "imagTolTHz", "minFreqTHz", "runtimeS", "tc", "completedAt",
]
# Extra optional mlStage1 keys under the proposed rules (rules_v2): calibrated probabilities, the
# soft-mode summary and the report-only thermodynamic hulls of hydrides.
STAGE1_KEYS_V2 = ["hullConfidence", "pStable", "pMetastable", "calibration", "softMode",
                  "eHullZpeMeV", "eHull300KMeV"]
STATUSES_V3 = ("ml_stable", "ml_metastable", "ml_uncertain", "refuted")
STABLE_E_CAP_MEV = 150.0     # sanity cap in the rules: no 'ml_stable' above this ML E_hull, whatever P says

# Keys allowed in the mlSkip map (a worker could not run Stage 1 on this candidate).
SKIP_KEYS = ["reason", "cifSha256", "workerUid", "at"]

LEASABLE_FOR_STAGE1 = ("conjecture", "checked")   # plus 'in_work' with an expired lease


def cif_sha256(cif: str) -> str:
    """Same hash the rules compute: hashing.sha256(cifData) as lowercase hex of the UTF-8 bytes."""
    return hashlib.sha256((cif or "").encode("utf-8")).hexdigest()


def stage1_verdict(e_hull_mev: float, imag: int) -> tuple[str, str]:
    """Returns (status, short stage text)."""
    if e_hull_mev > E_HULL_LIMIT_MEV:
        return "refuted", "Unstable (ML): above hull"
    if imag > 0:
        return "refuted", "Unstable (ML): imaginary phonons"
    return "ml_stable", "Stable (ML), Tc not computed"


# ---------------------------------------------------------------- metastable track (local, v2)
# NOT used for database writes until the proposed rules change (proposed-rules-change.md) is approved.
CALIBRATION_FILE = Path(__file__).with_name("data") / "metastable_calibration.json"
FAMILIES = ("hydride", "bc-framework", "other")


def material_family(formula: str) -> str:
    """'hydride' (contains H); 'bc-framework' (contains both B and C, no H: the B-C clathrate cages,
    made at high pressure); else 'other' (intermetallics, carbides, borides, nitrides, clathrates...)."""
    from pymatgen.core import Composition
    els = {e.symbol for e in Composition(formula).elements}
    if "H" in els:
        return "hydride"
    if {"B", "C"} <= els:
        return "bc-framework"
    return "other"


def metastable_limits() -> dict:
    """Per-family upper E_hull limit (meV/atom) for 'ml_metastable', from the calibration file.
    Without a calibration file every limit is E_HULL_LIMIT_MEV, i.e. no metastable band."""
    lim = {f: E_HULL_LIMIT_MEV for f in FAMILIES}
    if CALIBRATION_FILE.exists():
        data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        for f, v in data.get("limitsMeV", {}).items():
            lim[f] = max(E_HULL_LIMIT_MEV, float(v))
    return lim


def stage1_verdict_v2(e_hull_mev: float, imag: int, formula: str, limits: dict | None = None) -> tuple[str, str]:
    """Like stage1_verdict, plus 'ml_metastable': no imaginary modes and
    50 < E_hull <= the family's calibrated limit (synthesized metastable compounds reach that far)."""
    if imag > 0:
        return "refuted", "Unstable (ML): imaginary phonons"
    if e_hull_mev <= E_HULL_LIMIT_MEV:
        return "ml_stable", "Stable (ML), Tc not computed"
    fam = material_family(formula)
    lim = (limits or metastable_limits())[fam]
    if e_hull_mev <= lim:
        return "ml_metastable", f"Metastable (ML, {fam} <= {lim:.0f} meV)"[:40]
    return "refuted", "Unstable (ML): above hull"


def ai_numbers_pass(doc: dict) -> bool:
    """Would the browser's AI screen call this 'checked'? (Used to restore status on release.)"""
    try:
        return (doc.get("eHullMeV") is not None and float(doc["eHullMeV"]) <= 50
                and int(doc.get("imaginaryModes")) == 0 and float(doc.get("predictedTcK")) >= 293)
    except (TypeError, ValueError):
        return False


def stored_numbers(result: dict) -> tuple[float, int]:
    e = round(min(max(float(result["eHullMeV"]), 0.0), E_HULL_MAX_STORED), 1)
    n = int(min(max(int(result["imaginaryModes"]), 0), IMAG_MAX_STORED))
    return e, n


def provenance(result: dict, worker_uid: str, worker_handle: str, rules_v2: bool = False) -> dict:
    """Compact provenance map (< ~1.2 KB). Values are trimmed to the rule limits.

    rules_v2=True adds 'hullConfidence' (needs the proposed rules change; off for the live site)."""
    p = result["provenance"]
    out = {
        "label": LABEL,
        "model": str(p["model"])[:80],
        "modelVersion": str(p["modelVersion"])[:80],
        "packages": str(p["packages"])[:300],
        "device": str(p["device"])[:60],
        "workerVersion": str(p["workerVersion"])[:20],
        "workerUid": worker_uid,
        "workerHandle": worker_handle[:32],
        "cifSha256": p["cifSha256"],
        "relaxedFormula": str(p["relaxedFormula"])[:60],
        "relaxedSpaceGroup": str(p["relaxedSpaceGroup"])[:24],
        "volumeChangePct": round(float(p["volumeChangePct"]), 1),
        "fmaxEvA": float(p["fmaxEvA"]),
        "hullDistMeV": round(float(p["hullDistMeV"]), 1),
        "nRefPhases": int(p["nRefPhases"]),
        "refSource": str(p["refSource"])[:120],
        "supercell": str(p["supercell"])[:40],
        "qMesh": str(p["qMesh"])[:40],
        "imagTolTHz": float(p["imagTolTHz"]),
        "minFreqTHz": round(float(p["minFreqTHz"]), 2),
        "runtimeS": int(p["runtimeS"]),
        "tc": "not computed in Stage 1",
    }
    if rules_v2 and p.get("hullConfidence"):
        out["hullConfidence"] = str(p["hullConfidence"]["summary"])[:200]
    if rules_v2:
        for k in ("pStable", "pMetastable"):
            if p.get(k) is not None:
                out[k] = round(float(p[k]), 3)
        if p.get("calibration"):
            out["calibration"] = str(p["calibration"])[:60]
        if p.get("softMode"):
            out["softMode"] = str(p["softMode"])[:120]
        for k in ("eHullZpeMeV", "eHull300KMeV"):
            if p.get(k) is not None:
                out[k] = round(float(p[k]), 1)
    return out


def ml_log(result: dict, handle: str, rules_v2: bool = False) -> str:
    p = result["provenance"]
    e, n = stored_numbers(result)
    status, stage = stage1_verdict(e, n)
    if rules_v2 and result.get("statusV3"):
        status, stage = result["statusV3"], result["stageV3"]
    lines = [
        f"Stage 1 ({LABEL}).",
        f"Run by {handle} with {p['model']} ({p['device']}), {p['runtimeS']} s.",
        f"Relaxed at 0 GPa: {p['relaxedFormula']} {p['relaxedSpaceGroup']}, volume change {p['volumeChangePct']:+.1f}%.",
        f"E_hull = {e} meV/atom vs {p['nRefPhases']} reference phases relaxed with the same model"
        f" ({'within' if e <= 50 else 'above'} the 50 meV limit).",
        f"Imaginary phonon branches = {n} (supercell {p['supercell']}, q-mesh {p['qMesh']},"
        f" tolerance {p['imagTolTHz']} THz; lowest {p['minFreqTHz']:.2f} THz).",
        "Tc: not computed in Stage 1.",
        f"Verdict: {stage}.",
    ]
    if rules_v2 and p.get("pStable") is not None:
        lines.insert(-2, f"Calibrated: P(DFT E_hull <= 50) = {p['pStable']:.2f}, P(within the metastable band) = "
                         f"{p.get('pMetastable', p['pStable']):.2f} ({p.get('calibration', '')}).")
    if rules_v2 and p.get("softMode"):
        lines.insert(-2, f"Soft modes: {p['softMode']}.")
    if rules_v2 and p.get("eHullZpeMeV") is not None:
        lines.insert(-2, f"Report only: E_hull with zero-point energy {p['eHullZpeMeV']}, at 300 K with H2 gas at 1 atm "
                         f"{p['eHull300KMeV']} meV/atom.")
    return "\n".join(lines)


# ================================================================ Stage 2: independent re-check
# A second worker (different uid) re-runs the screen with a DIFFERENT ML potential, different numerical
# settings and a deterministically perturbed start, and re-runs MACE cheaply to check that the Stage-1
# numbers can be reproduced at all (anti-cheating). Stage-1 fields are never touched.
#
# Agreement rule (also enforced by the proposed firestore.rules, stage2VerdictMatches()):
#   stage2Pass  = Stage-2 E_hull <= 50 meV/atom and 0 imaginary modes (the SAME thresholds as Stage 1)
#   reproOk     = MACE re-run on the stored CIF lands within REPRO_TOL_MEV of the submitted mlEHullMeV
#                 AND gives the same imaginary-mode count
#   'ml_verified' if stage2Pass and reproOk, else 'disputed'. The size of the disagreement
#   (deltaEHullMeV = E2 - E1, deltaImaginaryModes = n2 - n1) is always stored.
REPRO_TOL_MEV = 15.0
LEASABLE_FOR_STAGE2 = ("ml_stable",)   # plus 'in_work' with an expired lease and a Stage-1 result
STAGE2_STATUSES = ("ml_verified", "disputed")
STAGE2_TEXT = {"ml_verified": "Verified by two independent ML models (not DFT)",
               "disputed": "Disputed: the ML re-check did not agree"}

# Keys allowed in the mlStage2 map (must match the proposed firestore.rules validStage2()).
STAGE2_KEYS = [
    "label", "model", "modelVersion", "packages", "device", "workerVersion", "workerUid", "workerHandle",
    "cifSha256", "eHullMeV", "imaginaryModes", "hullDistMeV", "minFreqTHz", "nRefPhases", "refSource",
    "hullConfidence", "relaxedSpaceGroup", "volumeChangePct", "supercell", "qMesh", "imagTolTHz",
    "phononDispA", "perturbSeed", "perturbAmpA", "reproModel", "reproEHullMeV", "reproImaginaryModes",
    "reproOk", "deltaEHullMeV", "deltaImaginaryModes", "disputeReason", "runtimeS", "tc", "completedAt",
    "pStable", "calibration", "softMode",
]
STAGE2_REQUIRED = list(STAGE2_KEYS)   # every key is required (the rules check size() == 37)


def stage2_pass(e2: float, n2: int, p2: float | None = None) -> bool:
    """Without a probability: the old fixed rule (E_hull <= 50). With one: calibrated P >= 0.5, below the cap."""
    if p2 is None:
        return e2 <= E_HULL_LIMIT_MEV and n2 == 0
    from .calibration import P_CUT
    return p2 >= P_CUT and n2 == 0 and e2 <= STABLE_E_CAP_MEV


def reproduction_ok(e1: float, n1: int, e_repro: float | None, n_repro: int | None,
                    tol: float = REPRO_TOL_MEV) -> bool:
    """Anti-cheating check: can the Stage-1 numbers be reproduced with the Stage-1 model (MACE)?
    None (the re-run could not be done at all) counts as not reproduced."""
    if e_repro is None or n_repro is None:
        return False
    return abs(float(e_repro) - float(e1)) <= tol and int(n_repro) == int(n1)


def stage2_status(e2: float, n2: int, repro_ok: bool, p2: float | None = None) -> str:
    return "ml_verified" if (stage2_pass(e2, n2, p2) and repro_ok) else "disputed"


def dispute_reason(e1: float, n1: int, e2: float, n2: int, e_repro, n_repro, repro_ok: bool,
                   repro_error: str = "", p2: float | None = None) -> str:
    """Plain-language reason, '' when verified."""
    why = []
    if p2 is None and e2 > E_HULL_LIMIT_MEV:
        why.append(f"2nd model: {e2:.0f} meV/atom above hull (Stage 1: {e1:.0f})")
    elif p2 is not None and not stage2_pass(e2, 0, p2):
        why.append(f"2nd model: {e2:.0f} meV/atom above hull, P(stable)={p2:.2f} (Stage 1: {e1:.0f})")
    if n2 > 0:
        why.append(f"2nd model: {n2} imaginary phonon branches (Stage 1: {n1})")
    if not repro_ok:
        if e_repro is None:
            why.append(f"Stage 1 not reproducible ({repro_error or 'run failed'})")
        else:
            why.append(f"Stage 1 not reproduced ({float(e_repro):.0f} vs {float(e1):.0f} meV/atom, "
                       f"{int(n_repro)} vs {int(n1)} imag.)")
    return "; ".join(why)[:200]


def stage2_record(r2: dict, stage1_e: float, stage1_n: int, worker_uid: str, worker_handle: str) -> dict:
    """The mlStage2 map written to the database (everything trimmed to the rule limits).
    r2 is the result of stage2.run_stage2(). completedAt is added by the caller (server time)."""
    e2, n2 = stored_numbers({"eHullMeV": r2["eHullMeV"], "imaginaryModes": r2["imaginaryModes"]})
    rep = r2["repro"]
    if rep.get("eHullMeV") is None:
        er, nr = None, None
    else:
        er, nr = stored_numbers({"eHullMeV": rep["eHullMeV"], "imaginaryModes": rep["imaginaryModes"]})
    ok = reproduction_ok(stage1_e, stage1_n, er, nr)
    p = r2["provenance"]
    p2 = p.get("pStable")
    out = {
        "label": LABEL,
        "model": str(p["model"])[:80],
        "modelVersion": str(p["modelVersion"])[:80],
        "packages": str(p["packages"])[:300],
        "device": str(p["device"])[:60],
        "workerVersion": str(p["workerVersion"])[:20],
        "workerUid": worker_uid,
        "workerHandle": worker_handle[:32],
        "cifSha256": p["cifSha256"],
        "eHullMeV": e2,
        "imaginaryModes": n2,
        "hullDistMeV": round(float(p["hullDistMeV"]), 1),
        "minFreqTHz": round(float(p["minFreqTHz"]), 2),
        "nRefPhases": int(p["nRefPhases"]),
        "refSource": str(p["refSource"])[:120],
        "hullConfidence": str((p.get("hullConfidence") or {}).get("summary", ""))[:200],
        "relaxedSpaceGroup": str(p["relaxedSpaceGroup"])[:24],
        "volumeChangePct": round(float(p["volumeChangePct"]), 1),
        "supercell": str(p["supercell"])[:40],
        "qMesh": str(p["qMesh"])[:40],
        "imagTolTHz": float(p["imagTolTHz"]),
        "phononDispA": float(p["phononDispA"]),
        "perturbSeed": int(p["perturbSeed"]),
        "perturbAmpA": float(p["perturbAmpA"]),
        "reproModel": str(rep.get("model", ""))[:80],
        "reproEHullMeV": er,
        "reproImaginaryModes": nr,
        "reproOk": ok,
        "deltaEHullMeV": round(e2 - float(stage1_e), 1),
        "deltaImaginaryModes": int(n2 - int(stage1_n)),
        "disputeReason": dispute_reason(stage1_e, stage1_n, e2, n2, er, nr, ok, rep.get("error", ""), p2),
        "runtimeS": int(p["runtimeS"]),
        "tc": "not computed in Stage 2",
        "pStable": None if p2 is None else round(float(p2), 3),
        "calibration": str(p.get("calibration", ""))[:60],
        "softMode": str(p.get("softMode", ""))[:120],
    }
    return out


def ml2_log(rec: dict, status: str) -> str:
    lines = [
        f"Stage 2 ({LABEL}): re-check by {rec['workerHandle']} with a second ML model, {rec['model']}"
        + (f" (P(stable) = {rec['pStable']:.2f})." if rec.get("pStable") is not None else "."),
        f"E_hull = {rec['eHullMeV']} meV/atom (Stage 1: {rec['eHullMeV'] - rec['deltaEHullMeV']:.1f}; "
        f"difference {rec['deltaEHullMeV']:+.1f}); imaginary branches = {rec['imaginaryModes']} "
        f"(supercell {rec['supercell']}, start perturbed by up to {rec['perturbAmpA']} Å, seed {rec['perturbSeed']}).",
        (f"{rec['reproModel']} re-run reproduces Stage 1." if rec["reproOk"] else
         f"{rec['reproModel']} re-run does NOT reproduce Stage 1."),
        f"Verdict: {STAGE2_TEXT[status]}." + (f" Reason: {rec['disputeReason']}" if rec["disputeReason"] else ""),
    ]
    return "\n".join(lines)
