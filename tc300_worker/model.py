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
"""
from __future__ import annotations

import hashlib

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


def provenance(result: dict, worker_uid: str, worker_handle: str) -> dict:
    """Compact provenance map (< ~1.2 KB). Values are trimmed to the rule limits."""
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
    return out


def ml_log(result: dict, handle: str) -> str:
    p = result["provenance"]
    e, n = stored_numbers(result)
    status, stage = stage1_verdict(e, n)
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
    return "\n".join(lines)
