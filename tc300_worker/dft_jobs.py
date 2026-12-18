"""Stage 3 shared between volunteers: one database job per crystal phase.

A hydride needs about 8 DFT energies, and many phases (H2, the metals, MgH2...) are needed again and again. So the unit
of work is one phase, not one candidate:

1. A worker that looks at a candidate (no imaginary modes, 'ml_verified' or 'ml_uncertain') works out which phases
   matter and posts the missing ones as jobs (collection dftJobs). The geometry is stored in the job, so everyone
   computes exactly the same crystal.
2. Any worker leases a job, runs Quantum ESPRESSO and submits the energy. A job counts only when two different
   identities agree within AGREE_EV; if the first two disagree a third one decides, and without any agreement it fails.
3. When every needed energy is agreed, any worker writes the result ('dftStage3') on the candidate, once.

Known limits: identities are anonymous, so one person can hold two of them, and the first energy is public before the
second is computed. Agreement catches broken computers and bad settings, not a determined cheat. Every input is public:
anyone can repeat a job and the final hull.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time

from . import dft
from .db import DeskClient, LeaseTaken, _token, has_cif, lease_expired
from .firestore import SERVER_TIME, FirestoreError
from .model import cif_sha256

JOBS = "dftJobs"
AGREE_EV = 0.001              # per atom
MAX_CELL_CHARS = 4000
GEOMETRY_TOL_EV = 0.003       # a posted geometry must have the energy the ML model gives its own one
STAGE3_STATUSES = ("ml_verified", "ml_uncertain")


class Pending(Exception):
    """The hull cannot be closed yet: these phases wait for energies."""

    def __init__(self, formulas):
        super().__init__("waiting for DFT energies of " + ", ".join(formulas))
        self.formulas = formulas


def job_id(phase: str, formula: str, model: str, ecut: float, erho: float) -> str:
    return hashlib.sha256(f"{phase}|{formula}|{model}|{ecut:g}-{erho:g}|{dft.SETTINGS_ID}".encode()).hexdigest()[:32]


def pack(s) -> str:
    return json.dumps({"a": [[round(float(v), 8) for v in r] for r in s.lattice.matrix],
                       "s": [[x.specie.symbol, *(round(float(v), 8) for v in x.frac_coords)] for x in s]},
                      separators=(",", ":"))


def unpack(cell: str):
    from pymatgen.core import Lattice, Structure
    d = json.loads(cell)
    return Structure(Lattice(d["a"]), [x[0] for x in d["s"]], [x[1:] for x in d["s"]])


def check_job(doc: dict):
    """The crystal of a job posted by a stranger, or DftError: only a small, ordinary crystal reaches Quantum ESPRESSO."""
    try:
        s = unpack(doc["cell"])
        n, vol = len(s), s.volume / len(s)
        ok = (n == doc["natoms"] and n <= 30 and s.is_ordered and s.composition.reduced_formula == doc["formula"]
              and 2 < vol < 200 and all(1.5 < x < 60 for x in s.lattice.abc) and all(20 < x < 160 for x in s.lattice.angles)
              and (n == 1 or min(s.distance_matrix[i][j] for i in range(n) for j in range(i)) > 0.5)
              and 20 <= float(doc["ecut"]) <= 120 and 100 <= float(doc["erho"]) <= 1200)
    except Exception as e:  # noqa: BLE001  anything unreadable is refused
        raise dft.DftError(f"unreadable job: {type(e).__name__}") from e
    if not ok:
        raise dft.DftError("the job does not describe a small, ordinary crystal")
    return s


def result_uids(doc: dict) -> set:
    return {(doc.get(r) or {}).get("uid") for r in ("r1", "r2", "r3")} - {None}


def settle(doc: dict, e: float) -> tuple[str, str, float | None]:
    """(slot, new status, agreed energy) when energy e is added to the job."""
    if doc.get("r1") is None:
        return "r1", "open", None
    slot = "r2" if doc.get("r2") is None else "r3"
    for r in ("r1", "r2"):
        old = doc.get(r)
        if old is not None and abs(old["ePerAtom"] - e) <= AGREE_EV:
            return slot, "agreed", old["ePerAtom"]
    return slot, ("open" if slot == "r2" else "failed"), None


def eligible(doc: dict, uid: str | None, max_gb: float) -> bool:
    st = doc.get("status")
    return ((st == "open" or (st == "in_work" and lease_expired(doc))) and uid not in result_uids(doc)
            and float(doc.get("minGb") or 0) < max_gb and doc.get("settings") == dft.SETTINGS_ID)


class JobDesk:
    def __init__(self, desk: DeskClient):
        self.desk, self.fs, self.log = desk, desk.fs, desk.log

    # ---------------------------------------------------------------- energies for a candidate
    def energies(self, phases: list[dict], model: str, ecut: float, erho: float, same_crystal) -> list[dict]:
        """phases: [{'phase', 'formula', 'structure', 'ml'}]. Returns the agreed jobs in order; posts the missing
        ones and raises Pending. same_crystal(structure, ml energy) -> bool refuses a wrong geometry in a job."""
        jobs, waiting = [], []
        for p in phases:
            jid = job_id(p["phase"], p["formula"], model, ecut, erho)
            doc = self.fs.get(JOBS, jid)
            if doc is None:
                if self.fs.s.read_only:
                    waiting.append(p["formula"])
                    continue
                self.post(jid, p, ecut, erho)
                waiting.append(p["formula"])
                continue
            if doc["status"] == "failed":
                raise dft.DftError(f"volunteers' energies of {p['formula']} disagree")
            s = unpack(doc["cell"])
            if s.composition.reduced_formula != p["formula"] or not same_crystal(s, p["ml"]):
                raise dft.DftError(f"the posted crystal of {p['formula']} is not the one needed (job {jid})")
            if doc["status"] != "agreed":
                waiting.append(p["formula"])
                continue
            jobs.append({**doc, "id": jid})
        if waiting:
            raise Pending(waiting)
        return jobs

    def post(self, jid: str, p: dict, ecut: float, erho: float) -> None:
        cell = pack(p["structure"])
        if len(cell) > MAX_CELL_CHARS:
            raise dft.DftError(f"{p['formula']} is too large to share")
        try:
            self.fs.create(JOBS, jid, {
                "phase": p["phase"][:120], "formula": p["formula"][:60], "natoms": len(p["structure"]), "cell": cell,
                "ecut": float(ecut), "erho": float(erho), "settings": dft.SETTINGS_ID, "status": "open", "minGb": 0,
                "energy": None, "r1": None, "r2": None, "r3": None, "leasedBy": None, "leaseUid": None, "leaseId": None,
                "leasedAt": None, "createdBy": self.desk.uid, "createdAt": SERVER_TIME}, pace="j")
            time.sleep(1.1)                # the rules allow one new job a second
            self.log(f"  posted a DFT job: {p['formula']} ({len(p['structure'])} atoms)")
        except FirestoreError as e:
            if e.status != 409:            # 409: another worker posted it first
                raise

    # ---------------------------------------------------------------- doing jobs
    def open_jobs(self, max_gb: float) -> list[dict]:
        me = self.fs.s.uid
        start = secrets.token_hex(4)
        docs = (self.fs.find(JOBS, ["open"], lambda d: eligible(d, me, max_gb), start, page=30)
                + self.fs.find(JOBS, ["in_work"], lambda d: eligible(d, me, max_gb), start, page=10, max_pages=3))
        # jobs that already have one energy first: they finish a phase
        secrets.SystemRandom().shuffle(docs)       # equal ones in random order: a crowd spreads out
        return sorted(docs, key=lambda d: (-len(result_uids(d)), d["natoms"]))

    def lease(self, jid: str, max_gb: float) -> dict:
        tx = self.fs.begin_transaction()
        try:
            doc = self.fs.get(JOBS, jid, transaction=tx)
            if doc is None or not eligible(doc, self.desk.uid, max_gb):
                raise LeaseTaken("already taken")
            self.fs.commit([self.fs.write_update(JOBS, jid, {
                "status": "in_work", "leasedBy": self.desk.handle, "leaseUid": self.desk.uid, "leaseId": "ls_" + _token(10),
                "leasedAt": SERVER_TIME}, exists=True)], transaction=tx)
            return doc
        except FirestoreError as e:
            self.fs.rollback(tx)
            if e.aborted or e.permission_denied:
                raise LeaseTaken(str(e)) from e
            raise
        except LeaseTaken:
            self.fs.rollback(tx)
            raise

    def heartbeat(self, jid: str) -> None:
        self.fs.update(JOBS, jid, {"leasedAt": SERVER_TIME})

    def release(self, jid: str, min_gb: float | None = None) -> None:
        data: dict = {"status": "open", "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None}
        if min_gb:
            data["minGb"] = min_gb
        self.fs.update(JOBS, jid, data)

    def submit(self, jid: str, doc: dict, r: dict) -> str:
        slot, status, energy = settle(doc, r["ePerAtom"])
        self.fs.update(JOBS, jid, {
            slot: {"ePerAtom": r["ePerAtom"], "minutes": float(r["minutes"]), "peakMB": int(r["peakMB"]),
                   "qeVersion": str(r["qeVersion"])[:20], "kpoints": int(r["kpoints"] or 0), "uid": self.desk.uid,
                   "handle": self.desk.handle, "at": SERVER_TIME},
            "status": status, "energy": energy, "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None})
        return status

    # ---------------------------------------------------------------- candidates
    def open_candidates(self) -> list[dict]:
        def ok(d):
            return d.get("dftStage3") is None and has_cif(d) and d.get("mlImaginaryModes") == 0
        start = f"SC-{secrets.choice(['cla', 'hyd', 'kag', 'unc'])}-{_token(2)}"
        return sorted(self.fs.find("candidates", list(STAGE3_STATUSES), ok, start), key=lambda d: d["id"])

    def submit_candidate(self, unit_id: str, doc: dict, r: dict) -> dict:
        rec = {"label": r["label"], "status": r["status"], "eHullMeV": r["eHullMeV"], "hullDistMeV": r["hullDistMeV"],
               "mlEHullMeV": r["mlEHullMeV"], "breaksInto": " + ".join(r["breaksInto"])[:200], "nPhases": r["nPhases"],
               "jobs": r["jobs"], "settings": r["settings"], "cifSha256": cif_sha256(doc["cifData"]),
               "workerUid": self.desk.uid, "workerHandle": self.desk.handle, "workerVersion": r["workerVersion"],
               "completedAt": SERVER_TIME}
        self.fs.update("candidates", unit_id, {"dftStage3": rec})
        return rec
