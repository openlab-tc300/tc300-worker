"""Everything the worker writes, each matched by a branch in firestore.rules."""
from __future__ import annotations

import datetime as dt
import secrets
import string
import threading
import time

from .firestore import SERVER_TIME, Firestore, FirestoreError, Increment, random_id
from .model import (E_HULL_LIMIT_MEV, LEASABLE_FOR_STAGE1, LEASABLE_FOR_STAGE2, ai_numbers_pass, cif_sha256,
                    ml2_log, ml_log, provenance, stage1_verdict, stage2_record, stored_numbers)

LEASE_S = 15 * 60
HEARTBEAT_S = 4 * 60
PROGRAM_PREFIX = {"hydrides": "hyd", "clathrates": "cla", "unconventional": "unc", "kagome": "kag"}


def _token(n: int) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(n))


class LeaseTaken(Exception):
    pass


def lease_expired(doc: dict, now: dt.datetime | None = None) -> bool:
    at = doc.get("leasedAt")
    if not isinstance(at, dt.datetime):
        return True
    now = now or dt.datetime.now(dt.timezone.utc)
    return now > at + dt.timedelta(seconds=LEASE_S + 30)   # 30 s margin for clock skew


def has_cif(doc: dict) -> bool:
    return "_cell_length_a" in (doc.get("cifData") or "")


def stage1_eligible(doc: dict) -> bool:
    """Open for Stage 1: no Stage-1 result yet, has a CIF, not already skipped for this exact CIF."""
    if doc.get("mlStage1") is not None:
        return False
    st = doc.get("status")
    if not (st in LEASABLE_FOR_STAGE1 or (st == "in_work" and lease_expired(doc))):
        return False
    if not has_cif(doc):
        return False
    skip = doc.get("mlSkip") or {}
    return skip.get("cifSha256") != cif_sha256(doc.get("cifData") or "")


def stage1_passed(doc: dict) -> bool:
    """Has a Stage-1 result whose numbers pass (what Stage 2 re-checks). With a calibrated probability
    (mlPStable, proposed rules) the pass is pStable >= 0.5; older results use E_hull <= 50."""
    try:
        if not isinstance(doc.get("mlStage1"), dict) or int(doc.get("mlImaginaryModes")) != 0:
            return False
        if isinstance(doc.get("mlPStable"), (int, float)):
            from .calibration import P_CUT
            return float(doc["mlPStable"]) >= P_CUT
        return float(doc.get("mlEHullMeV")) <= E_HULL_LIMIT_MEV
    except (TypeError, ValueError):
        return False


def stage2_eligible(doc: dict, my_uid: str | None) -> bool:
    """Open for Stage 2: Stage 1 passed, no Stage-2 result yet, not leased (or lease expired), has a CIF,
    not skipped by Stage 2 for this exact CIF, and the Stage-1 worker is someone else."""
    if doc.get("mlStage2") is not None or not stage1_passed(doc):
        return False
    st = doc.get("status")
    if not (st in LEASABLE_FOR_STAGE2 or (st == "in_work" and lease_expired(doc))):
        return False
    if not has_cif(doc):
        return False
    if my_uid is not None and (doc.get("mlStage1") or {}).get("workerUid") == my_uid:
        return False
    skip = doc.get("mlStage2Skip") or {}
    return skip.get("cifSha256") != cif_sha256(doc.get("cifData") or "")


class DeskClient:
    def __init__(self, fs: Firestore, handle: str, log=print, rules_v2: bool = False):
        self.fs = fs
        self.handle = handle
        self.log = log
        self.rules_v2 = rules_v2   # True: write the calibrated verdict and fields of the proposed rules
        self._last_award = 0.0

    @property
    def uid(self) -> str:
        return self.fs.s.uid  # type: ignore[return-value]

    # -------------------------------------------------------------- reads
    def _look(self, statuses, accept, program: str | None) -> list[dict]:
        """Some open candidates, from a random place in the list; plus leases that ran out."""
        def ok(d):
            return accept(d) and (not program or d.get("program") == program)
        start = f"SC-{PROGRAM_PREFIX.get(program or '') or secrets.choice(list(PROGRAM_PREFIX.values()))}-{_token(2)}"
        return (self.fs.find("candidates", list(statuses), ok, start)
                + self.fs.find("candidates", ["in_work"], ok, start, page=10, max_pages=3))

    def open_candidates(self, program: str | None = None) -> list[dict]:
        out = self._look(LEASABLE_FOR_STAGE1, stage1_eligible, program)
        far = dt.datetime(2100, 1, 1, tzinfo=dt.timezone.utc)
        out.sort(key=lambda d: d.get("createdAt") if isinstance(d.get("createdAt"), dt.datetime) else far)
        return self._spread(out)

    def open_stage2(self, program: str | None = None) -> list[dict]:
        """Stage-1 passes another worker computed, not yet re-checked (oldest Stage-1 result first)."""
        me = self.fs.s.uid
        out = self._look(LEASABLE_FOR_STAGE2, lambda d: stage2_eligible(d, me), program)
        far = dt.datetime(2100, 1, 1, tzinfo=dt.timezone.utc)

        def when(d):
            t = (d.get("mlStage1") or {}).get("completedAt")
            return t if isinstance(t, dt.datetime) else far
        out.sort(key=when)
        return self._spread(out)

    @staticmethod
    def _spread(docs: list[dict]) -> list[dict]:
        """Oldest first in a short queue; a long one in random order, so a crowd does not fight over the same one."""
        return docs if len(docs) < 10 else secrets.SystemRandom().sample(docs, len(docs))

    # -------------------------------------------------------------- lease / heartbeat / release
    def lease(self, unit_id: str, stage: int = 1) -> tuple[str, dict]:
        """Transaction: take the lease only if the candidate is still open (no stealing).
        stage=2: a Stage-1 pass for the independent re-check (see stage2_eligible)."""
        tx = self.fs.begin_transaction()
        try:
            doc = self.fs.get("candidates", unit_id, transaction=tx)
            if doc is None:
                raise LeaseTaken("candidate no longer exists")
            ok = stage1_eligible(doc) if stage == 1 else stage2_eligible(doc, self.uid)
            if not ok:
                raise LeaseTaken("already leased or screened" if stage == 1 else
                                 "not open for Stage 2 (leased, already re-checked, or your own Stage-1 result)")
            lease_id = "ls_" + _token(10)
            w = self.fs.write_update("candidates", unit_id, {
                "status": "in_work", "leasedBy": self.handle, "leaseUid": self.uid,
                "leaseId": lease_id, "leasedAt": SERVER_TIME}, exists=True)
            self.fs.commit([w], transaction=tx)
            return lease_id, doc
        except FirestoreError as e:
            self.fs.rollback(tx)
            if e.aborted or e.permission_denied:
                raise LeaseTaken(str(e)) from e
            raise
        except LeaseTaken:
            self.fs.rollback(tx)
            raise

    def heartbeat(self, unit_id: str) -> None:
        self.fs.update("candidates", unit_id, {"leasedAt": SERVER_TIME})

    def release(self, unit_id: str, before: dict, skip_reason: str | None = None) -> None:
        status = "checked" if before.get("status") == "checked" and ai_numbers_pass(before) else "conjecture"
        data: dict = {"status": status, "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None}
        if skip_reason:
            data["mlSkip"] = {"reason": skip_reason[:200], "cifSha256": cif_sha256(before.get("cifData") or ""),
                              "workerUid": self.uid, "at": SERVER_TIME}
        self.fs.update("candidates", unit_id, data)

    def release_stage2(self, unit_id: str, before: dict, skip_reason: str | None = None) -> None:
        """Give a Stage-2 lease back: the candidate returns to 'ml_stable' (Stage 1 is untouched)."""
        data: dict = {"status": "ml_stable", "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None}
        if skip_reason:
            data["mlStage2Skip"] = {"reason": skip_reason[:200], "cifSha256": cif_sha256(before.get("cifData") or ""),
                                    "workerUid": self.uid, "at": SERVER_TIME}
        self.fs.update("candidates", unit_id, data)

    def submit_stage2(self, unit_id: str, before: dict, r2: dict) -> tuple[str, dict]:
        """Write mlStage2 + status ('ml_verified' or 'disputed'); never touches the Stage-1 fields."""
        from .model import stage2_status
        e1, n1 = float(before["mlEHullMeV"]), int(before["mlImaginaryModes"])
        rec = stage2_record(r2, e1, n1, self.uid, self.handle)
        status = stage2_status(rec["eHullMeV"], rec["imaginaryModes"], rec["reproOk"], rec.get("pStable"))
        rec["completedAt"] = SERVER_TIME
        old_log = (before.get("refereeLog") or "").strip()
        new_log = ml2_log(rec, status)
        log = (old_log + "\n---\n" + new_log) if old_log else new_log
        if len(log) > 2000:
            keep = 2000 - len(new_log) - 6
            log = (old_log[:max(0, keep)] + "…\n---\n" + new_log)[-2000:]
        self.fs.update("candidates", unit_id, {
            "status": status, "mlStage2": rec, "refereeLog": log,
            "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None})
        return status, rec

    # -------------------------------------------------------------- results
    def submit_stage1(self, unit_id: str, before: dict, result: dict) -> str:
        e, n = stored_numbers(result)
        status, stage = stage1_verdict(e, n)
        v2 = self.rules_v2 and result.get("statusV3") is not None
        extra = {}
        if v2:
            status = result["statusV3"]
            extra = {"mlPStable": round(float(result["probabilities"]["pStable"]), 3),
                     "mlPMetastable": round(float(result["probabilities"]["pMetastable"]), 3)}
        prov = provenance(result, self.uid, self.handle, rules_v2=v2)
        prov["completedAt"] = SERVER_TIME
        old_log = (before.get("refereeLog") or "").strip()
        new_log = ml_log(result, self.handle, rules_v2=v2)
        log = (old_log + "\n---\n" + new_log) if old_log else new_log
        if len(log) > 2000:   # keep the ML part whole; trim the older text
            keep = 2000 - len(new_log) - 6
            log = (old_log[:max(0, keep)] + "…\n---\n" + new_log)[-2000:]
        self.fs.update("candidates", unit_id, {
            "status": status, "mlEHullMeV": e, "mlImaginaryModes": n, "mlStage1": prov, **extra,
            "refereeLog": log,
            "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None})
        return status

    def archive(self, unit_id: str, formula: str, stage: str, summary: str) -> None:
        try:
            self.fs.create("graveyard", unit_id, {
                "unitId": unit_id, "formula": formula[:60], "stage": stage[:40], "summary": summary[:600],
                "ownerUid": self.uid, "createdAt": SERVER_TIME})
        except FirestoreError as e:
            self.log(f"  graveyard entry skipped ({e})")

    def award(self, points: int, checked: int, proposed: int, program: str) -> None:
        wait = self._last_award + 6 - time.time()
        if wait > 0:
            time.sleep(wait)
        data = {"handle": self.handle, "points": Increment(points), "unitsChecked": Increment(checked),
                "unitsSubmitted": Increment(proposed), "primaryProgram": (program or "")[:32],
                "lastAwardAt": SERVER_TIME}
        for attempt in range(2):
            try:
                self.fs.merge("contributors", self.uid, data)
                self._last_award = time.time()
                return
            except FirestoreError as e:
                # The rules allow one award per 5 s per contributor (maybe from another run): wait, retry once.
                if e.permission_denied and attempt == 0:
                    time.sleep(6)
                    continue
                self.log(f"  points not awarded ({e})")
                return

    def feed(self, unit_id: str, note: str) -> None:
        try:
            self.fs.create("feed", random_id(), {"route": self.handle[:40], "unitId": unit_id,
                                                 "note": note[:300], "uid": self.uid, "createdAt": SERVER_TIME}, pace="f")
        except FirestoreError as e:
            self.log(f"  feed post skipped ({e})")

    # -------------------------------------------------------------- proposing
    def propose(self, cif: str, program: str, formula: str, space_group: str, rationale: str,
                lease_to_self: bool = False) -> tuple[str, str | None]:
        if program not in PROGRAM_PREFIX:
            raise ValueError(f"program must be one of {list(PROGRAM_PREFIX)}")
        if len(cif) > 2000:
            raise ValueError(f"CIF is {len(cif)} characters; the database limit is 2000")
        lease_id = "ls_" + _token(10) if lease_to_self else None
        for _ in range(3):
            unit_id = f"SC-{PROGRAM_PREFIX[program]}-{_token(8)}"
            data = {
                "formula": formula[:60], "spaceGroup": space_group[:24], "program": program,
                "status": "in_work" if lease_to_self else "conjecture", "pressureGPa": 0,
                "eHullMeV": None, "imaginaryModes": None, "predictedTcK": None, "lambdaEP": None,
                "rationale": rationale[:600], "cifData": cif, "refereeLog": "",
                "submittedBy": self.handle, "ownerUid": self.uid, "source": "worker",
                "leasedBy": self.handle if lease_to_self else None,
                "leaseUid": self.uid if lease_to_self else None,
                "leaseId": lease_id, "leasedAt": SERVER_TIME if lease_to_self else None,
                "createdAt": SERVER_TIME,
            }
            try:
                self.fs.create("candidates", unit_id, data, pace="c")
                return unit_id, lease_id
            except FirestoreError as e:
                if e.permission_denied:
                    raise FirestoreError(403, "the database refused it: one new candidate a minute is allowed; if you "
                                              "waited, submissions may be paused", e.body) from e
                if e.status != 409:   # 409 = id already exists: try another id
                    raise
        raise RuntimeError("could not find a free candidate id")


class Heartbeat:
    """Extends the lease every 4 minutes while a computation runs."""

    def __init__(self, desk: DeskClient, unit_id: str):
        self.desk, self.unit_id = desk, unit_id
        self.stop_evt = threading.Event()
        self.lost = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_evt.wait(HEARTBEAT_S):
            try:
                self.desk.heartbeat(self.unit_id)
            except FirestoreError as e:
                self.desk.log(f"  heartbeat failed ({e}); the lease may be lost")
                if e.permission_denied:
                    self.lost = True
                    return

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop_evt.set()
        self.t.join(timeout=5)
