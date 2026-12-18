"""Crowd rehearsal: many volunteers start at the same moment on the local emulator (no physics, real lease code).
Counts documents read and lost races until everyone has a candidate. Emulator speed is NOT production speed.
    firebase emulators:exec --only firestore,auth --project demo-tc300 "python crowd.py 100"
"""
import datetime as dt
import hashlib
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tc300_worker import dft, dft_jobs                                                  # noqa: E402
from tc300_worker.db import DeskClient, LeaseTaken                                   # noqa: E402
from tc300_worker.firestore import DATA_PATH, SERVER_TIME, Endpoints, Firestore, Session, encode  # noqa: E402
from tc300_worker.model import cif_sha256                                            # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
FS, AUTH = os.environ["FIRESTORE_EMULATOR_HOST"], os.environ["FIREBASE_AUTH_EMULATOR_HOST"]
ROOT = f"http://{FS}/v1/projects/demo-tc300/databases/(default)/documents/{DATA_PATH}"
C, LOCK = Counter(), threading.Lock()


def count(**kw):
    with LOCK:
        C.update(kw)


class Counting(Firestore):
    def run_query(self, *a, **k):
        r = super().run_query(*a, **k); count(reads=max(1, len(r)), queries=1); return r

    def get(self, *a, **k):
        count(reads=1); return super().get(*a, **k)


def admin(path, doc):
    requests.patch(f"{ROOT}/{path}", json={"fields": {k: encode(v) for k, v in doc.items()}},
                   headers={"Authorization": "Bearer owner"}, timeout=60).raise_for_status()


def volunteer():
    s = Session(Endpoints.emulator(FS, AUTH), "fake-key"); s.sign_up_anonymous()
    return DeskClient(Counting(s, "demo-tc300"), "@crowd", log=lambda *_: None)


def race(name, people, find, lease):
    C.clear(); held, errors, why, gate = [], Counter(), Counter(), threading.Barrier(len(people))

    def go(p):
        tried, docs = set(), []; gate.wait()
        for _ in range(400):
            try:
                docs = docs or [d for d in find(p) if d["id"] not in tried]
                if not docs:
                    count(empty=1); return
                i = docs.pop(0)["id"]
                tried.add(i); lease(p, i); held.append(i); return
            except LeaseTaken as e:
                count(lost=1); why[str(e)[:150]] += 1
            except Exception as e:  # noqa: BLE001
                errors[f"{type(e).__name__}: {e}"[:110]] += 1; return
    t0 = time.time(); ts = [threading.Thread(target=go, args=(p,)) for p in people]
    [t.start() for t in ts]; [t.join() for t in ts]
    dup = len(held) - len(set(held))
    print(f"{name}: {len(people)} volunteers, {len(held)} got work, {C['empty']} told 'nothing to do', {dup} double leases, "
          f"{C['lost']} lost races, {C['reads']} documents read ({C['reads'] / len(people):.0f} each), {time.time() - t0:.0f} s; errors {dict(errors)}; races: {why.most_common(3)}", flush=True)
    return len(held) >= 0.95 * len(people) and not dup and not errors   # the rest ask again after 5 minutes


CIF = "data_x\n_cell_length_a 3\n" + "x" * 800
for i in range(int(1.2 * N) + 60):          # the first 60 were already skipped as unreadable: they stay in the list for ever
    d = {"formula": "MgB2", "spaceGroup": "P1", "program": "clathrates", "status": "conjecture", "cifData": CIF, "mlStage1": None,
         "createdAt": SERVER_TIME, "leasedAt": None, "leaseUid": None}
    if i < 60:
        d["mlSkip"] = {"reason": "x", "cifSha256": cif_sha256(CIF)}
    d.pop("createdAt"); admin(f"candidates/SC-{'cla' if i < 60 else ('cla', 'hyd', 'kag', 'unc')[i % 4]}-{hashlib.sha256(str(i).encode()).hexdigest()[:8]}", d)
people = [volunteer() for _ in range(N)]
ok = race("Stage 1", people, lambda p: p.open_candidates(), lambda p, i: p.lease(i))
cell = '{"a":[[3,0,0],[0,3,0],[0,0,3]],"s":[["Mg",0,0,0]]}'
for i in range(int(1.2 * N) + 120):
    d = {"formula": "Mg", "natoms": 1, "cell": cell, "settings": dft.SETTINGS_ID, "ecut": 60, "erho": 480, "status": "in_work" if i < 120 else "open", "minGb": None,
         "r1": None, "r2": None, "r3": None, "energy": None, "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None}
    if i < 120:
        d.update(leaseUid="other", leasedAt=dt.datetime.now(dt.timezone.utc))
    admin(f"dftJobs/{'0' * 8 if i < 120 else ''}{hashlib.sha256(str(i).encode()).hexdigest()[:24 if i < 120 else 32]}", d)
ok &= race("Stage 3", [dft_jobs.JobDesk(p) for p in people], lambda p: p.open_jobs(64), lambda p, i: p.lease(i, 64))
print("CROWD", "OK" if ok else "PROBLEM"); sys.exit(0 if ok else 1)
