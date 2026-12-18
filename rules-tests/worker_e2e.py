"""End-to-end test: the real tc300-worker CLI against the Firestore + Auth emulators.

Run inside:  firebase emulators:exec --only firestore,auth --project demo-tc300 "python worker_e2e.py"
(or with emulators already running on 127.0.0.1:8080 / 9099). Uses the GPU/CPU for two short
Stage-1 runs (MgB2, simple-cubic Mg). Never touches the live database.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tc300_worker import cli                                   # noqa: E402
from tc300_worker.db import DeskClient, LeaseTaken             # noqa: E402
from tc300_worker.firestore import (SERVER_TIME, Endpoints, Firestore, FirestoreError,  # noqa: E402
                                    Session)
from tc300_worker.model import LABEL, cif_sha256               # noqa: E402
from tc300_worker.validation import CASES, build_cif           # noqa: E402

PROJECT = "demo-tc300"
FS, AUTH = "127.0.0.1:8080", "127.0.0.1:9099"
RULES = Path(os.environ.get("RULES_PATH", HERE.parent.parent / "tc300-site" / "firestore.rules"))
TMP = Path(tempfile.mkdtemp(prefix="tc300e2e_"))
CFG_A, CFG_B = TMP / "a.json", TMP / "b.json"
CACHE = os.environ.get("TC300_CACHE")   # reuse a warm reference cache if given
V3 = "mlPStable" in RULES.read_text(encoding="utf-8")   # rules with the calibrated verdict: worker uses --rules-v2

passed, failed = 0, 0


def check(cond, what):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS {what}")
    else:
        failed += 1
        print(f"  FAIL {what}")


def run_cli(cfg, *argv):
    extra = (["--cache-dir", CACHE] if CACHE else []) + (["--rules-v2"] if V3 else [])
    cli.main(["--config", str(cfg), "--project", PROJECT, "--emulator", FS, "--auth-emulator", AUTH,
              "--api-key", "fake-key", *extra, *argv])


def client(cfg) -> tuple[Firestore, DeskClient]:
    c, fs, handle = cli.connect(type("A", (), {"config": cfg, "emulator": FS, "auth_emulator": AUTH,
                                               "project": PROJECT, "api_key": "fake-key"})())
    return fs, DeskClient(fs, handle, rules_v2=V3)


def main():
    # Load the site's rules into the emulator and start from an empty database.
    r = requests.put(f"http://{FS}/emulator/v1/projects/{PROJECT}:securityRules",
                     json={"rules": {"files": [{"name": "firestore.rules", "content": RULES.read_text(encoding='utf-8')}]}})
    r.raise_for_status()
    requests.delete(f"http://{FS}/emulator/v1/projects/{PROJECT}/databases/(default)/documents").raise_for_status()
    print(f"rules loaded from {RULES}")

    print("\n[1] identity: anonymous sign-up, saved, refreshed on the next start")
    run_cli(CFG_A, "whoami")
    fs_a, desk_a = client(CFG_A)
    fs_a.s.id_token = None
    fs_a.s.refresh()
    check(fs_a.s.uid and CFG_A.exists(), "uid kept in the identity file and refresh works")
    run_cli(CFG_A, "handle", "@e2e_alpha")
    fs_a, desk_a = client(CFG_A)
    check(desk_a.handle == "@e2e_alpha", "handle saved")

    print("\n[2] propose candidates")
    cif_mgb2 = build_cif(CASES[0])
    cif_scmg = build_cif(CASES[3])
    p = TMP / "MgB2.cif"
    p.write_text(cif_mgb2)
    run_cli(CFG_A, "propose", str(p), "--program", "clathrates", "--rationale", "e2e test")
    # The proposal above went through the real throttle (one candidate a minute). Switch it off for the rest of this test.
    requests.patch(f"http://{FS}/v1/projects/{PROJECT}/databases/(default)/documents/artifacts/tc300-lab/public/data/control/site",
                   json={"fields": {"throttleOff": {"booleanValue": True}}}, headers={"Authorization": "Bearer owner"}).raise_for_status()
    mgb2 = [d for d in fs_a.list("candidates") if d.get("formula") == "MgB2"]
    check(len(mgb2) == 1 and mgb2[0]["source"] == "worker" and mgb2[0]["eHullMeV"] is None,
          "worker proposal stored with source 'worker' and no guessed numbers")
    time.sleep(1.1)
    # A "browser" (Gemini) candidate with a broken CIF, created exactly as app.js would.
    bad_id = "SC-hyd-badcif01"
    gem = {"formula": "Mg2IrH6", "spaceGroup": "Fm-3m", "program": "hydrides", "status": "conjecture",
           "pressureGPa": 0, "eHullMeV": 12, "imaginaryModes": 0, "predictedTcK": 310, "lambdaEP": 2.0,
           "rationale": "AI guess", "cifData": "data_x\n_cell_length_a 7.0\n(not a real cif)", "refereeLog": "",
           "submittedBy": "@e2e_alpha", "ownerUid": fs_a.s.uid, "source": "gemini",
           "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None, "createdAt": SERVER_TIME}
    fs_a.create("candidates", bad_id, gem)
    time.sleep(1.1)
    # A Gemini candidate that passed AI screening ('checked'), with a real (made-up, unstable) structure.
    chk_id = "SC-kag-checked1"
    fs_a.create("candidates", chk_id, {**gem, "formula": "Mg", "program": "kagome", "cifData": cif_scmg,
                                       "status": "in_work", "leasedBy": "@e2e_alpha", "leaseUid": fs_a.s.uid,
                                       "leaseId": "ls_x", "leasedAt": SERVER_TIME})
    fs_a.update("candidates", chk_id, {"status": "checked", "eHullMeV": 12, "imaginaryModes": 0,
                                       "predictedTcK": 310, "lambdaEP": 2.0, "refereeLog": "AI-screened, unverified.",
                                       "leasedBy": None, "leaseUid": None, "leaseId": None, "leasedAt": None})
    check(fs_a.get("candidates", chk_id)["status"] == "checked", "browser-style AI screen stored as 'checked'")

    print("\n[3] list + dry run (read-only)")
    fs_b, desk_b = client(CFG_B)
    open_ids = [d["id"] for d in desk_b.open_candidates()]
    check(set(open_ids) == {mgb2[0]["id"], bad_id, chk_id}, f"three candidates open for Stage 1 ({len(open_ids)})")
    before = {d["id"]: d["_updateTime"] for d in fs_b.list("candidates")}
    run_cli(CFG_B, "run", "--dry-run")
    after = {d["id"]: d["_updateTime"] for d in fs_b.list("candidates")}
    check(before == after, "dry run wrote nothing")

    print("\n[4] lease contention, heartbeat, release")
    lease_id, doc = desk_a.lease(bad_id)
    try:
        desk_b.lease(bad_id)
        check(False, "second worker cannot steal a live lease")
    except LeaseTaken:
        check(True, "second worker cannot steal a live lease")
    desk_a.heartbeat(bad_id)
    check(True, "holder heartbeat accepted")
    try:
        desk_b.heartbeat(bad_id)
        check(False, "non-holder heartbeat refused")
    except FirestoreError as e:
        check(e.permission_denied, "non-holder heartbeat refused")
    fake = {"eHullMeV": 0.0, "imaginaryModes": 0, "provenance": {
        "model": "x", "modelVersion": "x", "packages": "x", "device": "x", "workerVersion": "0",
        "cifSha256": cif_sha256(doc["cifData"]), "relaxedFormula": "x", "relaxedSpaceGroup": "x",
        "volumeChangePct": 0, "fmaxEvA": 0.005, "hullDistMeV": 0, "nRefPhases": 1, "refSource": "x",
        "supercell": "1x1x1", "qMesh": "1x1x1", "imagTolTHz": 0.3, "minFreqTHz": 0, "runtimeS": 1}}
    try:
        desk_b.submit_stage1(bad_id, doc, fake)
        check(False, "non-holder ML submit refused")
    except FirestoreError as e:
        check(e.permission_denied, "non-holder ML submit refused")
    desk_a.release(bad_id, doc)
    check(fs_a.get("candidates", bad_id)["status"] == "conjecture", "holder release -> conjecture")

    print("\n[5] worker B runs Stage 1 on all three (oldest first)")
    for _ in range(3):
        run_cli(CFG_B, "run", "--once")
    d1 = fs_b.get("candidates", mgb2[0]["id"])
    st1 = d1.get("mlStage1") or {}
    check(d1["status"] == "ml_stable" and d1["mlImaginaryModes"] == 0 and d1["mlEHullMeV"] <= 50,
          f"MgB2 -> ml_stable (E_hull {d1.get('mlEHullMeV')}, imag {d1.get('mlImaginaryModes')})")
    check(st1.get("label") == LABEL and st1.get("cifSha256") == cif_sha256(d1["cifData"])
          and st1.get("workerUid") == fs_b.s.uid and st1.get("completedAt") is not None,
          "provenance: label, CIF hash, worker uid, server time")
    import json
    size = len(json.dumps(st1, default=str))
    check(size < 2000, f"provenance size {size} bytes (< 2 KB)")
    if V3:
        check(isinstance(d1.get("mlPStable"), float) and d1["mlPStable"] >= 0.5 and d1.get("mlPMetastable", 0) >= d1["mlPStable"]
              and st1.get("pStable") == d1["mlPStable"] and st1.get("calibration"),
              f"calibrated fields written (mlPStable {d1.get('mlPStable')}, {st1.get('calibration')})")
    check(d1["eHullMeV"] is None and d1["leaseUid"] is None, "AI fields untouched, lease cleared")
    d2 = fs_b.get("candidates", bad_id)
    check(d2["status"] == "conjecture" and (d2.get("mlSkip") or {}).get("reason"),
          f"broken CIF -> skipped and released (reason: {(d2.get('mlSkip') or {}).get('reason')})")
    check(bad_id not in [d["id"] for d in desk_b.open_candidates()], "skipped candidate not offered again for the same CIF")
    d3 = fs_b.get("candidates", chk_id)
    check(d3["status"] == "refuted" and d3["eHullMeV"] == 12 and d3["predictedTcK"] == 310,
          f"AI-'checked' Mg -> refuted by ML; AI guesses kept (ML E_hull {d3.get('mlEHullMeV')}, imag {d3.get('mlImaginaryModes')})")
    check("AI-screened, unverified." in d3["refereeLog"] and LABEL in d3["refereeLog"], "referee log keeps AI text and adds ML text")
    g = fs_b.get("graveyard", chk_id)
    check(g is not None and "ML" in g["stage"], f"graveyard entry: {g and g['stage']}")
    c = fs_b.get("contributors", fs_b.s.uid)
    check(c and c["points"] == 60 and c["unitsChecked"] == 2, f"points awarded ({c and c['points']})")
    feed = fs_b.list("feed")
    check(any("Stable (ML)" in f["note"] for f in feed), "feed posts written")

    print("\n[6] propose --compute (lease to self, compute, submit)")
    p2 = TMP / "scMg.cif"
    p2.write_text(cif_scmg)
    time.sleep(6)
    run_cli(CFG_A, "propose", str(p2), "--program", "kagome", "--compute")
    mine = [d for d in fs_a.list("candidates") if d.get("source") == "worker" and d.get("formula") == "Mg"]
    check(len(mine) == 1 and mine[0]["status"] == "refuted" and mine[0]["mlStage1"]["workerUid"] == fs_a.s.uid,
          "proposed + computed in one go -> refuted")

    print("\n[7] a CIF over the 2000-character limit is stored compactly (same structure, P1)")
    p3 = TMP / "H3S.cif"
    p3.write_text(build_cif(CASES[2]))
    run_cli(CFG_A, "propose", str(p3), "--program", "hydrides")
    h3s = [d for d in fs_a.list("candidates") if d.get("formula") == "H3S"]
    check(len(p3.read_text()) > 2000 and len(h3s) == 1 and len(h3s[0]["cifData"]) <= 2000
          and h3s[0]["spaceGroup"] == "Im-3m", f"long CIF compacted ({len(p3.read_text())} -> {h3s and len(h3s[0]['cifData'])} chars)")

    if "mlStage2" in RULES.read_text(encoding="utf-8"):
        stage2_flow(fs_a, desk_a, fs_b, desk_b, mgb2[0]["id"], cif_scmg)
    else:
        print("\n(rules have no Stage 2: Stage-2 flow skipped; set RULES_PATH=../proposed-rules/firestore.rules)")

    print(f"\n=== worker e2e: {passed} passed, {failed} failed ===")
    sys.exit(1 if failed else 0)


def stage2_flow(fs_a, desk_a, fs_b, desk_b, mgb2_id, cif_scmg):
    """Stage 1 by worker B -> Stage 2 by worker A (a different identity, a different ML model)."""
    import copy
    print("\n[8] Stage 2: independent re-check by a second identity")
    check(mgb2_id not in [d["id"] for d in desk_b.open_stage2()], "Stage-1 worker is not offered its own pass")
    try:
        desk_b.lease(mgb2_id, stage=2)
        check(False, "Stage-1 worker cannot lease its own pass for Stage 2")
    except LeaseTaken:
        check(True, "Stage-1 worker cannot lease its own pass for Stage 2")
    try:   # bypassing the client-side check: the rules refuse it too
        fs_b.update("candidates", mgb2_id, {"status": "in_work", "leasedBy": desk_b.handle, "leaseUid": fs_b.s.uid,
                                            "leaseId": "ls_self2", "leasedAt": SERVER_TIME})
        check(False, "rules refuse a Stage-2 lease by the Stage-1 worker")
    except FirestoreError as e:
        check(e.permission_denied, "rules refuse a Stage-2 lease by the Stage-1 worker")

    # A dishonest Stage-1 submission: worker B claims made-up simple-cubic Mg is stable (E_hull 0, no modes).
    time.sleep(6)
    cheat_id, _ = desk_b.propose(cif_scmg, "kagome", "Mg", "Pm-3m", "e2e: dishonest Stage 1", lease_to_self=True)
    cdoc = fs_b.get("candidates", cheat_id)
    fake = {"eHullMeV": 0.0, "imaginaryModes": 0, "provenance": {
        "model": "MACE-MP medium-0b3", "modelVersion": "x", "packages": "x", "device": "x", "workerVersion": "0",
        "cifSha256": cif_sha256(cdoc["cifData"]), "relaxedFormula": "Mg", "relaxedSpaceGroup": "Pm-3m",
        "volumeChangePct": 0, "fmaxEvA": 0.005, "hullDistMeV": 0, "nRefPhases": 2, "refSource": "MP OPTIMADE",
        "supercell": "4x4x4", "qMesh": "10x10x10", "imagTolTHz": 0.3, "minFreqTHz": 0, "runtimeS": 1}}
    check(desk_b.submit_stage1(cheat_id, cdoc, fake) == "ml_stable", "dishonest Stage 1 accepted by the rules (numbers match status)")

    open_a = [d["id"] for d in desk_a.open_stage2()]
    check(set(open_a) == {mgb2_id, cheat_id}, f"worker A is offered both Stage-1 passes ({len(open_a)})")
    before_docs = {i: fs_a.get("candidates", i) for i in (mgb2_id, cheat_id)}
    t0 = {d["id"]: d["_updateTime"] for d in fs_a.list("candidates")}
    run_cli(CFG_A, "stage2", "run", "--dry-run")
    check(t0 == {d["id"]: d["_updateTime"] for d in fs_a.list("candidates")}, "stage2 dry run wrote nothing")

    run_cli(CFG_A, "stage2", "run", "--max", "2")
    d1 = fs_a.get("candidates", mgb2_id)
    m1 = d1.get("mlStage2") or {}
    check(d1["status"] == "ml_verified" and m1.get("reproOk") is True and m1.get("eHullMeV", 99) <= 50
          and m1.get("imaginaryModes") == 0,
          f"MgB2 -> ml_verified (Orb E_hull {m1.get('eHullMeV')}, MACE re-run {m1.get('reproEHullMeV')})")
    check(m1.get("workerUid") == fs_a.s.uid != d1["mlStage1"]["workerUid"] and m1.get("label") == LABEL
          and m1.get("cifSha256") == cif_sha256(d1["cifData"]) and m1.get("completedAt") is not None,
          "Stage-2 provenance: other worker, label, CIF hash, server time")
    b1 = before_docs[mgb2_id]
    check(all(copy.deepcopy(b1[k]) == d1[k] for k in ("mlStage1", "mlEHullMeV", "mlImaginaryModes", "eHullMeV")),
          "Stage-1 and AI fields untouched by Stage 2")
    import json
    check(len(json.dumps(m1, default=str)) < 2000, f"mlStage2 size {len(json.dumps(m1, default=str))} bytes (< 2 KB)")
    d2 = fs_a.get("candidates", cheat_id)
    m2 = d2.get("mlStage2") or {}
    check(d2["status"] == "disputed" and m2.get("reproOk") is False and d2["mlEHullMeV"] == 0,
          f"dishonest Stage 1 -> disputed (Orb E_hull {m2.get('eHullMeV')}, MACE re-run {m2.get('reproEHullMeV')}; "
          f"reason: {m2.get('disputeReason')})")
    check("Stage 2" in d1["refereeLog"] and "Stage 1" in d1["refereeLog"], "referee log keeps Stage 1 and adds Stage 2")
    check(desk_a.open_stage2() == [], "re-checked candidates are not offered again")
    try:
        fs_a.update("candidates", mgb2_id, {"status": "in_work", "leasedBy": desk_a.handle, "leaseUid": fs_a.s.uid,
                                            "leaseId": "ls_again", "leasedAt": SERVER_TIME})
        check(False, "a verified candidate cannot be leased again")
    except FirestoreError as e:
        check(e.permission_denied, "a verified candidate cannot be leased again")


if __name__ == "__main__":
    main()
