"""tc300-worker command line."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

from . import __version__
from .config import Config
from .firestore import DEFAULT_API_KEY, DEFAULT_PROJECT, Endpoints, Firestore, FirestoreError, Session
from .model import LABEL, stored_numbers

HANDLE_RE = re.compile(r"^@[A-Za-z0-9_.-]{2,31}$")
BANNER = f"tc300-worker {__version__} · Stage 1: ML stability screen ({LABEL})"


# ---------------------------------------------------------------- connection
def connect(args, read_only: bool = False):
    cfg = Config(args.config)
    if args.emulator:
        ep = Endpoints.emulator(args.emulator, args.auth_emulator)
        prof_name = f"emulator:{args.project}"
    else:
        ep = Endpoints.live()
        prof_name = "live"
    prof = cfg.profile(prof_name)
    s = Session(ep, args.api_key, prof.get("uid"), prof.get("refreshToken"), read_only=read_only)
    fs = Firestore(s, args.project)
    if not read_only:
        new = not prof.get("refreshToken")
        try:
            s.token()
        except FirestoreError as e:
            if prof.get("refreshToken") and e.status in (400, 401, 403):
                print("Saved identity was refused; creating a new anonymous identity.")
                s.refresh_token = None
                s.sign_up_anonymous()
                new = True
            else:
                raise
        prof["uid"], prof["refreshToken"] = s.uid, s.refresh_token
        if not prof.get("handle"):
            prof["handle"] = "@worker_" + (s.uid or "anon")[:6].lower()
        cfg.save()
        if new:
            print(f"Created an anonymous identity {s.uid}, saved in {cfg.path}")
    handle = prof.get("handle") or "@worker_offline"
    return cfg, fs, handle


def _settings(args, log=print):
    from .pipeline import Settings
    st = Settings(device=args.device, log=log, model=getattr(args, "model", None) or Settings.model)
    if args.cache_dir:
        st.cache_dir = Path(args.cache_dir)
    return st


def _print_result(res: dict) -> None:
    e, n = stored_numbers(res)
    p = res["provenance"]
    print(f"\n=== Result ({LABEL}) ===")
    print(f"  E_hull           {e} meV/atom   (limit 50; signed distance {p['hullDistMeV']:+.1f})")
    print(f"  imaginary modes  {n}   (tolerance {p['imagTolTHz']} THz; lowest {p['minFreqTHz']:.2f} THz)")
    print("  Tc               not computed in Stage 1")
    print(f"  verdict          {res['stage']}  -> status '{res['status']}' (live rules: fixed 50 meV limit)")
    pr = res.get("probabilities") or {}
    if pr:
        print(f"  calibrated       P(DFT E_hull <= 50) = {pr['pStable']:.2f}; P(within the {pr['family']} band "
              f"<= {pr['metastableLimitMeV']:.0f}) = {pr['pMetastable']:.2f}  [{pr['calibration']}]")
        print(f"                   -> '{res['statusV3']}' ({res['stageV3']}) under the proposed rules")
    if p.get("softMode"):
        print(f"  soft modes       {p['softMode']}")
    if p.get("eHullZpeMeV") is not None:
        print(f"  report only      E_hull with ZPE {p['eHullZpeMeV']}, at 300 K / 1 atm H2 {p['eHull300KMeV']} meV/atom")
    print(f"  model            {p['model']}")
    print(f"  runtime          {p['runtimeS']} s on {p['device']}")


# ---------------------------------------------------------------- commands
def cmd_whoami(args):
    cfg, fs, handle = connect(args)
    print(f"uid {fs.s.uid}\nhandle {handle}\nidentity file {cfg.path}")


def cmd_handle(args):
    if not HANDLE_RE.match(args.handle):
        sys.exit("A handle is @ followed by 2-31 letters, digits, _ . or -")
    if re.search("openlab|tc300|admin|maintainer|moderator|official", args.handle, re.I):
        sys.exit("Names that sound like the project's own (openlab, tc300, admin, official...) are reserved. Pick another.")
    cfg, fs, _ = connect(args)
    prof = cfg.profile(f"emulator:{args.project}" if args.emulator else "live")
    prof["handle"] = args.handle
    cfg.save()
    try:
        if fs.get("contributors", fs.s.uid):
            fs.update("contributors", fs.s.uid, {"handle": args.handle})
    except FirestoreError as e:
        print(f"(leaderboard name not updated: {e})")
    print(f"Handle set to {args.handle}")


def cmd_list(args):
    from .db import DeskClient
    _, fs, handle = connect(args, read_only=True)
    desk = DeskClient(fs, handle, rules_v2=args.rules_v2)
    docs = desk.open_candidates(args.program)
    if not docs:
        print("No candidates are open for Stage 1 right now (open = has a CIF, no ML result yet, not leased).")
    for d in docs:
        print(f"{d['id']}  {d.get('formula', '?'):<16} {d.get('spaceGroup', ''):<10} {d.get('program', ''):<14} {d.get('status')}")


def cmd_compute(args):
    from .pipeline import Skip, run_stage1
    cif = Path(args.cif).read_text(encoding="utf-8")
    print(BANNER + "\n(offline: nothing is sent to the database)")
    try:
        res = run_stage1(cif, args.formula, _settings(args))
    except Skip as e:
        sys.exit(f"Skipped: {e}")
    _print_result(res)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
        print(f"  full record      {args.json}")


def _process(desk, doc, args, settings) -> bool | None:
    from .db import Heartbeat, LeaseTaken
    from .pipeline import Skip, run_stage1
    uid_ = doc["id"]
    formula = doc.get("formula") or "?"
    if args.dry_run:
        print(f"\n[dry run] {uid_} {formula}: computing without leasing or writing")
        try:
            _print_result(run_stage1(doc.get("cifData") or "", formula, settings))
        except Skip as e:
            print(f"  would skip: {e}")
        return
    try:
        lease_id, before = desk.lease(uid_)
    except LeaseTaken as e:
        print(f"  {uid_}: not leased ({e})")
        return False
    print(f"\nLeased {uid_} {formula} ({lease_id}) for 15 minutes; heartbeat every 4 minutes.")
    desk.feed(uid_, f"Worker leased {formula} for Stage 1 (ML stability screen).")
    with Heartbeat(desk, uid_) as hb:
        try:
            res = run_stage1(before.get("cifData") or "", formula, settings)
        except Skip as e:
            print(f"  skipped: {e}; releasing the lease")
            desk.release(uid_, before, skip_reason=str(e))
            desk.feed(uid_, f"Stage 1 skipped {formula}: {e}"[:300])
            return
        except KeyboardInterrupt:
            print("  interrupted; releasing the lease")
            desk.release(uid_, before)
            raise
        except Exception as e:  # noqa: BLE001  (bug or crash: give the lease back, no skip mark)
            traceback.print_exc()
            print(f"  error ({type(e).__name__}); releasing the lease")
            desk.release(uid_, before)
            return
    if hb.lost:
        print("  the lease was lost during the run; the result is NOT submitted")
        return
    _print_result(res)
    status = desk.submit_stage1(uid_, before, res)
    e, n = stored_numbers(res)
    if status == "refuted":
        desk.archive(uid_, formula, res["stage"],
                     f"{res['stage']}. ML ({res['provenance']['model']}, not DFT): E_hull = {e} meV/atom, "
                     f"{n} imaginary phonon branches. Stage 1, {LABEL}.")
        desk.feed(uid_, f"{formula}: {res['stage']} on Stage 1 (ML, not DFT); archived.")
    elif status == "ml_stable":
        desk.feed(uid_, f"{formula}: Stable (ML), E_hull {e} meV/atom, no imaginary modes. Tc not computed.")
    else:
        desk.feed(uid_, f"{formula}: {res['stageV3']} on Stage 1, E_hull {e} meV/atom. Tc not computed.")
    desk.award(30, 1, 0, doc.get("program") or "")
    print(f"Submitted {uid_}: status '{status}'.")


def cmd_run(args):
    from .db import DeskClient
    _, fs, handle = connect(args, read_only=args.dry_run)
    desk = DeskClient(fs, handle, rules_v2=args.rules_v2)
    settings = _settings(args)
    print(BANNER)
    print(f"as {handle} ({'dry run: read-only, nothing is written' if args.dry_run else fs.s.uid})")
    done = 0
    tried: set[str] = set()   # never retry the same candidate in one session (e.g. after a crash)
    docs: list[dict] = []
    while True:
        docs = docs or [d for d in desk.open_candidates(args.program) if d["id"] not in tried]
        if not docs:
            if args.once or args.dry_run:
                print("No open candidates with a structure file. Nothing to do.")
                return
            print(f"No open candidates; checking again in {args.poll} s (Ctrl+C to stop).")
            time.sleep(args.poll)
            continue
        doc = docs.pop(0)
        tried.add(doc["id"])
        if _process(desk, doc, args, settings) is False:
            continue                 # someone else was faster: the next one of the list
        docs = []                    # a result takes minutes: look at the list again
        done += 1
        if args.once or (args.max and done >= args.max) or args.dry_run:
            return


def cmd_propose(args):
    from .db import DeskClient
    from .pipeline import Skip, parse_cif
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    cif = Path(args.cif).read_text(encoding="utf-8").strip()
    try:
        s = parse_cif(cif)   # refuse files we cannot read ourselves
    except Skip as e:
        sys.exit(f"Not proposed: {e}")
    if len(cif) > 2000:
        compact = s.to(fmt="cif").strip()   # same structure: primitive cell written out in P1
        if len(compact) > 2000:
            sys.exit(f"Not proposed: the CIF has {len(cif)} characters (compact form {len(compact)}); "
                     "the database limit is 2000.")
        print(f"The CIF has {len(cif)} characters (limit 2000); storing the same structure as its "
              f"primitive cell in P1 ({len(compact)} characters). Symmetry is found again on analysis.")
        cif = compact
    formula = args.formula or s.composition.reduced_formula
    sg = SpacegroupAnalyzer(s, symprec=0.01).get_space_group_symbol()
    _, fs, handle = connect(args)
    desk = DeskClient(fs, handle, rules_v2=args.rules_v2)
    unit_id, lease_id = desk.propose(cif, args.program, formula, sg, args.rationale or "", lease_to_self=args.compute)
    print(f"Proposed {unit_id}: {formula} ({sg}) in {args.program}")
    desk.feed(unit_id, f"Proposed {formula} ({sg}) with a structure file (worker).")
    desk.award(10, 0, 1, args.program)
    if args.compute:
        before = fs.get("candidates", unit_id)
        args.dry_run = False
        _process_leased(desk, before, args)


def _process_leased(desk, before, args):
    """Run Stage 1 on a candidate we created already leased to ourselves."""
    from .db import Heartbeat
    from .pipeline import Skip, run_stage1
    uid_ = before["id"]
    with Heartbeat(desk, uid_):
        try:
            res = run_stage1(before["cifData"], before["formula"], _settings(args))
        except Skip as e:
            desk.release(uid_, before, skip_reason=str(e))
            print(f"skipped: {e}")
            return
    _print_result(res)
    status = desk.submit_stage1(uid_, before, res)
    e, n = stored_numbers(res)
    if status == "refuted":
        desk.archive(uid_, before["formula"], res["stage"],
                     f"{res['stage']}. ML ({res['provenance']['model']}, not DFT): E_hull = {e} meV/atom, "
                     f"{n} imaginary phonon branches.")
    desk.award(30, 1, 0, before.get("program") or "")
    desk.feed(uid_, f"{before['formula']}: {res['stage']} (Stage 1, ML, not DFT).")
    print(f"Submitted {uid_}: status '{status}'.")


# ---------------------------------------------------------------- Stage 2: independent re-check
BANNER2 = f"tc300-worker {__version__} · Stage 2: independent ML re-check ({LABEL})"


def _print_result2(r2: dict, stage1: dict) -> None:
    from .model import STAGE2_TEXT, dispute_reason
    p, rep = r2["provenance"], r2["repro"]
    e2, n2 = stored_numbers(r2)
    print(f"\n=== Stage 2 result ({LABEL}) ===")
    print(f"  model            {p['model']} (Stage 1 used {rep.get('model', '?')})")
    print(f"  E_hull           {e2} meV/atom   (Stage 1: {stage1['eHullMeV']}; difference {e2 - float(stage1['eHullMeV']):+.1f}); "
          f"P(stable) = {p.get('pStable')}")
    print(f"  imaginary modes  {n2}   (Stage 1: {stage1['imaginaryModes']}; supercell {p['supercell']}"
          f"{'' if p['supercellDiffers'] else ' (same as Stage 1: size cap)'}, lowest {p['minFreqTHz']:.2f} THz)")
    print(f"  perturbed start  seed {p['perturbSeed']}, up to {p['perturbAmpA']} Å per atom")
    print(f"  Stage-1 re-run   E_hull {rep.get('eHullMeV')}, imag {rep.get('imaginaryModes')} -> "
          f"{'reproduces Stage 1' if r2['reproOk'] else 'does NOT reproduce Stage 1'}")
    print(f"  hull confidence  {(p.get('hullConfidence') or {}).get('summary', '')}")
    print(f"  verdict          {STAGE2_TEXT[r2['status']]}  -> status '{r2['status']}'")
    why = dispute_reason(float(stage1["eHullMeV"]), int(stage1["imaginaryModes"]), e2, n2, rep.get("eHullMeV"),
                         rep.get("imaginaryModes"), r2["reproOk"], rep.get("error", ""), p.get("pStable"))
    if p.get("softMode"):
        print(f"  soft modes       {p['softMode']}")
    if why:
        print(f"  reason           {why}")
    print(f"  runtime          {p['runtimeS']} s on {p['device']}")


def cmd_stage2_compute(args):
    """Offline: Stage 1 numbers from the command line, or computed here with MACE first."""
    from .model import cif_sha256
    from .pipeline import Skip, run_stage1
    from .stage2 import run_stage2
    cif = Path(args.cif).read_text(encoding="utf-8")
    print(BANNER2 + "\n(offline: nothing is sent to the database)")
    st = _settings(args)
    repro_result = None
    if args.stage1_ehull is None:
        print("  no Stage-1 numbers given: computing Stage 1 here first…")
        try:
            r1 = run_stage1(cif, args.formula, st)
        except Skip as e:
            sys.exit(f"Skipped in Stage 1: {e}")
        e1, n1 = stored_numbers(r1)
        stage1 = {"eHullMeV": e1, "imaginaryModes": n1, "supercell": r1["provenance"]["supercell"],
                  "refSource": r1["provenance"]["refSource"], "model": r1["provenance"]["model"]}
        repro_result = {"model": r1["provenance"]["model"], "eHullMeV": e1, "imaginaryModes": n1,
                        "note": "computed here (offline), not a check of someone else's numbers"}
    else:
        stage1 = {"eHullMeV": args.stage1_ehull, "imaginaryModes": args.stage1_imag,
                  "refSource": "hull completion" if args.stage1_completed else "MP OPTIMADE",
                  "model": args.stage1_model}
    try:
        r2 = run_stage2(cif, args.formula, args.id or cif_sha256(cif), stage1, st, repro_result=repro_result)
    except Skip as e:
        sys.exit(f"Skipped in Stage 2: {e}")
    _print_result2(r2, stage1)
    if repro_result and r1["statusV3"] != "ml_stable":
        print(f"  NOTE             Stage 1 did not pass ({r1['statusV3']}), so on the board Stage 2 would never open; "
              "the Stage-2 verdict above is information only")
    if args.json:
        Path(args.json).write_text(json.dumps({"stage1": stage1, "stage2": r2}, indent=2, default=str))
        print(f"  full record      {args.json}")


def _process2(desk, doc, args, settings) -> bool | None:
    from .db import Heartbeat, LeaseTaken
    from .model import STAGE2_TEXT
    from .pipeline import Skip
    from .stage2 import run_stage2
    uid_ = doc["id"]
    formula = doc.get("formula") or "?"
    s1 = doc.get("mlStage1") or {}
    stage1 = {"eHullMeV": doc["mlEHullMeV"], "imaginaryModes": doc["mlImaginaryModes"],
              "supercell": s1.get("supercell"), "refSource": s1.get("refSource", ""), "model": s1.get("model")}
    if args.dry_run:
        print(f"\n[dry run] {uid_} {formula}: re-checking without leasing or writing")
        try:
            _print_result2(run_stage2(doc.get("cifData") or "", formula, uid_, stage1, settings), stage1)
        except Skip as e:
            print(f"  would skip: {e}")
        return
    try:
        lease_id, before = desk.lease(uid_, stage=2)
    except LeaseTaken as e:
        print(f"  {uid_}: not leased ({e})")
        return False
    print(f"\nLeased {uid_} {formula} ({lease_id}) for the Stage 2 re-check; heartbeat every 4 minutes.")
    desk.feed(uid_, f"Worker leased {formula} for Stage 2 (independent ML re-check).")
    with Heartbeat(desk, uid_) as hb:
        try:
            r2 = run_stage2(before.get("cifData") or "", formula, uid_, stage1, settings)
        except Skip as e:
            print(f"  skipped: {e}; giving it back as Stage-1 stable")
            desk.release_stage2(uid_, before, skip_reason=str(e))
            desk.feed(uid_, f"Stage 2 skipped {formula}: {e}"[:300])
            return
        except KeyboardInterrupt:
            print("  interrupted; releasing the lease")
            desk.release_stage2(uid_, before)
            raise
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            print(f"  error ({type(e).__name__}); releasing the lease")
            desk.release_stage2(uid_, before)
            return
    if hb.lost:
        print("  the lease was lost during the run; the result is NOT submitted")
        return
    _print_result2(r2, stage1)
    status, rec = desk.submit_stage2(uid_, before, r2)
    if status == "ml_verified":
        desk.feed(uid_, f"{formula}: {STAGE2_TEXT[status]}; {rec['model'][:40]} E_hull {rec['eHullMeV']} meV/atom. Tc not computed.")
    else:
        desk.feed(uid_, f"{formula}: {STAGE2_TEXT[status]} ({rec['disputeReason']})"[:300])
    desk.award(30, 1, 0, doc.get("program") or "")
    print(f"Submitted Stage 2 for {uid_}: status '{status}'.")


def cmd_stage2_run(args):
    from .db import DeskClient
    _, fs, handle = connect(args, read_only=args.dry_run)
    desk = DeskClient(fs, handle, rules_v2=args.rules_v2)
    settings = _settings(args)
    print(BANNER2)
    print(f"as {handle} ({'dry run: read-only, nothing is written' if args.dry_run else fs.s.uid})")
    done = 0
    tried: set[str] = set()
    docs: list[dict] = []
    while True:
        docs = docs or [d for d in desk.open_stage2(args.program) if d["id"] not in tried]
        if not docs:
            if args.once or args.dry_run:
                print("No Stage-1 passes waiting for an independent re-check (your own results are not offered to you).")
                return
            print(f"Nothing to re-check; checking again in {args.poll} s (Ctrl+C to stop).")
            time.sleep(args.poll)
            continue
        doc = docs.pop(0)
        tried.add(doc["id"])
        if _process2(desk, doc, args, settings) is False:
            continue                 # someone else was faster: the next one of the list
        docs = []                    # a result takes minutes: look at the list again
        done += 1
        if args.once or (args.max and done >= args.max) or args.dry_run:
            return


def cmd_stage2_list(args):
    from .db import DeskClient
    _, fs, handle = connect(args, read_only=True)
    docs = DeskClient(fs, handle, rules_v2=args.rules_v2).open_stage2(args.program)
    if not docs:
        print("No Stage-1 passes are waiting for Stage 2 right now.")
    for d in docs:
        print(f"{d['id']}  {d.get('formula', '?'):<16} {d.get('program', ''):<14} Stage 1 E_hull {d.get('mlEHullMeV')}")


def _dft_settings(args):
    from .dft import DftSettings
    return DftSettings(pw=args.pw, pseudo_dir=Path(args.pseudo_dir) if args.pseudo_dir else None, jobs=args.jobs,
                       max_gb=args.max_gb, max_minutes=args.max_minutes)


def cmd_stage3_setup(args):
    from . import dft
    st = _settings(args)
    target = Path(args.pseudo_dir) if args.pseudo_dir else Path(st.cache_dir) / "dft" / "pseudo"
    try:
        dft.setup_pseudos(target)
        print(f"  Quantum ESPRESSO: {dft.find_pw(args.pw)}")
    except dft.DftError as e:
        sys.exit(str(e))


def cmd_stage3_compute(args):
    from .pipeline import Skip
    from .stage3 import LABEL3, run_stage3
    cif = Path(args.cif).read_text(encoding="utf-8")
    try:
        r = run_stage3(cif, args.formula, _settings(args), _dft_settings(args), name=Path(args.cif).stem)
    except Skip as e:
        sys.exit(f"Cannot be checked here: {e}")
    print(f"\n=== Stage 3: {LABEL3} ===")
    print(f"  E_hull           {r['eHullMeV']} meV/atom (limit {r['limitMeV']:.0f}, method uncertainty about {r['bandMeV']:.0f}; "
          f"Orb v3 said {r['mlEHullMeV']})")
    print(f"  breaks into      {' + '.join(r['breaksInto'])}")
    print(f"  verdict          '{r['status']}'  ({r['nPhases']} phases, {r['coreMinutes']} core-minutes, up to {r['maxPeakMB']} MB)")
    print("  not checked      vibrations with DFT, superconductivity")
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=1), encoding="utf-8")


def _stage3_candidates(jd, args, settings, ds, tried) -> None:
    """Post the missing phases of open candidates; write the result of those whose energies are all agreed."""
    from .dft_jobs import Pending
    from .pipeline import Skip
    from .stage3 import run_stage3
    for doc in jd.open_candidates():
        uid_, formula = doc["id"], doc.get("formula") or "?"
        if uid_ in tried:
            continue
        try:
            r = run_stage3(doc["cifData"], formula, settings, ds, name=uid_, jobdesk=jd)
        except Pending as e:
            print(f"  {uid_} {formula}: {e}")
            continue
        except Skip as e:
            print(f"  {uid_} {formula}: not for Stage 3 ({e})")
            tried.add(uid_)
            continue
        except Exception as e:  # noqa: BLE001  (one bad candidate must not stop the worker)
            traceback.print_exc()
            print(f"  {uid_} {formula}: error ({type(e).__name__}), left out")
            tried.add(uid_)
            continue
        tried.add(uid_)
        try:
            rec = jd.submit_candidate(uid_, doc, r)
        except FirestoreError as e:
            print(f"  {uid_} {formula}: result not written ({e}); probably someone else was first")
            continue
        jd.desk.feed(uid_, f"{formula}: DFT energy check {rec['eHullMeV']} meV/atom above the hull ({rec['status']}). "
                           "No DFT vibrations; Tc not computed.")
        print(f"Stage 3 result for {uid_} {formula}: {rec['eHullMeV']} meV/atom, '{rec['status']}'")


def _stage3_job(jd, doc, args, settings, ds) -> bool | None:
    """Lease and compute one phase. False: failed here; None: someone else was faster."""
    from . import dft
    from .db import Heartbeat, LeaseTaken
    from .dft_jobs import check_job
    jid, what = doc["id"], doc["formula"]
    try:
        doc = jd.lease(jid, ds.max_gb)
    except LeaseTaken as e:
        print(f"  {what}: not leased ({e})")
        return None
    root = Path(settings.cache_dir) / "dft"
    pseudo = Path(ds.pseudo_dir or root / "pseudo").resolve()
    print(f"\nLeased {what} ({doc['natoms']} atoms); heartbeat every 4 minutes.")
    with Heartbeat(jd, jid) as hb:
        try:
            s, sssp = check_job(doc), dft.load_sssp(pseudo)
            els = {x.specie.symbol for x in s}
            dft.check_pseudos(sssp, pseudo, els)
            least = dft.cutoffs(sssp, els)
            if not (least[0] <= doc["ecut"] <= 120 and least[1] <= doc["erho"] <= 1200) or len(s) != doc["natoms"]:
                raise dft.DftError("the job is not consistent")
            r = dft.run_pw(s, doc["ecut"], doc["erho"], sssp, pseudo, dft.find_pw(ds.pw), root / "runs" / jid, ds)
        except dft.DftTooBig as e:
            print(f"  {what}: {e}; giving it back for a computer with more memory")
            jd.release(jid, min_gb=ds.max_gb)
            return False
        except BaseException as e:
            print(f"  {what}: {e}; giving it back")
            jd.release(jid)
            if not isinstance(e, Exception):
                raise
            return False
    if hb.lost:
        print("  the lease was lost during the run; the result is NOT submitted")
        return False
    status = jd.submit(jid, doc, r)
    jd.desk.award(15, 1, 0, "hydrides")
    print(f"  {what}: {r['ePerAtom']:.6f} eV/atom in {r['minutes']} min, {r['peakMB']} MB -> job '{status}'")
    return True


def cmd_stage3_run(args):
    from . import dft
    from .db import DeskClient
    from .dft_jobs import JobDesk
    _, fs, handle = connect(args)
    settings, ds = _settings(args), _dft_settings(args)
    try:
        dft.find_pw(ds.pw)
        dft.load_sssp(Path(ds.pseudo_dir or Path(settings.cache_dir) / "dft" / "pseudo"))
    except dft.DftError as e:
        sys.exit(str(e))
    jd = JobDesk(DeskClient(fs, handle, rules_v2=args.rules_v2))
    print(f"Stage 3 (DFT energies, experimental) as {handle}")
    done, tried, failed = 0, set(), set()
    while True:
        _stage3_candidates(jd, args, settings, ds, tried)
        jobs = [j for j in jd.open_jobs(ds.max_gb) if j["id"] not in failed]
        worked = False
        for j in jobs[:5]:          # then look at the candidates again
            ok = _stage3_job(jd, j, args, settings, ds)
            if ok:
                done, worked = done + 1, True
            elif ok is False:
                failed.add(j["id"])
            if args.max and done >= args.max:
                return
        if not jobs:
            if args.once:
                print("No DFT jobs for this computer right now.")
                return
            print(f"Nothing to do; checking again in {args.poll} s (Ctrl+C to stop).")
            time.sleep(args.poll)
        elif not worked:
            time.sleep(1)


def cmd_validate(args):
    from .validation import main as vmain
    vmain(_settings(args), args.out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="tc300-worker", description=BANNER)
    p.add_argument("--config", help="identity file (default: per-user config folder)")
    p.add_argument("--project", default=DEFAULT_PROJECT)
    p.add_argument("--api-key", default=DEFAULT_API_KEY)
    p.add_argument("--emulator", metavar="HOST:PORT", help="use a local Firestore emulator (testing)")
    p.add_argument("--auth-emulator", metavar="HOST:PORT", default="127.0.0.1:9099")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--cache-dir", help="where reference energies are cached")
    p.add_argument("--model", default=None, choices=["orb-v3", "mace-mpa-0", "mace-mp-0b3"],
                   help="Stage-1 ML model (default orb-v3; mace-mp-0b3 = the legacy model, reproduces old results)")
    p.add_argument("--rules-v2", action="store_true", default=os.environ.get("TC300_RULES_V2") == "1",
                   help="write the calibrated verdict (pStable, ml_uncertain...): needs the PROPOSED rules")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("whoami", help="show (or create) this worker's anonymous identity").set_defaults(fn=cmd_whoami)
    h = sub.add_parser("handle", help="set your public @handle")
    h.add_argument("handle")
    h.set_defaults(fn=cmd_handle)
    ls = sub.add_parser("list", help="list candidates open for Stage 1 (read-only)")
    ls.add_argument("--program")
    ls.set_defaults(fn=cmd_list)
    c = sub.add_parser("compute", help="run Stage 1 on a local CIF file (offline, no database)")
    c.add_argument("cif")
    c.add_argument("--formula")
    c.add_argument("--json", help="write the full record here")
    c.set_defaults(fn=cmd_compute)
    r = sub.add_parser("run", help="lease open candidates, compute, submit")
    r.add_argument("--once", action="store_true", help="do one candidate and stop")
    r.add_argument("--max", type=int, default=0, help="stop after this many candidates")
    r.add_argument("--program")
    r.add_argument("--poll", type=int, default=300, help="seconds between checks when idle")
    r.add_argument("--dry-run", action="store_true", help="read the board and compute, but write nothing")
    r.set_defaults(fn=cmd_run)
    pr = sub.add_parser("propose", help="propose a new candidate from a CIF file")
    pr.add_argument("cif")
    pr.add_argument("--program", required=True, choices=["hydrides", "clathrates", "unconventional", "kagome"])
    pr.add_argument("--formula")
    pr.add_argument("--rationale", default="")
    pr.add_argument("--compute", action="store_true", help="lease it to yourself and run Stage 1 right away")
    pr.set_defaults(fn=cmd_propose)
    v = sub.add_parser("validate", help="run the built-in validation set offline")
    v.add_argument("--out", default="validation-results.json")
    v.set_defaults(fn=cmd_validate)

    s2 = sub.add_parser("stage2", help="Stage 2: independent re-check of Stage-1 passes with a second ML model")
    s2sub = s2.add_subparsers(dest="cmd2", required=True)
    s2r = s2sub.add_parser("run", help="lease Stage-1 passes computed by OTHER workers, re-check, submit")
    s2r.add_argument("--once", action="store_true")
    s2r.add_argument("--max", type=int, default=0)
    s2r.add_argument("--program")
    s2r.add_argument("--poll", type=int, default=300)
    s2r.add_argument("--dry-run", action="store_true", help="read the board and compute, but write nothing")
    s2r.set_defaults(fn=cmd_stage2_run)
    s2c = s2sub.add_parser("compute", help="Stage 2 on a local CIF file (offline, no database)")
    s2c.add_argument("cif")
    s2c.add_argument("--formula")
    s2c.add_argument("--id", help="candidate id for the perturbation seed (default: the CIF's SHA-256)")
    s2c.add_argument("--stage1-ehull", type=float, help="submitted Stage-1 E_hull to check (default: compute it here)")
    s2c.add_argument("--stage1-imag", type=int, default=0)
    s2c.add_argument("--stage1-completed", action="store_true", help="Stage 1 used hull completion")
    s2c.add_argument("--stage1-model", default="orb-v3", help="model the Stage-1 numbers came from")
    s2c.add_argument("--json", help="write the full record here")
    s2c.set_defaults(fn=cmd_stage2_compute)
    s2l = s2sub.add_parser("list", help="Stage-1 passes waiting for Stage 2 (read-only)")
    s2l.add_argument("--program")
    s2l.set_defaults(fn=cmd_stage2_list)

    s3 = sub.add_parser("stage3", help="Stage 3 (experimental, offline): DFT energy check of a hydride with Quantum ESPRESSO")
    s3sub = s3.add_subparsers(dest="cmd3", required=True)
    s3s = s3sub.add_parser("setup", help="download the pseudopotentials (about 60 MB) and look for Quantum ESPRESSO")
    s3c = s3sub.add_parser("compute", help="Stage 3 on a local CIF file (offline, nothing is submitted)")
    s3c.add_argument("cif")
    s3c.add_argument("--formula")
    s3c.add_argument("--json", help="write the full record here")
    s3r = s3sub.add_parser("run", help="share the work: compute DFT energies of single phases for the project")
    s3r.add_argument("--once", action="store_true", help="stop when there is nothing left to do")
    s3r.add_argument("--max", type=int, default=0, help="stop after this many phases")
    s3r.add_argument("--poll", type=int, default=300)
    for q in (s3s, s3c, s3r):
        q.add_argument("--pw", help="path of pw.x (default: TC300_PW, then PATH)")
        q.add_argument("--pseudo-dir", help="folder of the SSSP 1.3.0 pseudopotentials")
    for q in (s3c, s3r):
        q.add_argument("--max-gb", type=float, default=4.0, help="memory limit of one calculation (default 4)")
        q.add_argument("--max-minutes", type=float, default=360.0, help="time limit of one calculation (default 360)")
    s3r.set_defaults(fn=cmd_stage3_run, jobs=1)
    s3c.add_argument("--jobs", type=int, default=1, help="calculations at once, one processor core each (default 1)")
    s3s.set_defaults(fn=cmd_stage3_setup)
    s3c.set_defaults(fn=cmd_stage3_compute)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        print("\nStopped. Any lease you held expires by itself within 15 minutes.")
    except FirestoreError as e:
        sys.exit(f"Database error: {e}")


if __name__ == "__main__":
    main()
