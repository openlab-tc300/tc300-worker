"""tc300-worker command line."""
from __future__ import annotations

import argparse
import json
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
    st = Settings(device=args.device, log=log)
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
    print(f"  verdict          {res['stage']}  -> status '{res['status']}'")
    print(f"  runtime          {p['runtimeS']} s on {p['device']}")


# ---------------------------------------------------------------- commands
def cmd_whoami(args):
    cfg, fs, handle = connect(args)
    print(f"uid {fs.s.uid}\nhandle {handle}\nidentity file {cfg.path}")


def cmd_handle(args):
    if not HANDLE_RE.match(args.handle):
        sys.exit("A handle is @ followed by 2-31 letters, digits, _ . or -")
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
    desk = DeskClient(fs, handle)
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


def _process(desk, doc, args, settings) -> None:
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
        return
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
                     f"{res['stage']}. ML (MACE-MP, not DFT): E_hull = {e} meV/atom, {n} imaginary phonon "
                     f"branches. Stage 1, {LABEL}.")
        desk.feed(uid_, f"{formula}: {res['stage']} on Stage 1 (ML, not DFT); archived.")
    else:
        desk.feed(uid_, f"{formula}: Stable (ML), E_hull {e} meV/atom, no imaginary modes. Tc not computed.")
    desk.award(30, 1, 0, doc.get("program") or "")
    print(f"Submitted {uid_}: status '{status}'.")


def cmd_run(args):
    from .db import DeskClient
    _, fs, handle = connect(args, read_only=args.dry_run)
    desk = DeskClient(fs, handle)
    settings = _settings(args)
    print(BANNER)
    print(f"as {handle} ({'dry run: read-only, nothing is written' if args.dry_run else fs.s.uid})")
    done = 0
    tried: set[str] = set()   # never retry the same candidate in one session (e.g. after a crash)
    while True:
        docs = [d for d in desk.open_candidates(args.program) if d["id"] not in tried]
        if not docs:
            if args.once or args.dry_run:
                print("No open candidates with a structure file. Nothing to do.")
                return
            print(f"No open candidates; checking again in {args.poll} s (Ctrl+C to stop).")
            time.sleep(args.poll)
            continue
        tried.add(docs[0]["id"])
        _process(desk, docs[0], args, settings)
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
    desk = DeskClient(fs, handle)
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
                     f"{res['stage']}. ML (MACE-MP, not DFT): E_hull = {e} meV/atom, {n} imaginary phonon branches.")
    desk.award(30, 1, 0, before.get("program") or "")
    desk.feed(uid_, f"{before['formula']}: {res['stage']} (Stage 1, ML, not DFT).")
    print(f"Submitted {uid_}: status '{status}'.")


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

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        print("\nStopped. Any lease you held expires by itself within 15 minutes.")
    except FirestoreError as e:
        sys.exit(f"Database error: {e}")


if __name__ == "__main__":
    main()
