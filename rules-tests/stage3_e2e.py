"""End-to-end test of shared Stage 3: two volunteers, the real CLI and the real Quantum ESPRESSO, on ZrH3 (known
answer: 115 meV/atom above the hull). Needs TC300_PW and `tc300-worker stage3 setup`; about 5 minutes. Run inside:
    firebase emulators:exec --only firestore,auth --project demo-tc300 "python stage3_e2e.py"      (RULES_PATH = rules file)
Never touches the live database."""
import os
import sys
import tempfile
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tc300_worker import cli  # noqa: E402
from tc300_worker.firestore import DATA_PATH, encode  # noqa: E402
from tc300_worker.pipeline import Settings  # noqa: E402
from tc300_worker.references import fetch_chemsys, to_structure  # noqa: E402

PROJECT, FS, AUTH = "demo-tc300", "127.0.0.1:8080", "127.0.0.1:9099"
TMP = Path(tempfile.mkdtemp(prefix="tc300s3_"))
ID = "SC-hyd-zrh3test"
bad = 0


def check(cond, what):
    global bad
    bad += not cond
    print(f"  {'PASS' if cond else 'FAIL'} {what}", flush=True)


def run_cli(cfg, *argv):
    cli.main(["--config", str(TMP / cfg), "--project", PROJECT, "--emulator", FS, "--auth-emulator", AUTH, "--api-key",
              "fake-key", "--rules-v2", *argv])


def client(cfg):
    return cli.connect(type("A", (), {"config": TMP / cfg, "emulator": FS, "auth_emulator": AUTH, "project": PROJECT,
                                      "api_key": "fake-key"})())[1]


rules = Path(os.environ["RULES_PATH"]).read_text(encoding="utf-8")
requests.put(f"http://{FS}/emulator/v1/projects/{PROJECT}:securityRules",
             json={"rules": {"files": [{"name": "firestore.rules", "content": rules}]}}).raise_for_status()
requests.delete(f"http://{FS}/emulator/v1/projects/{PROJECT}/databases/(default)/documents").raise_for_status()
rec = next(r for r in fetch_chemsys(["H", "Zr"], Settings().cache_dir) if r["id"] == "mp-972087")
cif = to_structure(rec).to(fmt="cif")
doc = {"formula": "ZrH3", "program": "hydrides", "status": "ml_verified", "mlImaginaryModes": 0, "mlEHullMeV": 10.0, "cifData": cif}
requests.patch(f"http://{FS}/v1/projects/{PROJECT}/databases/(default)/documents/{DATA_PATH}/candidates/{ID}",
               json={"fields": {k: encode(v) for k, v in doc.items()}}, headers={"Authorization": "Bearer owner"}).raise_for_status()

run_cli("a.json", "stage3", "run", "--once")
a = client("a.json")
jobs = a.list("dftJobs")
check(len(jobs) >= 3 and all(j["status"] == "open" and j["r1"] and not j["r2"] for j in jobs),
      f"volunteer A computed {len(jobs)} phases once; alone that settles nothing")
check("dftStage3" not in a.get("candidates", ID), "no result from one volunteer")
for i in range(4):          # A and B take turns, as new competitors appear
    run_cli("b.json", "stage3", "run", "--once")
    if "dftStage3" in a.get("candidates", ID):
        break
    run_cli("a.json", "stage3", "run", "--once")
    if "dftStage3" in a.get("candidates", ID):
        break
jobs = a.list("dftJobs")
check(all(j["status"] == "agreed" and j["r1"]["uid"] != j["r2"]["uid"] for j in jobs), f"all {len(jobs)} energies agreed by two volunteers")
check(max(abs(j["r1"]["ePerAtom"] - j["r2"]["ePerAtom"]) for j in jobs) < 1e-5, "the two runs give the same energy")
d = a.get("candidates", ID)
r = d.get("dftStage3") or {}
check(abs(r.get("eHullMeV", 0) - 113.5) < 2 and r.get("status") == "dft_refuted", f"ZrH3: {r.get('eHullMeV')} meV/atom, {r.get('status')} "
      "(trial 113.5, Materials Project 115.3)")
check(d["status"] == "ml_verified" and d["mlEHullMeV"] == 10.0, "nothing else on the candidate changed")
print("stage3 e2e:", "FAILED" if bad else "all passed")
sys.exit(bool(bad))
