"""Stage 2 unit tests (no GPU, no network): agreement rule, anti-cheating check, deterministic
perturbation, status mapping, Stage-1 fields untouched, eligibility, keys in sync with the proposed rules."""
import datetime as dt
import re
from pathlib import Path

import numpy as np
import pytest

from tc300_worker.db import DeskClient, stage2_eligible
from tc300_worker.firestore import SERVER_TIME
from tc300_worker.model import (LABEL, REPRO_TOL_MEV, STAGE2_KEYS, STAGE2_REQUIRED, dispute_reason,
                                reproduction_ok, stage2_pass, stage2_record, stage2_status)

ROOT = Path(__file__).resolve().parents[1]
CIF = "data_x\n_cell_length_a 3.0\n"


def fake_r2(e=1.0, n=0, e_rep=3.5, n_rep=0):
    return {"eHullMeV": e, "imaginaryModes": n,
            "repro": {"model": "MACE-MP medium-0b3", "eHullMeV": e_rep, "imaginaryModes": n_rep},
            "provenance": {
                "model": "Orb v3 orb-v3-conservative-inf-mpa", "modelVersion": "orb-models 0.7.0", "packages": "a 1",
                "device": "cuda: X", "workerVersion": "0.1.0", "cifSha256": "0" * 64, "hullDistMeV": e,
                "minFreqTHz": -0.01, "nRefPhases": 5, "refSource": "MP", "hullConfidence": {"summary": "high: MP 5"},
                "relaxedSpaceGroup": "P6/mmm", "volumeChangePct": -0.7, "supercell": "4x4x4", "qMesh": "14x14x10",
                "imagTolTHz": 0.3, "phononDispA": 0.015, "perturbSeed": 123, "perturbAmpA": 0.005, "runtimeS": 60}}


# ---------------------------------------------------------------- agreement rule / status mapping
def test_stage2_uses_the_same_thresholds_as_stage1():
    assert stage2_pass(50.0, 0) and not stage2_pass(50.1, 0) and not stage2_pass(0, 1)


def test_status_mapping():
    assert stage2_status(10, 0, True) == "ml_verified"
    assert stage2_status(60, 0, True) == "disputed"      # Stage 1 passed, Stage 2 fails
    assert stage2_status(10, 2, True) == "disputed"
    assert stage2_status(10, 0, False) == "disputed"     # both pass, but Stage 1 could not be reproduced


def test_reproduction_check():
    assert reproduction_ok(3.5, 0, 3.5, 0)
    assert reproduction_ok(3.5, 0, 3.5 + REPRO_TOL_MEV, 0)
    assert not reproduction_ok(3.5, 0, 3.6 + REPRO_TOL_MEV, 0)
    assert not reproduction_ok(0.0, 0, 357.2, 2)          # the dishonest simple-cubic Mg claim
    assert not reproduction_ok(3.5, 0, 3.5, 1)            # mode count must match exactly
    assert not reproduction_ok(3.5, 0, None, None)        # re-run impossible = not reproduced


def test_record_verified():
    r = stage2_record(fake_r2(), 3.5, 0, "uidB", "@bob")
    assert set(r) <= set(STAGE2_KEYS) and set(STAGE2_REQUIRED) - {"completedAt"} <= set(r)
    assert r["label"] == LABEL and r["reproOk"] is True and r["disputeReason"] == ""
    assert r["deltaEHullMeV"] == -2.5 and r["deltaImaginaryModes"] == 0
    assert r["hullConfidence"] == "high: MP 5" and isinstance(r["perturbSeed"], int)


def test_record_disputed_sizes_and_reasons():
    r = stage2_record(fake_r2(e=80.04, n=2), 3.5, 0, "uidB", "@bob")
    assert r["eHullMeV"] == 80.0 and r["deltaEHullMeV"] == 76.5 and r["deltaImaginaryModes"] == 2
    assert stage2_status(r["eHullMeV"], r["imaginaryModes"], r["reproOk"]) == "disputed"
    assert "above hull" in r["disputeReason"] and "imaginary" in r["disputeReason"]
    r = stage2_record(fake_r2(e_rep=357.2, n_rep=2), 0.0, 0, "uidB", "@bob")
    assert r["reproOk"] is False and "not reproduced" in r["disputeReason"]
    r2 = fake_r2()
    r2["repro"] = {"model": "MACE-MP medium-0b3", "eHullMeV": None, "imaginaryModes": None, "error": "Skip: x"}
    r = stage2_record(r2, 3.5, 0, "uidB", "@bob")
    assert r["reproEHullMeV"] is None and r["reproImaginaryModes"] is None and r["reproOk"] is False
    assert "not reproducible" in r["disputeReason"]
    assert dispute_reason(3.5, 0, 1.0, 0, 3.5, 0, True) == ""


# ---------------------------------------------------------------- deterministic perturbation
def _mgb2():
    from pymatgen.core import Lattice, Structure
    return Structure.from_spacegroup("P6/mmm", Lattice.hexagonal(3.086, 3.524), ["Mg", "B"],
                                     [[0, 0, 0], [1 / 3, 2 / 3, 0.5]])


def test_perturbation_is_deterministic_small_and_keeps_symmetry():
    from ase.constraints import FixSymmetry
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from tc300_worker.stage2 import (PERTURB_AMP_A, PERTURB_STRAIN, SYMPREC2, perturb_structure,
                                     perturbation_seed)
    s0 = _mgb2()
    seed = perturbation_seed("SC-cla-abcdefgh")
    assert seed == perturbation_seed("SC-cla-abcdefgh") != perturbation_seed("SC-cla-abcdefgi")
    assert 0 <= seed < 2 ** 52
    a, b = perturb_structure(s0, seed), perturb_structure(s0, seed)
    assert np.array_equal(a.cart_coords, b.cart_coords) and np.array_equal(a.lattice.matrix, b.lattice.matrix)
    c = perturb_structure(s0, perturbation_seed("other"))
    assert not np.allclose(a.cart_coords, c.cart_coords)
    scale = (a.volume / s0.volume) ** (1 / 3)
    assert abs(scale - 1) <= PERTURB_STRAIN + 1e-12
    # displacement on top of the uniform scaling stays within the amplitude (per Cartesian component)
    scaled = s0.copy()
    scaled.scale_lattice(a.volume)
    for i in range(len(a)):
        d = a[i].coords - scaled[i].coords
        frac = scaled.lattice.get_fractional_coords(d)
        d = scaled.lattice.get_cartesian_coords(frac - np.round(frac))
        assert np.all(np.abs(d) <= PERTURB_AMP_A + 1e-9)
    # FixSymmetry with Stage 2's tolerance re-finds the original space group
    atoms = AseAtomsAdaptor.get_atoms(a)
    FixSymmetry(atoms, symprec=SYMPREC2)
    sg = SpacegroupAnalyzer(AseAtomsAdaptor.get_structure(atoms), symprec=1e-4).get_space_group_symbol()
    assert sg == "P6/mmm"


def test_stage2_supercell_differs_from_stage1():
    from pymatgen.io.ase import AseAtomsAdaptor
    from tc300_worker.pipeline import supercell_for
    from tc300_worker.stage2 import stage2_supercell
    atoms = AseAtomsAdaptor.get_atoms(_mgb2())
    sc, differs = stage2_supercell(atoms)
    assert differs and sc != supercell_for(atoms)


# ---------------------------------------------------------------- database writes
class FakeFS:
    class S:
        uid = "uidB"

    def __init__(self):
        self.s = self.S()
        self.updates = []

    def update(self, coll, doc_id, data):
        self.updates.append((coll, doc_id, data))


def stored_doc(**over):
    d = {"id": "SC-cla-aaaaaaaa", "status": "in_work", "cifData": CIF, "mlEHullMeV": 3.5, "mlImaginaryModes": 0,
         "mlStage1": {"workerUid": "uidA", "supercell": "4x4x3"}, "eHullMeV": None, "refereeLog": "Stage 1 text",
         "leasedAt": dt.datetime.now(dt.timezone.utc)}
    d.update(over)
    return d


def test_submit_stage2_never_touches_stage1_or_ai_fields():
    fs = FakeFS()
    desk = DeskClient(fs, "@bob")
    status, rec = desk.submit_stage2("SC-cla-aaaaaaaa", stored_doc(), fake_r2())
    (_, _, data), = fs.updates
    assert status == "ml_verified" and data["status"] == "ml_verified"
    assert set(data) == {"status", "mlStage2", "refereeLog", "leasedBy", "leaseUid", "leaseId", "leasedAt"}
    assert data["mlStage2"]["completedAt"] is SERVER_TIME and data["mlStage2"]["workerUid"] == "uidB"
    assert data["refereeLog"].startswith("Stage 1 text") and "Stage 2" in data["refereeLog"]
    assert len(data["refereeLog"]) <= 2000


def test_release_stage2_goes_back_to_ml_stable():
    fs = FakeFS()
    DeskClient(fs, "@bob").release_stage2("SC-cla-aaaaaaaa", stored_doc(), skip_reason="Orb did not converge")
    (_, _, data), = fs.updates
    assert data["status"] == "ml_stable" and data["mlStage2Skip"]["workerUid"] == "uidB"
    assert not any(k.startswith("mlE") or k == "mlStage1" for k in data)


def test_stage2_eligibility():
    old = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=20)
    assert stage2_eligible(stored_doc(status="ml_stable"), "uidB")
    assert not stage2_eligible(stored_doc(status="ml_stable"), "uidA")               # own Stage-1 result
    assert not stage2_eligible(stored_doc(status="ml_stable", mlStage2={"x": 1}), "uidB")
    assert not stage2_eligible(stored_doc(status="ml_stable", mlEHullMeV=60), "uidB")
    assert not stage2_eligible(stored_doc(status="refuted"), "uidB")
    assert not stage2_eligible(stored_doc(status="in_work"), "uidB")                  # live lease
    assert stage2_eligible(stored_doc(status="in_work", leasedAt=old), "uidB")         # expired lease
    assert not stage2_eligible(stored_doc(status="ml_stable", mlStage1=None), "uidB")
    from tc300_worker.model import cif_sha256
    assert not stage2_eligible(stored_doc(status="ml_stable", mlStage2Skip={"cifSha256": cif_sha256(CIF)}), "uidB")


@pytest.mark.skipif(not (ROOT / "proposed-rules" / "firestore.rules").exists(), reason="no proposed rules")
def test_stage2_keys_match_the_proposed_rules():
    text = (ROOT / "proposed-rules" / "firestore.rules").read_text(encoding="utf-8")
    body = text[text.index("function validStage2()"):text.index("function stage2VerdictMatches()")]
    req = re.search(r"Keys:(.*?)\.\n", body, re.S).group(1)      # the key list is documented in a comment
    keys = {k.strip(" /\n") for k in req.replace("//", " ").split(",")}
    assert keys == set(STAGE2_KEYS) == set(STAGE2_REQUIRED)
    for k in STAGE2_KEYS:                                           # and every key is read directly
        assert f"m.{k}" in body
    assert f"m.size() == {len(STAGE2_KEYS)}" in body
    assert f"m.label == '{LABEL}'" in body
    assert "<= 15" in body and REPRO_TOL_MEV == 15.0
