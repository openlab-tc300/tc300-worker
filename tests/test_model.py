"""Fast unit tests (no GPU, no network): data model, verdicts, Firestore encoding."""
import datetime as dt
import hashlib

from tc300_worker.firestore import SERVER_TIME, Increment, decode, encode, split_fields
from tc300_worker.model import (LABEL, STAGE1_KEYS, ai_numbers_pass, cif_sha256, provenance,
                                stage1_verdict, stored_numbers)
from tc300_worker.db import stage1_eligible


def fake_result(e=3.5, n=0):
    return {"eHullMeV": e, "imaginaryModes": n, "provenance": {
        "model": "MACE-MP medium-0b3", "modelVersion": "mace-torch 0.3", "packages": "a 1; b 2",
        "device": "cuda: X", "workerVersion": "0.1.0", "cifSha256": "0" * 64, "relaxedFormula": "MgB2",
        "relaxedSpaceGroup": "P6/mmm", "volumeChangePct": -0.5, "fmaxEvA": 0.005, "hullDistMeV": 3.5,
        "nRefPhases": 5, "refSource": "MP", "supercell": "4x4x3", "qMesh": "11x11x8", "imagTolTHz": 0.3,
        "minFreqTHz": -0.01, "runtimeS": 60}}


def test_verdicts():
    assert stage1_verdict(0, 0)[0] == "ml_stable"
    assert stage1_verdict(50, 0)[0] == "ml_stable"
    assert stage1_verdict(50.1, 0)[0] == "refuted"
    assert stage1_verdict(10, 1) == ("refuted", "Unstable (ML): imaginary phonons")


def test_stored_numbers_are_clamped_and_rounded():
    assert stored_numbers({"eHullMeV": -0.04, "imaginaryModes": 0}) == (0.0, 0)
    assert stored_numbers({"eHullMeV": 1e6, "imaginaryModes": 5000}) == (10000.0, 1000)
    assert stored_numbers({"eHullMeV": 3.46, "imaginaryModes": 2}) == (3.5, 2)


def test_provenance_keys_and_size():
    p = provenance(fake_result(), "uid123", "@me")
    assert p["label"] == LABEL
    assert set(p) | {"completedAt"} <= set(STAGE1_KEYS)
    assert len(str(p)) < 1500


def test_cif_hash_matches_rules_definition():
    cif = "data_x\n_cell_length_a 3.0\n"
    assert cif_sha256(cif) == hashlib.sha256(cif.encode("utf-8")).hexdigest()


def test_ai_numbers_pass():
    assert ai_numbers_pass({"eHullMeV": 20, "imaginaryModes": 0, "predictedTcK": 300})
    assert not ai_numbers_pass({"eHullMeV": None, "imaginaryModes": None, "predictedTcK": None})
    assert not ai_numbers_pass({"eHullMeV": 20, "imaginaryModes": 0, "predictedTcK": 100})


def test_eligibility():
    cif = "data_x\n_cell_length_a 3.0\n"
    base = {"status": "conjecture", "cifData": cif}
    assert stage1_eligible(base)
    assert stage1_eligible({**base, "status": "checked"})
    assert not stage1_eligible({**base, "status": "ml_stable"})
    assert not stage1_eligible({**base, "cifData": ""})
    assert not stage1_eligible({**base, "mlStage1": {"x": 1}})
    assert not stage1_eligible({**base, "mlSkip": {"cifSha256": cif_sha256(cif)}})
    live = {**base, "status": "in_work", "leasedAt": dt.datetime.now(dt.timezone.utc)}
    assert not stage1_eligible(live)
    old = {**live, "leasedAt": dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=20)}
    assert stage1_eligible(old)


def test_encoding_roundtrip_and_transforms():
    v = {"a": 1, "b": 2.5, "c": None, "d": "x", "e": [1, "y"], "f": {"g": True}}
    assert decode(encode(v)) == v
    assert encode(0.0) == {"doubleValue": 0.0} and encode(3) == {"integerValue": "3"}
    plain, tr = split_fields({"x": 1, "t": SERVER_TIME, "n": Increment(5), "m": {"at": SERVER_TIME, "k": 2}})
    assert plain == {"x": 1, "m": {"k": 2}}
    assert {"fieldPath": "t", "setToServerValue": "REQUEST_TIME"} in tr
    assert {"fieldPath": "m.at", "setToServerValue": "REQUEST_TIME"} in tr
    assert {"fieldPath": "n", "increment": {"integerValue": "5"}} in tr
    ts = decode({"timestampValue": "2026-12-08T11:35:40.123456789Z"})
    assert ts.year == 2026 and ts.tzinfo is not None
