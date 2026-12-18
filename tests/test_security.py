import json

import pytest

from tc300_worker import dft_jobs, weights
from tc300_worker.dft import DftError


def test_tampered_model_is_never_opened(tmp_path, monkeypatch):
    class R:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def raise_for_status(self): pass
        def iter_content(self, n): yield b"evil"
    monkeypatch.setattr("requests.get", lambda *a, **k: R())
    name = "medium-mpa-0"
    f = tmp_path / weights.WEIGHTS[name][0].rsplit("/", 1)[1]
    f.write_bytes(b"swapped on disk")
    with pytest.raises(RuntimeError, match="not opened"):
        weights.checked_weights(name, tmp_path)
    assert list(tmp_path.iterdir()) == []


def job(**kw):
    cell = {"a": [[3, 0, 0], [0, 3, 0], [0, 0, 3]], "s": [["H", 0, 0, 0], ["Pd", .5, .5, .5]]}
    d = {"formula": dft_jobs.unpack(json.dumps(cell)).composition.reduced_formula, "natoms": 2, "ecut": 60, "erho": 480, "cell": json.dumps(cell)}
    return {**d, **kw}


def test_job_from_a_stranger():
    assert len(dft_jobs.check_job(job())) == 2
    evil = {"a": [[3, 0, 0], [0, 3, 0], [0, 0, 3]], "s": [["H\n/\n&control outdir='x'", 0, 0, 0], ["Pd", .5, .5, .5]]}
    big = {"a": [[300, 0, 0], [0, 300, 0], [0, 0, 300]], "s": [["H", 0, 0, 0], ["Pd", .5, .5, .5]]}
    close = {"a": [[3, 0, 0], [0, 3, 0], [0, 0, 3]], "s": [["H", .5, .5, .51], ["Pd", .5, .5, .5]]}
    for bad in ({"cell": json.dumps(evil)}, {"cell": json.dumps(big)}, {"cell": json.dumps(close)}, {"cell": "x"}, {"natoms": 3},
                {"formula": "PdH2"}, {"ecut": 5000}, {"ecut": float("nan")}):
        with pytest.raises(DftError):
            dft_jobs.check_job(job(**bad))
