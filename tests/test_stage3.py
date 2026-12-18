"""Stage 3 unit tests (no Quantum ESPRESSO, no GPU, no network)."""
import sys
import time

import pytest
from pymatgen.analysis.phase_diagram import PDEntry
from pymatgen.core import Composition, Lattice, Structure

from tc300_worker import dft, stage3 as S3
from tc300_worker.corrections import correction_ev


POPEN = dft.subprocess.Popen


def ent(f, e, name=None):
    c = Composition(f)
    return PDEntry(c, e * c.num_atoms, name=name or f)


ML = {"Zr": -8.5, "H2": -3.4, "ZrH2": -5.6, "ZrH": -6.6, "ZrH3": -5.0}


def dft_table(calls, shift):
    """Fake DFT: a different energy zero per element (like pseudopotentials) plus a per-phase shift."""
    zero = {"Zr": -1300.0, "H": -14.0}

    def f(entries):
        out = []
        for e in entries:
            calls.append(e.composition.reduced_formula)
            c = e.composition
            out.append(e.energy_per_atom + sum(c[k] * v for k, v in zero.items()) / c.num_atoms
                       + shift.get(c.reduced_formula, 0))
        return out
    return f


def test_closed_hull_ignores_the_energy_zero_and_skips_useless_competitors():
    calls = []
    cand = ent("ZrH3", ML["ZrH3"], "candidate")
    refs = [ent(f, ML[f]) for f in ("Zr", "H2", "ZrH2", "ZrH")]
    d, products, n = S3.closed_hull(cand, refs, dft_table(calls, {}), log=lambda *a: None)
    h = correction_ev(Composition("MgH2")) / 2
    want = (ML["ZrH3"] + 0.75 * h) - (0.75 * (ML["ZrH2"] + 2 / 3 * h) + 0.25 * ML["H2"])
    assert d == pytest.approx(1000 * want, abs=0.01)
    assert products == ["H2", "ZrH2"] and n == 4 and "ZrH" not in calls     # ZrH is not on the path


def test_closed_hull_keeps_adding_competitors_until_none_is_missing():
    """DFT disagrees with the ML model about ZrH2, so the next-best competitor must be computed as well."""
    calls = []
    cand = ent("ZrH3", ML["ZrH3"], "candidate")
    refs = [ent(f, ML[f]) for f in ("Zr", "H2", "ZrH2", "ZrH")]
    _, products, _ = S3.closed_hull(cand, refs, dft_table(calls, {"ZrH2": 0.9}), log=lambda *a: None)
    assert calls.count("ZrH") == 1 and "ZrH" in products


def test_closed_hull_stops_at_the_phase_limit():
    refs = [ent(f, ML[f]) for f in ("Zr", "H2", "ZrH2", "ZrH")]
    with pytest.raises(dft.DftError, match="phases"):
        S3.closed_hull(ent("ZrH3", -5.0, "candidate"), refs, dft_table([], {}), max_phases=3, log=lambda *a: None)


def test_scope_and_verdict():
    for f in ("Ca2IrH6", "Mg2IrH6", "ZrH3", "Li2RhH6"):
        assert S3.out_of_scope(Composition(f)) is None, f
    for f in ("Mg2CoH6", "MgB2", "CH4", "H3S", "CaCuO2", "CsPH3", "LiBH4", "LaCeH10"):
        assert S3.out_of_scope(Composition(f)), f
    assert [S3.verdict(x) for x in (0, 45, 45.1, 55, 55.1)] == [
        "dft_supported", "dft_supported", "dft_uncertain", "dft_uncertain", "dft_refuted"]


def mgh(a=4.0):
    return Structure(Lattice.cubic(a), ["Mg", "H"], [[0, 0, 0], [0.5, 0.5, 0.5]])


SSSP = {"Mg": {"filename": "Mg.upf", "md5": "x", "cutoff_wfc": 30.0, "cutoff_rho": 240.0},
        "H": {"filename": "H.upf", "md5": "x", "cutoff_wfc": 60.0, "cutoff_rho": 480.0}}


def test_input_and_hash(tmp_path):
    t = dft.pw_input(mgh(), SSSP, tmp_path, *dft.cutoffs(SSSP, ["H", "Mg"]))
    assert "ecutwfc=60, ecutrho=480" in t and "K_POINTS automatic\n 8 8 8 0 0 0" in t and "nat=2, ntyp=2" in t
    assert S3.structure_hash(mgh()) == S3.structure_hash(mgh()) != S3.structure_hash(mgh(4.001))


def test_output_parsing():
    good = "Program PWSCF v.7.6 starts\n number of k points=    20\n!    total energy              =     -10.0 Ry\n P=  -3.2\nJOB DONE."
    r = dft.parse_output(good, 2)
    assert r["ok"] and r["ePerAtom"] == pytest.approx(-5 * dft.RY_EV) and r["kpoints"] == 20 and r["qeVersion"] == "7.6"
    assert not dft.parse_output(good.replace("JOB DONE.", ""), 2)["ok"]
    assert not dft.parse_output(good + "convergence NOT achieved", 2)["ok"]


def fake_run(monkeypatch, tmp_path, code, st):
    """run_pw with a small Python program in place of pw.x."""
    exe = getattr(sys, "_base_executable", sys.executable)      # the venv launcher would start a second process
    monkeypatch.setattr(dft.subprocess, "Popen", lambda cmd, **k: POPEN([exe, "-c", code], **k))
    return dft.run_pw(mgh(), 60, 480, SSSP, tmp_path, tmp_path / "pw.x", tmp_path / "run", st)


def test_run_limits(monkeypatch, tmp_path):
    ok = "print('!    total energy   =  -10.0 Ry\\nJOB DONE.')"
    assert fake_run(monkeypatch, tmp_path, ok, dft.DftSettings())["natoms"] == 2
    with pytest.raises(dft.DftError, match="exit code 3"):
        fake_run(monkeypatch, tmp_path, "import sys; sys.exit(3)", dft.DftSettings())
    t = time.time()
    with pytest.raises(dft.DftError, match="longer than"):
        fake_run(monkeypatch, tmp_path, "import time; time.sleep(60)", dft.DftSettings(max_minutes=0.01))
    assert time.time() - t < 20


@pytest.mark.skipif(sys.platform == "darwin", reason="no memory reading on macOS")
def test_memory_limit(monkeypatch, tmp_path):
    with pytest.raises(dft.DftError, match="memory"):
        fake_run(monkeypatch, tmp_path, "import time; x = b'1' * 300_000_000; time.sleep(60)", dft.DftSettings(max_gb=0.2))


def test_missing_program(monkeypatch):
    monkeypatch.delenv("TC300_PW", raising=False)
    monkeypatch.setattr(dft.shutil, "which", lambda n: None)
    with pytest.raises(dft.DftError, match="not found"):
        dft.find_pw()


# ---------------------------------------------------------------- shared jobs
def test_job_settling():
    from tc300_worker.dft_jobs import settle
    r = lambda u, e: {"uid": u, "ePerAtom": e}
    assert settle({"r1": None}, -5) == ("r1", "open", None)
    assert settle({"r1": r("a", -5.0)}, -5.0005) == ("r2", "agreed", -5.0)
    assert settle({"r1": r("a", -5.0)}, -5.1) == ("r2", "open", None)
    two = {"r1": r("a", -5.0), "r2": r("b", -5.1)}
    assert settle(two, -5.1003) == ("r3", "agreed", -5.1)
    assert settle(two, -5.05) == ("r3", "failed", None)


def test_job_eligibility():
    from tc300_worker.dft_jobs import eligible
    j = {"status": "open", "r1": {"uid": "a"}, "minGb": 0, "settings": dft.SETTINGS_ID}
    assert eligible(j, "b", 4) and not eligible(j, "a", 4)                  # never twice by the same volunteer
    assert not eligible({**j, "minGb": 4}, "b", 4) and eligible({**j, "minGb": 4}, "b", 8)
    assert not eligible({**j, "status": "agreed"}, "b", 4) and not eligible({**j, "settings": "other"}, "b", 4)


def test_every_volunteer_gets_the_same_input(tmp_path):
    from tc300_worker.dft_jobs import job_id, pack, unpack
    s = mgh(4.0123456789)
    a, b = unpack(pack(s)), unpack(pack(unpack(pack(s))))
    assert dft.pw_input(a, SSSP, tmp_path, 60, 480) == dft.pw_input(b, SSSP, tmp_path, 60, 480) == dft.pw_input(s, SSSP, tmp_path, 60, 480)
    assert job_id("mp-1", "MgH2", "m", 60, 480) == job_id("mp-1", "MgH2", "m", 60.0, 480.0) != job_id("mp-1", "MgH2", "m", 70, 560)
