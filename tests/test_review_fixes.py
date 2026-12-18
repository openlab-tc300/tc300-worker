"""Review fixes (2026-12-12): calibrated stability probability, ZPE / H2 thermodynamics, soft-mode following.
No GPU, no network (soft-mode tests use ASE's EMT potential on CPU)."""
import math

import numpy as np
import pytest

from tc300_worker import calibration as C
from tc300_worker import thermo as TH

INF = float("inf")


# ---------------------------------------------------------------- calibration math
def test_p_below_basics():
    assert C.p_below(50, 50, 0, 10, INF) == pytest.approx(0.5)
    assert C.p_below(50, 40, 0, 10, INF) == pytest.approx(0.841345, abs=1e-5)   # one sigma
    assert C.p_below(50, 60, 10, 10, INF) == pytest.approx(0.5)                 # bias 10: ML reads 10 high
    ps = [C.p_below(50, e, 0, 30, 4) for e in range(0, 300, 10)]
    assert all(a > b for a, b in zip(ps, ps[1:]))                               # monotone in E_ML
    assert C.p_below(50, 50, 0, 30, 4) == pytest.approx(0.5)
    assert C.p_below(50, 250, 0, 30, 4) > C.p_below(50, 250, 0, 30, INF)       # Student-t: heavier tail


def _cal(bias=0.0, sigma=30.0):
    p = {"bias": bias, "sigmaUsed": sigma, "nu": 4.0, "n": 50}
    return {"id": "test", "models": {"orb-v3": {"all": p}}}


def test_verdict_v3_bands():
    d = _cal()
    v = lambda e, n, f: C.verdict_v3(e, n, f, "orb-v3", d)[0]
    assert v(0, 0, "MgB2") == "ml_stable"
    assert v(50, 0, "MgB2") == "ml_stable"                      # P = 0.5 exactly
    assert v(60, 0, "Mg2IrH6") == "ml_uncertain"                # hydrides: no metastable band, P ~ 0.37
    assert v(100, 0, "Mg2IrH6") == "refuted"                    # P(<=50) below 0.2
    assert v(200, 0, "Mg2IrH6") == "refuted"
    assert v(140, 0, "Fe3C") == "ml_metastable"                 # 'other' band <= 150
    assert v(60, 0, "SrB3C3") == "ml_uncertain"                 # B+C: no band, but not refuted at P ~ 0.37
    assert v(150, 0, "SrB3C3") == "refuted"
    assert v(0, 1, "MgB2") == "refuted"                         # imaginary modes always refute
    for e in range(0, 400, 7):                                   # stage text fits the 40-character field
        for f in ("MgB2", "Mg2IrH6", "SrB3C3"):
            assert len(C.verdict_v3(e, 0, f, "orb-v3", d)[1]) <= 40
    pr = C.probabilities(60, "Mg2IrH6", "orb-v3", d)
    assert pr["pMetastable"] >= pr["pStable"] and pr["family"] == "hydride"


def test_verdict_v3_respects_the_rules_caps():
    """The proposed rules refuse 'ml_stable' above 150 and band statuses above 300 meV/atom."""
    d = _cal(bias=60.0, sigma=40.0)       # an extreme calibration must still respect the caps
    from tc300_worker.model import STABLE_E_CAP_MEV
    for e in np.arange(0, 600, 2.5):
        st, _, pr = C.verdict_v3(float(e), 0, "MgB2", "orb-v3", d)
        if st == "ml_stable":
            assert e <= STABLE_E_CAP_MEV or pytest.fail("cap exceeded: the rules would refuse this write")
        if st in ("ml_metastable", "ml_uncertain"):
            assert e <= 300


def test_default_params_without_calibration_file():
    p = C.params("orb-v3", "MgB2", {"models": {}})
    assert p["calibration"] == "default" and p["sigma"] > 0


def test_tobit_fit_recovers_bias_and_sigma():
    rng = np.random.default_rng(7)
    x = rng.uniform(-60, 250, 3000)                        # ML hull distances
    true_dft = x - 15.0 + rng.normal(0, 20.0, 3000)        # ML reads 15 high, sigma 20 (the model's form)
    y = np.maximum(true_dft, 0.0)
    cens = true_dft <= 0
    p = C.fit_tobit_t(x, y, cens, nu=INF)
    assert p["bias"] == pytest.approx(15.0, abs=1.5)
    assert p["sigmaFit"] == pytest.approx(20.0, abs=1.5)
    assert p["nCensored"] == int(cens.sum())
    assert C.fit_tobit_t(x, y, cens, nu=INF) == p          # deterministic


def test_reliability_table():
    rows = C.reliability([0.1, 0.1, 0.6, 0.9, 0.99], [False, True, True, True, True])
    assert rows[0] == {"bin": "0.00-0.20", "n": 2, "meanP": 0.1, "observed": 0.5}
    assert sum(r["n"] for r in rows) == 5


def test_calibration_file_if_present_is_sane():
    d = C.load()
    if not d:
        pytest.skip("no calibration file yet")
    for mk, fams in d["models"].items():
        assert "all" in fams
        for fam, p in fams.items():
            assert 0 < p["sigmaFit"] < 200 and p["sigmaUsed"] >= p["sigmaFit"] and abs(p["bias"]) < 150


# ---------------------------------------------------------------- ZPE and H2 chemical potential
def test_harmonic_zpe():
    assert TH.harmonic_zpe([[10.0]]) == pytest.approx(0.5 * 4.135667696e-15 * 1e13)
    # imaginary modes ignored; q-weights respected
    assert TH.harmonic_zpe([[10.0, -3.0], [20.0, 0.0]], [1, 3]) == pytest.approx(
        (0.5 * 4.135667696e-15 * 1e13 * 1 + 0.5 * 4.135667696e-15 * 2e13 * 3) / 4)


def test_h2_chemical_potential():
    assert TH.ZPE_H2_EV == pytest.approx(0.2691, abs=2e-4)
    assert TH.mu_h2_offset(0) == TH.ZPE_H2_EV
    # 0.2691 + 8.520/96.485 - 300*0.130858/96.485 + kT ln(1 atm / 1 bar)
    assert TH.mu_h2_offset(300.0) == pytest.approx(-0.0491, abs=5e-4)
    assert TH.mu_h2_offset(298.15) > TH.mu_h2_offset(300.0)     # entropy term grows with T
    assert TH.mu_h2_offset(300.0, 10.0) - TH.mu_h2_offset(300.0, 1.0) == pytest.approx(
        TH.KB_EV * 300 * math.log(10.0))


def test_corrected_hulls_by_hand():
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Composition
    refs = [PDEntry(Composition("Mg"), 0.0, name="mg"), PDEntry(Composition("H2"), 0.0, name="h2")]
    vib = {"mg": {"zpe": 0.01, "f300": -0.02}}
    out = TH.corrected_hulls(Composition("MgH2"), -0.3, {"zpe": 0.1, "f300": 0.08}, refs,
                             lambda e: vib.get(e.name))
    h0, h300 = TH.mu_h2_offset(0) / 2, TH.mu_h2_offset(300.0) / 2
    assert out["hullDistZpeMeV"] == pytest.approx(1000 * ((-0.3 + 0.1) - (0.01 / 3 + 2 * h0 / 3)), abs=0.06)
    assert out["hullDist300KMeV"] == pytest.approx(1000 * ((-0.3 + 0.08) - (-0.02 / 3 + 2 * h300 / 3)), abs=0.06)
    assert out["eHullZpeMeV"] == 0.0 and out["nPhononCompetitors"] == 1
    # same vibrational term on the candidate and on its own stable polymorph: distance unchanged
    refs2 = refs + [PDEntry(Composition("MgH2"), -0.9, name="mgh2")]
    vib["mgh2"] = {"zpe": 0.1, "f300": 0.08}
    out2 = TH.corrected_hulls(Composition("MgH2"), -0.28, {"zpe": 0.1, "f300": 0.08}, refs2,
                              lambda e: vib.get(e.name))
    assert out2["eHullZpeMeV"] == pytest.approx(20.0, abs=0.06)
    assert out2["eHull300KMeV"] == pytest.approx(20.0, abs=0.06)
    # a higher-energy polymorph must never undercut the corrected one (bug found 2026-12-16): far ones are left
    # out, near ones get their own phonons; without phonons they are left out too
    for e_poly in (-0.85, -0.88):
        refs3 = refs2 + [PDEntry(Composition("MgH2"), e_poly, name="poly")]
        for v in (None, {"zpe": 0.1, "f300": 0.08}):
            out3 = TH.corrected_hulls(Composition("MgH2"), -0.28, {"zpe": 0.1, "f300": 0.08}, refs3,
                                      lambda e: v if e.name == "poly" else vib.get(e.name))
            assert out3["eHullZpeMeV"] == pytest.approx(20.0, abs=0.06)
            assert out3["eHull300KMeV"] == pytest.approx(20.0, abs=0.06)


# ---------------------------------------------------------------- soft-mode following
def _sc_cu():
    from ase import Atoms
    return Atoms("Cu", cell=np.eye(3) * 2.40, pbc=True)     # simple-cubic Cu: shear-unstable (EMT)


def test_commensurate_dim_and_seed():
    from tc300_worker.softmode import commensurate_dim, soft_seed
    assert commensurate_dim([0.0, 0.5, 0.25]) == [1, 2, 4]
    assert soft_seed("abc", 0) == soft_seed("abc", 0) != soft_seed("abc", 1)


def test_soft_mode_following_is_deterministic():
    from ase.calculators.emt import EMT
    from tc300_worker import pipeline as P
    from tc300_worker import softmode as SM
    calc = EMT()
    a0 = _sc_cu()
    a0.calc = calc
    e0 = a0.get_potential_energy() / len(a0)
    kw = {"target_len": 5.0, "max_atoms": 64, "qmesh_len": 12.0}
    res, ph = P.phonons(a0, calc, return_ph=True, **kw)
    assert res["imaginaryModes"] > 0
    modes = SM.soft_modes(ph, len(a0), P.IMAG_TOL_THZ, max_atoms=16)
    assert modes and modes[0]["freqTHz"] == min(m["freqTHz"] for m in modes)
    m1 = SM.modulated_atoms(ph, modes[0], +1, seed=5)
    m2 = SM.modulated_atoms(ph, modes[0], +1, seed=5)
    assert np.array_equal(m1.positions, m2.positions)
    ref = SM.modulated_atoms(ph, modes[0], +1, amp=0.0, seed=5).positions
    assert np.abs(np.linalg.norm(m1.positions - ref, axis=1).max() - SM.SOFT_AMP_A) < 1e-9

    def run():
        out = SM.follow(a0, ph, calc, e0, "key", P.IMAG_TOL_THZ, kw, log=lambda *a: None)
        return [{k: v for k, v in r.items()} for r in out["attempts"]], out["child"]
    r1, c1 = run()
    r2, c2 = run()
    assert r1 == r2 and len(r1) <= SM.MAX_ATTEMPTS
    assert all(r.get("gainMeV", 0) > 0 for r in r1)       # the distortion lowers the energy
    # simple-cubic Cu collapses into a much denser rhombohedral packing (456 meV/atom lower in EMT): a
    # reconstructive change, not a distortion of the parent, so it is NOT adopted as a child
    assert c1 is None and c2 is None
    assert any(r.get("distortionOfParent") is False for r in r1)
