"""MP2020 corrections for oxides and fluorides (no GPU, no network)."""
import pytest
from pymatgen.analysis.phase_diagram import PDEntry
from pymatgen.core import Composition

from tc300_worker import corrections as C
from tc300_worker.calibration import cal_family
from tc300_worker.pipeline import e_above_hull


def ent(f, e):
    c = Composition(f)
    return PDEntry(c, e * c.num_atoms, name=f)


def test_published_values():
    assert C.correction_ev(Composition("Fe2O3")) == pytest.approx(2 * -2.256 + 3 * -0.687, abs=0.01)
    assert C.correction_ev(Composition("CaO")) == pytest.approx(-0.687, abs=0.01)
    assert C.correction_ev(Composition("FeAs")) == pytest.approx(0, abs=1e-9)       # no U without O or F
    assert C.correction_ev(Composition("Fe")) == 0 and C.correction_ev(Composition("O2")) == 0
    assert abs(C.correction_ev(Composition("SrO2"), "peroxide")) < abs(C.correction_ev(Composition("SrO2")))


def test_oxide_hull_corrected():
    refs = [ent("Fe", -8.0), ent("O2", -5.0), ent("FeO", -6.5)]
    _, d = e_above_hull(Composition("Fe2O3"), -6.6, refs)
    # by hand: Fe2O3 + corr, against FeO + corr and O2 (4 FeO + O2 -> 2 Fe2O3)
    want = (-6.6 + (2 * -2.256 + 3 * -0.687) / 5) - (0.8 * (-6.5 + (-2.256 - 0.687) / 2) + 0.2 * -5.0)
    assert d == pytest.approx(1000 * want, abs=2)


def test_other_systems_unchanged():
    refs = [ent("Mg", -1.5), ent("B", -6.7), ent("MgB4", -5.9)]
    cand, out = C.correct_hull(ent("MgB2", -5.1), refs)
    assert out is refs and cand.energy_per_atom == pytest.approx(-5.1)


def test_hydrogen_same_for_every_metal_hydride():
    per_h = C.correction_ev(Composition("MgH2")) / 2
    assert per_h == pytest.approx(-0.179, abs=0.001)
    # Ir and Pd tie with H in electronegativity, Rh and Au beat it: neither that nor the element order may matter
    for f in ("Ca2IrH6", "Ca2H6Ir", "H6IrCa2", "Ca3H12Ir2", "PdH", "HPd", "Sr2RhH6", "Ca2AuH6", "LiAlH4"):
        c = Composition(f)
        assert C.correction_ev(c) / c["H"] == pytest.approx(per_h), f
    assert C.correction_ev(Composition("H2")) == 0
    for f in ("H2O", "CH4", "NH3"):       # H is not the anion: no hydrogen term
        c = Composition(f)
        assert abs(C.correction_ev(c) / c["H"] - per_h) > 1e-3, f


def test_hydride_hull_by_hand():
    refs = [ent("Zr", -8.5), ent("H2", -3.4), ent("ZrH2", -5.6)]
    _, d = e_above_hull(Composition("ZrH3"), -5.0, refs)
    h = C.correction_ev(Composition("MgH2")) / 2
    want = (-5.0 + 0.75 * h) - (0.75 * (-5.6 + 2 / 3 * h) + 0.25 * -3.4)
    assert d == pytest.approx(1000 * want, abs=0.1)


def test_family():
    assert cal_family("NdFeAsO") == "oxide" and cal_family("K2NiF4") == "oxide"
    assert cal_family("MgH2") == "hydride" and cal_family("MgB2") == "boride-carbide"


def test_iron_oxypnictides_are_not_judged():
    for f in ("NdFeAsO", "LaFePO", "Nd4Fe4As4O3F"):
        assert C.reference_unreliable(Composition(f))
    for f in ("LiFePO4", "Fe2O3", "CaFe2As2", "FeSO4", "LaNiO3"):
        assert C.reference_unreliable(Composition(f)) is None
