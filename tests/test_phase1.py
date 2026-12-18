"""Phase 1 unit tests (no GPU, no network): Allen-Dynes, hull-completion selection, metastable band, verdicts."""
import math

import pytest
from pymatgen.core import Composition

from tc300_worker import hull_completion as HC
from tc300_worker.model import material_family, stage1_verdict, stage1_verdict_v2
from tc300_worker.tc_estimate import allen_dynes_tc, metal_check


# ---------------------------------------------------------------- Allen-Dynes
def test_allen_dynes_mcmillan_known_value():
    # lambda 1, w_log 100 K, mu* 0.10: 100/1.2 * exp(-1.04*2/(1-0.162)) = 6.964 K (hand calculation)
    assert allen_dynes_tc(1.0, 100.0, 0.10) == pytest.approx(6.964, abs=0.002)


def test_allen_dynes_strong_coupling_corrections():
    # omega_2 = w_log -> f2 = 1; f1 = (1 + (1/3.3948)^1.5)^(1/3) = 1.0507
    assert allen_dynes_tc(1.0, 100.0, 0.10, omega_2_k=100.0) == pytest.approx(6.964 * 1.0507, abs=0.005)
    # f2 > 1 when the spectrum is broad (omega_2 > w_log)
    assert allen_dynes_tc(1.0, 100.0, 0.10, 150.0) > allen_dynes_tc(1.0, 100.0, 0.10, 100.0)


def test_allen_dynes_zero_cases_and_monotonic():
    assert allen_dynes_tc(0.1, 300.0, 0.13) == 0.0          # lambda below the mu* threshold
    assert allen_dynes_tc(0.0, 300.0) == 0.0
    assert allen_dynes_tc(1.0, 0.0) == 0.0
    tcs = [allen_dynes_tc(l, 300.0, 0.10) for l in (0.3, 0.5, 0.8, 1.2, 2.0)]
    assert tcs == sorted(tcs) and all(math.isfinite(t) for t in tcs)
    assert allen_dynes_tc(1.0, 300.0, 0.13) < allen_dynes_tc(1.0, 300.0, 0.10)


def test_metal_check_cac6_fixed():
    assert metal_check("CaC6")["verdict"] == "likely-metal"
    assert metal_check("MgB2")["verdict"] == "likely-metal"
    for f in ("MgO", "NaCl", "MgH2", "LiAlH4"):
        assert metal_check(f)["verdict"] == "likely-insulator"


# ---------------------------------------------------------------- hull completion (pure parts)
def test_analog_systems_deterministic_and_bounded():
    a = HC.analog_systems(["Mg", "Ir", "H"])
    b = HC.analog_systems(["H", "Ir", "Mg"])
    assert a == b and 0 < len(a) <= HC.MAX_ANALOG_SYSTEMS
    assert all("H" in d["analog"] and len(set(d["analog"])) == 3 for d in a)   # framework H never swapped
    assert ["Fe", "H", "Mg"] in [d["analog"] for d in a]                       # Mg2FeH6 prototype system
    assert ["H", "Ir", "Mg"] not in [d["analog"] for d in a]                    # the real system itself excluded


def _rec(rid, formula, species_at_sites, ehull=0.0):
    syms = sorted(set(species_at_sites))
    return {"id": rid, "formula": formula, "ehull": ehull, "nsites": len(species_at_sites),
            "elements": syms, "species": {s: s for s in syms}, "species_at_sites": species_at_sites,
            "lattice": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "positions": [[0, 0, 0]] * len(species_at_sites)}


def test_substitution_composition_and_selection():
    sysd = {"analog": ["Fe", "H", "Mg"], "map": {"Fe": "Ir", "H": "H", "Mg": "Mg"}, "nSubs": 1, "score": 1}
    r1 = _rec("mp-1", "Mg2FeH6", ["Mg", "Mg", "Fe"] + ["H"] * 6)
    r2 = _rec("mp-2", "Mg2FeH5", ["Mg", "Mg", "Fe"] + ["H"] * 5, ehull=0.02)
    r3 = _rec("mp-3", "MgH2", ["Mg", "H", "H"])                      # not full-system: ignored
    r4 = _rec("mp-4", "Mg2FeH5", ["Mg", "Mg", "Fe"] + ["H"] * 5, ehull=0.5)   # above prototype cutoff
    g = HC.substitute_record(r1, sysd["map"])
    assert Composition(g["formula"]) == Composition("Mg2IrH6") and g["subst"] == "Fe->Ir;" and g["elements"] == ["H", "Ir", "Mg"]
    by = [(sysd, [r4, r3, r2, r1])]
    sel = HC.select_generated(by, ["Mg", "Ir", "H"], known_formulas=set(), exclude_formula="Mg2IrH6")
    assert [Composition(s["formula"]) for s in sel] == [Composition("Mg2IrH5")]                # candidate's own formula excluded
    assert sel == HC.select_generated(list(reversed(by)), ["H", "Ir", "Mg"], set(), "Mg2IrH6")
    assert HC.select_generated(by, ["Mg", "Ir", "H"], {Composition("Mg2IrH5").reduced_formula}) == [g]   # MP-known formula skipped
    assert len(HC.select_generated(by, ["Mg", "Ir", "H"], set(), max_generated=1)) == 1


def test_needs_completion():
    assert HC.needs_completion(["H", "Ir", "Mg"], ["MgH2", "Ir", "Mg", "H2"], 0.0)[0]
    assert HC.needs_completion(["B", "Mg"], ["MgB2", "MgB4", "B", "Mg"], -100.0)[0]
    assert not HC.needs_completion(["B", "Mg"], ["MgB2", "MgB4", "B", "Mg"], 5.0)[0]
    assert not HC.needs_completion(["Mg"], ["Mg"], -100.0)[0]


# ---------------------------------------------------------------- metastable band and verdicts
LIM = {"hydride": 100.0, "bc-framework": 400.0, "other": 150.0}


def test_material_family():
    assert material_family("Mg2IrH6") == "hydride"
    assert material_family("SrB3C3") == "bc-framework"
    assert material_family("MgB2") == "other" and material_family("Fe3C") == "other"


def test_stage1_verdict_v2_thresholds():
    assert stage1_verdict_v2(50.0, 0, "Mg2IrH6", LIM)[0] == "ml_stable"
    assert stage1_verdict_v2(50.1, 0, "Mg2IrH6", LIM)[0] == "ml_metastable"
    assert stage1_verdict_v2(100.0, 0, "Mg2IrH6", LIM)[0] == "ml_metastable"
    assert stage1_verdict_v2(100.1, 0, "Mg2IrH6", LIM)[0] == "refuted"
    assert stage1_verdict_v2(357.0, 0, "SrB3C3", LIM)[0] == "ml_metastable"
    assert stage1_verdict_v2(357.0, 0, "MgB2", LIM)[0] == "refuted"
    assert stage1_verdict_v2(10.0, 1, "SrB3C3", LIM)[0] == "refuted"        # imaginary modes always refute
    for st in ("ml_stable", "ml_metastable", "refuted"):
        assert len(stage1_verdict_v2({"ml_stable": 1, "ml_metastable": 300, "refuted": 900}[st], 0, "SrB3C3", LIM)[1]) <= 40


def test_v2_without_calibration_equals_live_verdict():
    flat = {"hydride": 50.0, "bc-framework": 50.0, "other": 50.0}
    for e in (0.0, 25.0, 50.0, 50.1, 80.0, 400.0, 5000.0):
        for n in (0, 1, 3):
            for f in ("Mg2IrH6", "SrB3C3", "MgB2"):
                assert stage1_verdict_v2(e, n, f, flat)[0] == stage1_verdict(e, n)[0]


def test_live_verdict_unchanged():
    assert stage1_verdict(0, 0)[0] == "ml_stable"
    assert stage1_verdict(50, 0)[0] == "ml_stable"
    assert stage1_verdict(50.1, 0)[0] == "refuted"
    assert stage1_verdict(60, 0)[0] == "refuted"      # metastable band never leaks into the live verdict
    assert stage1_verdict(10, 1)[0] == "refuted"


def test_candidate_duplicates_dropped_lower_polymorph_kept():
    from pymatgen.analysis.phase_diagram import PDEntry
    c = Composition("Mg2IrH6")
    same = PDEntry(c, -3.9691 * 9, name="gen:a")
    lower = PDEntry(c, -4.0 * 9, name="gen:b")
    other = PDEntry(Composition("Mg2IrH5"), -3.96 * 8, name="gen:c")
    kept = HC.drop_candidate_duplicates([same, lower, other], c, -3.96915)
    assert [e.name for e in kept] == ["gen:b", "gen:c"]
    recs = HC.mark_duplicates([{"name": "gen:a", "e_per_atom": -3.9691}, {"name": "gen:b", "e_per_atom": -4.0}], kept)
    assert recs[0]["dropped"] == "duplicate of the candidate" and not recs[1].get("dropped")
