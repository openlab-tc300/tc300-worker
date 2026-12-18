"""Hydride thermodynamics beyond the static 0 K hull ("ML-computed, approximate — not DFT").

Two extra hulls are REPORTED next to the static one (they do not change the verdict, see below):

* ZPE hull (0 K): harmonic zero-point energy added to the candidate and to every phase on the static hull
  (phonons from the same ML model); hydrogen is H2 gas with its experimental zero-point energy.
* 300 K hull: harmonic vibrational free energy F_vib(300 K) for the solids; hydrogen is H2 gas at 300 K and
  1 atm, mu_H2 = E_static(H2) + ZPE + [H(T) - H(0)] - T S(T) + kT ln(p / 1 bar), from NIST-JANAF.

Approximation (documented): only phases on the static hull get phonons; phases above it keep their static
energy. Vibrational terms are tens of meV/atom for hydrides and partly cancel between candidate and
products, so a phase far above the static hull cannot reach the corrected hull; a phase within a few tens
of meV could, and is then missed (its correction would only lower the corrected hull: we under-, never
over-state the instability of the candidate from this source).

Why report-only: the stability probability is calibrated on static DFT hull distances (Materials Project),
and the literature thresholds (e.g. Mg2IrH6 about +60 meV/atom) are static too. Mixing ZPE into the verdict
would double count.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

EV_PER_KJMOL = 1.0 / 96.48533212           # 1 eV = 96.485 kJ/mol
KB_EV = 8.617333262e-5                     # Boltzmann constant, eV/K
H_EV_S = 4.135667696e-15                   # Planck constant, eV s
P_STD_ATM = 1.0 / 1.01325                  # JANAF standard state is 1 bar = 0.98692 atm

# NIST-JANAF Thermochemical Tables (M. W. Chase, J. Phys. Chem. Ref. Data, Monograph 9, 1998), table for
# H2 (ref. state, ideal gas, 1 bar): T (K) -> (S° in J/mol/K, H°(T) - H°(0) in kJ/mol).
# H°(298.15) - H°(0) = 8.467 kJ/mol; H°(300) - H°(298.15) = 0.053 kJ/mol.
JANAF_H2 = {298.15: (130.680, 8.467), 300.0: (130.858, 8.520)}
# Zero-point energy of H2 from the spectroscopic constants (Huber & Herzberg 1979, NIST Chemistry WebBook):
# omega_e = 4401.21 cm^-1, omega_e x_e = 121.34 cm^-1 -> G(0) = omega_e/2 - omega_e x_e/4 = 2170.3 cm^-1.
ZPE_H2_EV = (4401.21 / 2 - 121.34 / 4) * 1.239841984e-4     # = 0.2691 eV per molecule

THERMO_TEMPS = (0.0, 300.0)


def mu_h2_offset(T: float, p_atm: float = 1.0) -> float:
    """Chemical potential of H2 gas minus its static (frozen-nuclei) energy, eV per molecule.
    T = 0: just the zero-point energy. T must be 0 or a tabulated JANAF temperature."""
    if T == 0:
        return ZPE_H2_EV
    S, dH = JANAF_H2[float(T)]
    return (ZPE_H2_EV + dH * EV_PER_KJMOL - T * S * 1e-3 * EV_PER_KJMOL
            + KB_EV * T * math.log(p_atm / P_STD_ATM))


def harmonic_zpe(freqs_thz, weights=None) -> float:
    """Zero-point energy per cell (eV) from a q-mesh: sum over modes of h nu / 2, q-weighted average.
    Imaginary (negative) frequencies are left out."""
    f = np.asarray(freqs_thz, dtype=float)
    w = np.ones(len(f)) if weights is None else np.asarray(weights, dtype=float)
    per_q = np.where(f > 0, 0.5 * H_EV_S * f * 1e12, 0.0).sum(axis=1)
    return float((per_q * w).sum() / w.sum())


def vib_terms(ph, natoms: int) -> dict:
    """ZPE and F_vib(300 K) per atom (eV) from a phonopy object whose mesh has been run.
    Modes below 0.1 THz (acoustic near Gamma, imaginary ones) are ignored."""
    ph.run_thermal_properties(temperatures=list(THERMO_TEMPS), cutoff_frequency=0.1)
    tp = ph.get_thermal_properties_dict()
    n = len(ph.primitive) if getattr(ph, "primitive", None) is not None else natoms   # phonopy's cell
    f = np.asarray(tp["free_energy"]) * EV_PER_KJMOL / n            # kJ/mol per primitive cell -> eV/atom
    return {"zpe": float(f[0]), "f300": float(f[1])}


# ---------------------------------------------------------------- corrected hulls
NEAR_HULL_MEV = 30.0    # static distance up to which a competitor gets phonons and stays on the corrected hull


def corrected_hulls(cand_comp, e_cand: float, vib_cand: dict, refs, vib_of) -> dict:
    """refs: PDEntries of the static hull. vib_of(entry) -> {'zpe','f300'} eV/atom or None.
    Returns signed distances (meV/atom) to the ZPE (0 K) hull and the 300 K / 1 atm hull.
    Phases within NEAR_HULL_MEV of the static hull get their own vibrational energy. Every other compound is left
    out: kept without a correction, it would undercut its corrected neighbours (a hydride's zero-point energy is
    ~130 meV/atom) and push the candidate far too high."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from .corrections import correct_hull
    # O or F: MP2020 corrections, as in the static hull. Hydrides without them stay uncorrected here: the hydrogen
    # correction was fitted to measured 298 K enthalpies, so adding it to ZPE and H2-gas terms would count them twice.
    if {el.symbol for el in cand_comp.elements} & {"O", "F"}:
        c0, refs = correct_hull(PDEntry(cand_comp, e_cand * cand_comp.num_atoms), refs)
        e_cand = c0.energy_per_atom
    pd = PhaseDiagram(refs)
    near = {id(e) for e in refs if e in pd.stable_entries or 1000 * pd.get_e_above_hull(e) <= NEAR_HULL_MEV}
    out, n_ph, missing = {}, 0, []
    vibs = {}
    for e in refs:
        if [el.symbol for el in e.composition.elements] == ["H"]:
            continue
        if id(e) in near:
            v = vib_of(e)
            if v is None:
                missing.append(e.composition.reduced_formula)
            else:
                vibs[id(e)] = v
                n_ph += 1
    for label, key, T in (("Zpe", "zpe", 0.0), ("300K", "f300", 300.0)):
        h_off = mu_h2_offset(T) / 2.0                              # per H atom
        new = []
        for e in refs:
            n = e.composition.num_atoms
            if [el.symbol for el in e.composition.elements] == ["H"]:
                new.append(PDEntry(e.composition, e.energy + n * h_off, name=e.name))
            elif id(e) in vibs:
                new.append(PDEntry(e.composition, e.energy + n * vibs[id(e)][key], name=e.name))
            elif len(e.composition.elements) == 1 and id(e) in near:
                new.append(e)                                      # an element without phonons: keep the corner
        cand = PDEntry(cand_comp, (e_cand + vib_cand[key]) * cand_comp.num_atoms, name="candidate")
        pdc = PhaseDiagram(new)
        decomp, dist = pdc.get_decomp_and_e_above_hull(cand, allow_negative=True)
        out[f"eHull{label}MeV"] = round(max(0.0, dist * 1000), 1)
        out[f"hullDist{label}MeV"] = round(dist * 1000, 1)
        out[f"decomp{label}"] = sorted(f"{d.composition.reduced_formula}" for d in decomp)
    out.update({"nPhononCompetitors": n_ph, "noPhonons": missing,
                "zpeCandMeVPerAtom": round(1000 * vib_cand["zpe"], 1),
                "fvib300CandMeVPerAtom": round(1000 * vib_cand["f300"], 1),
                "muH2_300K_offset_eV": round(mu_h2_offset(300.0), 4),
                "note": "harmonic, ML phonons; phases within 30 meV/atom of the static hull; H2 gas from NIST-JANAF"})
    return out


def entry_structure(entry, elements, cache_dir: Path, model_cache: str):
    """Structure of a reference entry: an MP record (name = MP id) or a generated competitor ('gen:')."""
    from pymatgen.core import Structure
    from .pipeline import MAX_REF_SITES
    from .references import fetch_chemsys, to_structure
    name = str(entry.name)
    if name.startswith("gen:"):
        _, proto, subst = name.split(":", 2)
        for f in sorted((Path(cache_dir) / "generated" / model_cache).glob(f"{proto}_*.json")):
            d = json.loads(f.read_text())
            if d.get("subst") == subst and d.get("relaxedCif") and \
                    d.get("formula") == entry.composition.reduced_formula:
                return Structure.from_str(d["relaxedCif"], fmt="cif")
        return None
    syms = sorted({el.symbol for el in entry.composition.elements})
    for els in (sorted(elements), syms):
        for r in fetch_chemsys(els, Path(cache_dir), max_nsites=MAX_REF_SITES):
            if r["id"] == name:
                return to_structure(r)
    return None


def make_vib_of(calc, model_key_: str, elements, cache_dir: Path, log):
    """Cached vib_of(entry) for corrected_hulls: relax the phase again (space group kept), phonons, F_vib."""
    from .pipeline import MODELS, phonons, relax
    m = MODELS[model_key_]
    tdir = Path(cache_dir) / "thermo" / m["cache"]
    tdir.mkdir(parents=True, exist_ok=True)

    def vib_of(entry):
        key = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(entry.name))[:120]
        f = tdir / f"{key}_{entry.composition.reduced_formula}.json"
        if f.exists():
            d = json.loads(f.read_text())
            return d.get("vib")
        t = time.time()
        s = entry_structure(entry, elements, cache_dir, m["cache"])
        d = {"name": str(entry.name), "formula": entry.composition.reduced_formula}
        if s is None:
            d["vib"] = None
            d["why"] = "structure not found"
        else:
            atoms, _, _ = relax(s, calc)
            res, ph = phonons(atoms, calc, return_ph=True, subtract_residual=m["subtract_residual"])
            d["vib"] = vib_terms(ph, len(atoms))
            d["imaginaryModes"] = res["imaginaryModes"]
            d["supercell"] = res["supercell"]
        d["seconds"] = round(time.time() - t, 1)
        f.write_text(json.dumps(d))
        log(f"    phonons of competitor {d['formula']} ({d['seconds']} s)")
        return d["vib"]
    return vib_of
