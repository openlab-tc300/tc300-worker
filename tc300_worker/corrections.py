"""Materials Project 2020 energy corrections for hulls that contain oxygen, fluorine or hydrogen.

The ML models learned raw MP energies. MP computes Co, Cr, Fe, Mn, Mo, Ni, V and W with DFT+U in oxides and
fluorides and without U elsewhere; the two are only comparable after the MP2020 corrections (2.256 eV per Fe).
Without them an iron oxide looks hundreds of meV/atom too unstable (NdFeAsO, 2026-12-16).

Hydrogen: MP adds -0.179 eV per H to compounds where H is the anion (not to H2 gas). Its rule takes H as the anion
when a charge-balanced formula exists or when H is the most electronegative element. Ir, Pd, Ru and Os tie with H
(2.20) and Rh, Pt and Au beat it, so compounds like Ca2IrH6 get the correction or not depending on the order the
elements are written in, while their neighbours always get it: a false step of up to 100 meV/atom. Here every H in a
compound gets it unless the compound holds a nonmetal more electronegative than H (then MP's own rule decides). See
benchmark/hydrogen_correction.md.

Applied to the candidate and to every competitor, and only when the chemical system contains O, F or H: the other
families keep the uncorrected hulls their calibration was fitted on.
"""
from __future__ import annotations

# U values (eV) MP uses when O or F is present
MP_U = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}
LABEL = "MP2020 corr."
_SCHEME = None
NONMETALS_ABOVE_H = {"C", "N", "O", "F", "S", "Cl", "Se", "Br", "I"}


def needs_corrections(entries_or_comps) -> bool:
    for e in entries_or_comps:
        comp = getattr(e, "composition", e)
        if {el.symbol for el in comp.elements} & {"O", "F", "H"}:
            return True
    return False


def oxide_kind(structure) -> str:
    """'oxide', 'peroxide', 'superoxide', 'ozonide', 'hydroxide' or 'None' from the O-O / O-H distances."""
    from pymatgen.analysis.structure_analyzer import oxide_type
    return oxide_type(structure)


def correction_ev(comp, kind: str | None = None) -> float:
    """MP2020 correction (eV) for this composition's number of atoms."""
    global _SCHEME
    if len(comp.elements) < 2:
        return 0.0
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedEntry
    if _SCHEME is None:
        _SCHEME = MaterialsProject2020Compatibility(check_potcar=False)
    els = {el.symbol for el in comp.elements}
    hub = {el: (MP_U.get(el, 0.0) if els & {"O", "F"} else 0.0) for el in els}
    use_u = any(hub.values())
    data = {"oxide_type": kind or "oxide"} if "O" in els else {}
    if "H" in els and not els & NONMETALS_ABOVE_H:
        try:
            guess = comp.oxi_state_guesses(max_sites=-20)
        except ValueError:
            guess = ()
        data["oxidation_states"] = {**(dict(guess[0]) if guess else {}), "H": -1.0}
    entry = ComputedEntry(comp, 0.0, data=data, parameters={
        "run_type": "GGA+U" if use_u else "GGA", "is_hubbard": use_u, "hubbards": hub if use_u else {}})
    out = _SCHEME.process_entries([entry], verbose=False)
    if not out:
        raise ValueError(f"no MP2020 correction for {comp.formula}")
    return float(out[0].correction)


def correct_entry(entry):
    """PDEntry with the correction added. Its attribute holds the oxide kind, when known."""
    from pymatgen.analysis.phase_diagram import PDEntry
    kind = entry.attribute if isinstance(entry.attribute, str) else None
    return PDEntry(entry.composition, entry.energy + correction_ev(entry.composition, kind),
                   name=entry.name, attribute=entry.attribute)


def correct_hull(cand, refs):
    """(candidate, refs) ready for one phase diagram: corrected if the system has O, F or H, else unchanged."""
    if not needs_corrections([cand, *refs]):
        return cand, refs
    return correct_entry(cand), [correct_entry(e) for e in refs]


def reference_unreliable(comp) -> str | None:
    """Reason when MP's own DFT is known to misjudge the family, so no hull verdict would be honest.

    Iron oxypnictides and oxychalcogenides (the LaFeAsO family): MP puts LaFeAsO and NdFeAsO 172 and 281 meV/atom
    above the hull, yet both are made in the lab (benchmark/oxide_correction_effect.md). Phosphates, sulfates and the
    like have more O than P/S and are not affected."""
    n = comp.get_el_amt_dict()
    soft = sum(n.get(x, 0) for x in ("P", "As", "Sb", "S", "Se", "Te"))
    hard = n.get("O", 0) + n.get("F", 0)
    if n.get("Fe") and hard and soft >= hard:
        return "iron oxypnictide/oxychalcogenide: the reference DFT (GGA+U) wrongly calls this family unstable"
    return None
