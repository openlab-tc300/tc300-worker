"""Hull completion: hypothetical competitors for chemical systems that Materials Project barely covers.

Why: E_hull is only as good as the list of competing phases. Mg-Ir-H has no ternary in MP, so the
seed Mg2IrH6 sat 265 meV/atom BELOW the reference hull ("E_hull = 0" only meant "no competitor").

How (deterministic, bounded, cached):
1. Trigger (`needs_completion`): the candidate has >= 3 elements and MP lists fewer than
   MIN_FULL_SYSTEM_PHASES phases containing all of its elements, OR the candidate is more than
   FAR_BELOW_MEV below the MP-only hull.
2. Analogue systems (`analog_systems`): each non-framework element is swapped for chemically similar
   ones (same group, or neighbouring group; alkali <-> alkaline earth); framework elements
   (H, B, C, N, O, ...) are kept. E.g. Mg-Ir-H -> Mg-Fe-H, Mg-Co-H, Na-Rh-H, K-Pt-H, Ca-Ir-H ...
3. Prototypes: MP compounds (OPTIMADE, no account) that contain all elements of an analogue system,
   within PROTO_EHULL_CUTOFF_EV of MP's own hull, <= MAX_PROTO_SITES sites.
4. Substitute back (Fe -> Ir, ...), rescale the volume by the ratio of summed atomic-radius cubes,
   relax with the SAME ML potential and settings as the candidate (space group kept), and add to the
   hull as clearly labelled "hypothetical competitors" (`gen:` names). At most MAX_GENERATED per system.
   Unconverged relaxations are kept (their energy is an upper bound, so they can only make the hull
   less strict, never stricter than it should be); exploded or collapsed structures are dropped.

These competitors are NOT known compounds; they make the hull more complete, not exact.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path

MIN_FULL_SYSTEM_PHASES = 3
FAR_BELOW_MEV = 30.0
MAX_GENERATED = 30
MAX_ANALOG_SYSTEMS = 48
MAX_SUBS_PER_ELEMENT = 8
PROTO_EHULL_CUTOFF_EV = 0.10
MAX_PROTO_SITES = 40
VOLUME_SCALE_CLAMP = (0.5, 2.0)

# Anion / framework elements are never swapped (they define the structure type's chemistry).
FRAMEWORK = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "Te", "I", "As", "Ge"}
_EXCLUDED = {"Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "He", "Ne", "Ar", "Kr", "Xe"}


def _allowed(el) -> bool:
    return (el.Z <= 83 and el.symbol not in _EXCLUDED and not el.is_noble_gas
            and not (el.is_lanthanoid and el.symbol != "La") and not el.is_actinoid)


def similar_elements(symbol: str) -> list[str]:
    """Chemically similar substitutes, closest first. Deterministic."""
    from pymatgen.core import Element
    x = Element(symbol)
    if symbol in FRAMEWORK:
        return []
    pool = [e for e in (Element.from_Z(z) for z in range(1, 84)) if _allowed(e) and e.symbol != symbol
            and e.symbol not in FRAMEWORK]
    g, row = x.group, x.row
    scored = []
    for e in pool:
        dg, dr = abs(e.group - g), abs(e.row - row)
        if x.group in (1, 2) and e.group in (1, 2):
            if dg == 0 and e.symbol != "H":
                scored.append((dr, 0, e.Z, e.symbol))
            elif dg == 1 and dr <= 1:
                scored.append((dr + 2, 1, e.Z, e.symbol))
        elif x.is_transition_metal and e.is_transition_metal:
            if dg == 0:
                scored.append((dr, 0, e.Z, e.symbol))
            elif dg == 1:
                scored.append((dr + 1, 1, e.Z, e.symbol))
        elif x.group >= 13 and e.group >= 13 and not x.is_transition_metal:
            if dg == 0 and dr <= 1:
                scored.append((dr, 0, e.Z, e.symbol))
    return [s for *_, s in sorted(scored)][:MAX_SUBS_PER_ELEMENT]


def analog_systems(elements: list[str], max_systems: int = MAX_ANALOG_SYSTEMS) -> list[dict]:
    """[{'analog': sorted analogue elements, 'map': {analog_el: original_el}, 'nSubs', 'score'}]."""
    els = sorted(elements)
    options = [[(e, 0)] + [(s, i + 1) for i, s in enumerate(similar_elements(e))] for e in els]
    out = []
    for combo in itertools.product(*options):
        analog = [c[0] for c in combo]
        if analog == els or len(set(analog)) != len(analog):
            continue
        n_subs = sum(1 for a, e in zip(analog, els) if a != e)
        score = sum(c[1] for c in combo)
        out.append({"analog": sorted(analog), "map": {a: e for a, e in zip(analog, els)},
                    "nSubs": n_subs, "score": score})
    out.sort(key=lambda d: (d["nSubs"], d["score"], d["analog"]))
    return out[:max_systems]


def substitute_record(rec: dict, mapping: dict) -> dict:
    """Swap species of an MP OPTIMADE record (dict as in references.fetch_chemsys). Pure function."""
    from pymatgen.core import Composition
    species = {name: mapping.get(sym, sym) for name, sym in rec["species"].items()}
    syms = [species[s] for s in rec["species_at_sites"]]
    comp = Composition(" ".join(syms))
    return {"protoId": rec["id"], "protoFormula": Composition(rec["formula"]).reduced_formula,
            "protoEhull": rec["ehull"], "formula": comp.reduced_formula, "lattice": rec["lattice"],
            "positions": rec["positions"], "species_at_sites": rec["species_at_sites"],
            "species": species, "elements": sorted(set(syms)), "nsites": rec["nsites"],
            "subst": "".join(f"{k}->{v};" for k, v in sorted(mapping.items()) if k != v)}


def select_generated(by_system: list[tuple[dict, list[dict]]], target_elements: list[str],
                     known_formulas: set[str], exclude_formula: str | None = None,
                     max_generated: int = MAX_GENERATED) -> list[dict]:
    """Choose prototypes to generate. Pure and deterministic.

    by_system: [(analog_system_dict, MP records in that analogue chemical system)].
    One per new reduced formula first (best prototype), then extra polymorphs, up to max_generated.
    Formulas MP already has in the real system are skipped (MP's real structure is used instead).
    """
    from pymatgen.core import Composition
    target = sorted(target_elements)
    excl = Composition(exclude_formula).reduced_formula if exclude_formula else None
    cands = {}
    for sysd, recs in by_system:
        full = sorted(sysd["analog"])
        for r in recs:
            if sorted(r["elements"]) != full or r["ehull"] > PROTO_EHULL_CUTOFF_EV or r["nsites"] > MAX_PROTO_SITES:
                continue
            g = substitute_record(r, sysd["map"])
            if g["elements"] != target or g["formula"] in known_formulas or g["formula"] == excl:
                continue
            key = (g["formula"], g["protoFormula"], g["nsites"])
            rank = (sysd["nSubs"], sysd["score"], round(r["ehull"], 4), r["nsites"], r["id"])
            if key not in cands or rank < cands[key][0]:
                cands[key] = (rank, g)
    ordered = sorted(cands.values(), key=lambda t: (t[0], t[1]["formula"]))
    first, rest, seen = [], [], set()
    for rank, g in ordered:
        (rest if g["formula"] in seen else first).append(g)
        seen.add(g["formula"])
    return (first + rest)[:max_generated]


def needs_completion(elements: list[str], ref_formulas: list[str], dist_mev: float) -> tuple[bool, str]:
    from pymatgen.core import Composition
    if len(elements) < 2:
        return False, "single element"
    n_full = sum(1 for f in ref_formulas if len(Composition(f).elements) == len(elements))
    if len(elements) >= 3 and n_full < MIN_FULL_SYSTEM_PHASES:
        return True, f"MP has {n_full} phase(s) with all {len(elements)} elements"
    if dist_mev < -FAR_BELOW_MEV:
        return True, f"candidate {dist_mev:.0f} meV/atom below the MP hull"
    return False, f"MP has {n_full} full-system phase(s), candidate not far below the hull"


def _scaled_structure(g: dict):
    from pymatgen.core import Element, Lattice, Structure
    # prototype symbol for each new symbol, recovered from the "Fe->Ir;" substitution string
    back = {new: old for old, new in (p.split("->") for p in g["subst"].split(";") if p)}
    s = Structure(Lattice(g["lattice"]), [g["species"][n] for n in g["species_at_sites"]], g["positions"],
                  coords_are_cartesian=True)

    def r3(sym):
        r = Element(sym).atomic_radius or Element(sym).atomic_radius_calculated or 1.5
        return float(r) ** 3
    new = sum(r3(sp.symbol) for sp in s.species)
    old = sum(r3(back.get(sp.symbol, sp.symbol)) for sp in s.species)
    f = min(max(new / old, VOLUME_SCALE_CLAMP[0]), VOLUME_SCALE_CLAMP[1])
    s.scale_lattice(s.volume * f)
    return s, f


def _gen_key(g: dict, model: str) -> str:
    from .pipeline import FMAX, MAX_STEPS, SYMPREC
    h = hashlib.sha256(json.dumps([g["protoId"], g["lattice"], g["positions"], g["species_at_sites"],
                                   sorted(g["species"].items()), model, FMAX, MAX_STEPS, SYMPREC]).encode())
    return f"{g['protoId']}_{g['formula']}_{h.hexdigest()[:12]}"


def generated_entries(elements: list[str], known_formulas: set[str], calc, model: str, cache_dir: Path, log,
                      exclude_formula: str | None = None, max_generated: int = MAX_GENERATED):
    """Returns (PDEntries, records) for hypothetical competitors in the candidate's chemical system."""
    import numpy as np
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Composition
    from pymatgen.io.ase import AseAtomsAdaptor
    from .pipeline import relax
    from .references import ReferenceError_, fetch_full_system
    by_system = []
    for sysd in analog_systems(elements):
        try:
            recs = fetch_full_system(sysd["analog"], cache_dir, max_nsites=MAX_PROTO_SITES)
        except ReferenceError_:
            continue
        by_system.append((sysd, recs))
    chosen = select_generated(by_system, elements, known_formulas, exclude_formula, max_generated)
    gdir = Path(cache_dir) / "generated" / model
    gdir.mkdir(parents=True, exist_ok=True)
    entries, records = [], []
    for g in chosen:
        f = gdir / f"{_gen_key(g, model)}.json"
        if f.exists():
            d = json.loads(f.read_text())
        else:
            t = time.time()
            s, scale = _scaled_structure(g)
            d = {"formula": g["formula"], "protoId": g["protoId"], "protoFormula": g["protoFormula"],
                 "protoEhullMeV": round(1000 * g["protoEhull"], 1), "subst": g["subst"], "volumeScale": round(scale, 3)}
            try:
                atoms, e, conv = relax(s, calc)
                rs = AseAtomsAdaptor.get_structure(atoms)
                dm = rs.distance_matrix + np.eye(len(rs)) * 100 if len(rs) > 1 else np.array([[100.0]])
                bad = None
                if rs.volume / s.volume > 3.0:
                    bad = "expanded > 3x"
                elif rs.volume / s.volume < 0.33:
                    bad = "collapsed < 1/3 volume"
                elif dm.min() < 0.5:
                    bad = f"atoms closer than 0.5 A ({dm.min():.2f})"
                d.update({"e_per_atom": e, "converged": conv, "dropped": bad, "natoms": len(atoms),
                          "relaxedCif": rs.to(fmt="cif")})
            except Exception as ex:  # noqa: BLE001
                d.update({"e_per_atom": None, "converged": False, "dropped": f"relax failed ({type(ex).__name__})"})
            d["seconds"] = round(time.time() - t, 1)
            f.write_text(json.dumps(d))
            log(f"    generated competitor {g['formula']} from {g['protoId']} {g['protoFormula']} [{g['subst']}]"
                f" ({d['seconds']} s){' DROPPED: ' + d['dropped'] if d.get('dropped') else ''}")
        rec = {k: v for k, v in d.items() if k != "relaxedCif"}
        rec["name"] = f"gen:{d['protoId']}:{d['subst']}"
        records.append(rec)
        if d.get("e_per_atom") is not None and not d.get("dropped"):
            comp = Composition(d["formula"])
            entries.append(PDEntry(comp, d["e_per_atom"] * comp.num_atoms, name=rec["name"]))
    return entries, records


DUPLICATE_TOL_EV = 0.002


def drop_candidate_duplicates(entries, cand_comp, cand_e_per_atom: float, tol: float = DUPLICATE_TOL_EV):
    """Remove generated entries with the candidate's reduced formula and (within tol eV/atom) its energy:
    they are the candidate's own structure reached from another prototype. Lower polymorphs are kept."""
    rf = cand_comp.reduced_formula
    return [e for e in entries if not (e.composition.reduced_formula == rf
                                       and abs(e.energy_per_atom - cand_e_per_atom) < tol)]


def mark_duplicates(records: list[dict], kept_entries) -> list[dict]:
    names = {e.name for e in kept_entries}
    for r in records:
        if r.get("e_per_atom") is not None and not r.get("dropped") and r["name"] not in names:
            r["dropped"] = "duplicate of the candidate"
    return records


def hull_confidence(n_mp: int, n_mp_full: int, n_gen: int, dist_mp: float, dist_completed: float | None,
                    gen_on_hull: list[str]) -> dict:
    """Summary of how much the hull can be trusted (written to provenance)."""
    warn = []
    if dist_mp < -FAR_BELOW_MEV:
        warn.append(f"candidate {dist_mp:.0f} meV/atom below the MP-only hull: competitors probably missing")
    if dist_completed is not None and dist_completed < -FAR_BELOW_MEV:
        warn.append(f"still {dist_completed:.0f} meV/atom below the completed hull: treat E_hull as unreliable")
    if dist_completed is None:
        level = "low" if dist_mp < -FAR_BELOW_MEV else ("high" if n_mp_full >= MIN_FULL_SYSTEM_PHASES or n_mp_full == n_mp else "medium")
    else:
        level = "low" if dist_completed < -FAR_BELOW_MEV else "medium"
    d = {"level": level, "nMPPhases": n_mp, "nMPFullSystem": n_mp_full, "nGenerated": n_gen,
         "distMPHullMeV": round(dist_mp, 1),
         "distCompletedHullMeV": None if dist_completed is None else round(dist_completed, 1),
         "generatedOnHull": gen_on_hull[:6], "warnings": warn}
    d["summary"] = (f"{level}: MP {n_mp} (full-system {n_mp_full}) + generated {n_gen}; MP-hull dist {dist_mp:+.0f}"
                    + ("" if dist_completed is None else f", completed {dist_completed:+.0f}") + " meV/atom")[:200]
    return d
