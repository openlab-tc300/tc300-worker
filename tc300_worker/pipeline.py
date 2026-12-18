"""Stage 1: ML stability screen.  "ML-computed, approximate — not DFT".

1. Parse the candidate's CIF (no CIF, broken CIF, disordered CIF or formula mismatch -> skip).
2. Relax at 0 GPa with a universal ML interatomic potential (MACE-MP-0), keeping the space group.
3. E_hull: relax competing phases from Materials Project (OPTIMADE) with the same potential,
   build the convex hull with pymatgen, measure the candidate's distance above it.
4. Phonons: phonopy finite displacements with the same potential; count imaginary modes on a
   Gamma-centred q-mesh, ignoring anything weaker than IMAG_TOL_THZ (numerical noise).
5. Tc is NOT computed.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .weights import checked_weights
from .model import cif_sha256, stage1_verdict, stage1_verdict_v2, stored_numbers
from .references import fetch_chemsys, select_references, to_structure

# ---- documented settings (also written into the provenance record) ----
# ML interatomic potentials the worker can use. The key is what Settings.model holds; "cache" names the
# on-disk cache folder of relaxed reference phases (kept identical to the earlier versions so old caches
# stay valid); "label" is written to provenance (the anti-cheating re-run recognises the model from it).
# Primary since 2026-12-12 (REVIEW-FIXES-REPORT.md): Orb v3 conservative-inf-mpa (Matbench Discovery
# F1 0.906, kappa_SRME 0.210; MACE-MPA-0 0.852 / 0.412; MACE-MP-0 0.669 / 0.682).
MODELS = {
    "orb-v3": {"kind": "orb", "name": "orb-v3-conservative-inf-mpa", "cache": "orb-v3-conservative-inf-mpa-nn500",
               "label": "Orb v3 orb-v3-conservative-inf-mpa", "subtract_residual": True,
               "licence": "Apache-2.0 (code and weights)", "training": "MPtrj + Alexandria"},
    "mace-mpa-0": {"kind": "mace", "name": "medium-mpa-0", "cache": "medium-mpa-0",
                   "label": "MACE-MPA-0 medium-mpa-0", "subtract_residual": True,
                   "licence": "MIT", "training": "MPtrj + sAlex"},
    "mace-mp-0b3": {"kind": "mace", "name": "medium-0b3", "cache": "medium-0b3",   # legacy (Stage 1 until 2026-12-12)
                    "label": "MACE-MP medium-0b3", "subtract_residual": False,
                    "licence": "MIT", "training": "MPtrj"},
}
# Orb in "float32-highest": about 15x faster than float64 on a gaming GPU; on a 108-atom H3S cell the energy differs by
# 0.0001 meV/atom and forces by 0.005 meV/A (checked 2026-12-16). Do not use "float32-high": 1.5 meV/A force error.
ORB_PRECISION = "float32-highest"
# Orb's adapter keeps only 120 neighbours per atom by default. Dense cells have more within 6 A (H3S: 134), and which
# equidistant neighbours were dropped changed from call to call, so the same input gave slightly different phonons
# (H3Sc lowest mode -6.1 to -6.9 THz). 500 is never reached by a physical crystal: results repeat.
ORB_MAX_NEIGHBORS = 500
PRIMARY_MODEL = "orb-v3"
LEGACY_MODEL = "mace-mp-0b3"
MODEL_NAME = MODELS[LEGACY_MODEL]["name"]   # kept for old scripts


def model_key(name: str) -> str:
    """Registry key from a key, a MACE name or a provenance label ('MACE-MP medium-0b3', 'Orb v3 ...')."""
    s = str(name or "")
    if s in MODELS:
        return s
    for k, m in MODELS.items():
        if s == m["name"] or s == m["label"] or m["name"] in s:
            return k
    if "orb" in s.lower():
        return "orb-v3"
    raise ValueError(f"unknown ML model {name!r}")


FMAX = 0.005                       # eV/Å, relaxation force tolerance
MAX_STEPS = 1000
SYMPREC = 1e-3                     # symmetry tolerance during relaxation (FixSymmetry)
PHONON_DISP = 0.01                 # Å, finite displacement
SUPERCELL_LEN = 10.0               # Å, target supercell edge
SUPERCELL_MAX_ATOMS = 250
QMESH_LEN = 30.0                   # phonopy length-based Gamma-centred mesh
IMAG_TOL_THZ = 0.3                 # imaginary frequencies weaker than this are treated as noise
MAX_REF_PHASES = 40
REF_EHULL_CUTOFF_EV = 0.05         # MP phases within 50 meV/atom of MP's own hull are used
MAX_REF_SITES = 60
MAX_CANDIDATE_ATOMS = 60


class Skip(Exception):
    """The candidate cannot be screened honestly (reason is stored in mlSkip)."""


@dataclass
class Settings:
    model: str = PRIMARY_MODEL               # key of MODELS ("mace-mp-0b3" = the legacy Stage-1 model)
    device: str = "auto"
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "tc300-worker")
    exclude_same_composition: bool = False   # validation only
    exclude_ids: tuple = ()                  # validation only: MP ids left out of the reference hull
    hull_completion: bool = True             # generated competitors (verified 2026-12-12; on by user decision)
    tc_estimate: bool | str = False          # True: optional ALIGNN2 mlTcEstimate (local only, never in the verdict); "betenet": also BETE-NET
    soft_mode: bool = True                   # follow imaginary modes to a lower-symmetry child (softmode.py)
    thermo: bool = True                      # hydrides: ZPE and 300 K / H2-gas hulls (thermo.py), report only
    log: callable = print


_CALC = {}


def get_calculator(model: str, device: str):
    """Calculator for a MODELS key (or a legacy MACE name such as 'medium-0b3')."""
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    m = MODELS[model_key(model)]
    key = (m["name"], device)
    if key not in _CALC:
        if m["kind"] == "mace":
            from mace.calculators import mace_mp
            _CALC[key] = mace_mp(model=checked_weights(m["name"]), device=device, default_dtype="float64")
        else:
            import warnings
            from orb_models.forcefield import pretrained
            from orb_models.forcefield.inference.calculator import ORBCalculator
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                orb, adapter = pretrained.ORB_PRETRAINED_MODELS[m["name"]](
                    weights_path=checked_weights(m["name"]), device=device, precision=ORB_PRECISION, compile=False)
            _CALC[key] = ORBCalculator(orb, atoms_adapter=adapter, device=device,
                                       max_num_neighbors=ORB_MAX_NEIGHBORS)
    calc = _CALC[key]
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    return calc, device, dev_name


def model_version(model: str) -> str:
    from importlib.metadata import version
    m = MODELS[model_key(model)]
    if m["kind"] == "mace":
        return f"mace-torch {version('mace-torch')} mace_mp(model='{m['name']}', float64)"
    return f"orb-models {version('orb-models')} {m['name']} ({ORB_PRECISION}, nn{ORB_MAX_NEIGHBORS})"


def package_versions(model: str = LEGACY_MODEL) -> str:
    from importlib.metadata import version
    parts = []
    first = "mace-torch" if MODELS[model_key(model)]["kind"] == "mace" else "orb-models"
    for pkg in (first, "torch", "ase", "pymatgen", "phonopy", "spglib"):
        try:
            parts.append(f"{pkg} {version(pkg)}")
        except Exception:
            parts.append(f"{pkg} ?")
    return "; ".join(parts)


# ---------------------------------------------------------------- structure handling
def parse_cif(cif: str, expected_formula: str | None = None):
    from pymatgen.core import Composition
    from pymatgen.io.cif import CifParser
    import warnings
    if not cif or "_cell_length_a" not in cif:
        raise Skip("no usable CIF (missing or not a crystal structure)")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structs = CifParser.from_str(cif).parse_structures(primitive=True)
    except Exception as e:  # noqa: BLE001
        raise Skip(f"CIF could not be parsed ({type(e).__name__})") from e
    if not structs:
        raise Skip("CIF contains no structure")
    s = structs[0]
    if not s.is_ordered:
        raise Skip("CIF has partial occupancies (disordered); Stage 1 needs an ordered structure")
    if len(s) > MAX_CANDIDATE_ATOMS:
        raise Skip(f"primitive cell has {len(s)} atoms (> {MAX_CANDIDATE_ATOMS})")
    if len(s) > 1:
        dm = s.distance_matrix + np.eye(len(s)) * 100
        if dm.min() < 0.5:
            raise Skip(f"atoms overlap in the CIF (closest pair {dm.min():.2f} Å)")
    if expected_formula:
        try:
            exp = Composition(expected_formula).reduced_formula
        except Exception:  # noqa: BLE001
            exp = None
        if exp and exp != s.composition.reduced_formula:
            raise Skip(f"CIF composition {s.composition.reduced_formula} does not match formula {expected_formula}")
    return s


def relax(structure, calc, fmax=FMAX, steps=MAX_STEPS, symprec=SYMPREC):
    """Relax positions and cell at 0 GPa, keeping the space group. Returns (atoms, energy/atom, converged)."""
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    relax.input_pressure_gpa = float(-atoms.get_stress(voigt=True)[:3].mean() * 160.21766)
    atoms.set_constraint(FixSymmetry(atoms, symprec=symprec))
    filt = FrechetCellFilter(atoms, scalar_pressure=0.0)
    opt = FIRE(filt, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    e = float(atoms.get_potential_energy()) / len(atoms)
    atoms.set_constraint()
    return atoms, e, converged


# ---------------------------------------------------------------- convex hull
def _ref_key(rec: dict, model: str) -> str:
    h = hashlib.sha256(json.dumps([rec["lattice"], rec["positions"], rec["species_at_sites"],
                                   model, FMAX, MAX_STEPS, SYMPREC]).encode()).hexdigest()[:16]
    return f"{rec['id']}_{h}"


def reference_entries(elements, calc, model, cache_dir: Path, log, exclude_formula=None, exclude_ids=()):
    from pymatgen.core import Composition
    from pymatgen.analysis.phase_diagram import PDEntry
    from .corrections import oxide_kind
    recs = fetch_chemsys(elements, cache_dir, max_nsites=MAX_REF_SITES)
    chosen = select_references(recs, elements, max_phases=MAX_REF_PHASES,
                               ehull_cutoff_ev=REF_EHULL_CUTOFF_EV, exclude_formula=exclude_formula)
    chosen = [r for r in chosen if r["id"] not in set(exclude_ids)]
    entries, used = [], []
    rdir = cache_dir / "refs" / model
    rdir.mkdir(parents=True, exist_ok=True)
    for rec in chosen:
        f = rdir / f"{_ref_key(rec, model)}.json"
        if f.exists():
            d = json.loads(f.read_text())
        else:
            t = time.time()
            atoms, e, conv = relax(to_structure(rec), calc)
            d = {"id": rec["id"], "formula": rec["formula"], "e_per_atom": e,
                 "natoms": len(atoms), "converged": conv, "seconds": round(time.time() - t, 1)}
            f.write_text(json.dumps(d))
            log(f"    relaxed reference {rec['id']} {rec['formula']} ({d['seconds']} s)")
        comp = Composition(d["formula"])
        kind = oxide_kind(to_structure(rec)) if "O" in rec["elements"] and len(rec["elements"]) > 1 else None
        entries.append(PDEntry(comp, d["e_per_atom"] * comp.num_atoms, name=d["id"], attribute=kind))
        used.append(d["id"])
    return entries, used, len(recs)


def e_above_hull(cand_comp, cand_e_per_atom, ref_entries, cand_kind=None):
    """Returns (E_above_hull >= 0, signed distance to the reference-only hull), meV/atom. Takes raw model
    energies; systems with O, F or H get the MP2020 corrections here. cand_kind: corrections.oxide_kind."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from .corrections import correct_hull
    cand = PDEntry(cand_comp, cand_e_per_atom * cand_comp.num_atoms, name="candidate", attribute=cand_kind)
    cand, ref_entries = correct_hull(cand, ref_entries)
    pd_refs = PhaseDiagram(ref_entries)
    _, dist = pd_refs.get_decomp_and_e_above_hull(cand, allow_negative=True)
    return max(0.0, dist * 1000.0), dist * 1000.0


# ---------------------------------------------------------------- phonons
def supercell_for(atoms, target_len=SUPERCELL_LEN, max_atoms=SUPERCELL_MAX_ATOMS):
    lengths = atoms.cell.lengths()
    target = target_len
    while True:
        sc = [max(1, math.ceil(target / L)) for L in lengths]
        if len(atoms) * sc[0] * sc[1] * sc[2] <= max_atoms or target <= 6.0:
            return sc
        target -= 0.5


def phonons(atoms, calc, return_ph: bool = False, target_len=SUPERCELL_LEN, max_atoms=SUPERCELL_MAX_ATOMS,
            disp=PHONON_DISP, qmesh_len=QMESH_LEN, supercell=None, subtract_residual=False):
    """Imaginary-mode count on the q-mesh. With return_ph, also the phonopy object (for the Tc estimate).
    The keyword settings default to Stage 1's; Stage 2 passes its own (different supercell, displacement, mesh)."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from ase import Atoms
    unit = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=np.array(atoms.cell),
                        scaled_positions=atoms.get_scaled_positions())
    sc = supercell or supercell_for(atoms, target_len, max_atoms)
    ph = Phonopy(unit, supercell_matrix=np.diag(sc), primitive_matrix=None)
    ph.generate_displacements(distance=disp)
    f0 = 0.0
    if subtract_residual:   # Stage 2: remove the forces left in the undisplaced supercell (relaxation residue)
        p0 = ph.supercell
        a0 = Atoms(p0.symbols, cell=p0.cell, scaled_positions=p0.scaled_positions, pbc=True)
        a0.calc = calc
        f0 = a0.get_forces()
    forces = []
    for s in ph.supercells_with_displacements:
        a = Atoms(s.symbols, cell=s.cell, scaled_positions=s.scaled_positions, pbc=True)
        a.calc = calc
        f = a.get_forces() - f0
        forces.append(f - f.mean(axis=0))   # remove residual net force
    ph.forces = np.array(forces)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_mesh(qmesh_len, is_gamma_center=True, with_eigenvectors=False)
    mesh = ph.get_mesh_dict()
    freqs = np.asarray(mesh["frequencies"])                # (nq, nbands), THz; imaginary < 0
    n_imag = int((freqs < -IMAG_TOL_THZ).sum(axis=1).max())  # worst q-point
    qmesh = "x".join(str(int(x)) for x in ph.mesh_numbers)
    out = {"imaginaryModes": n_imag, "minFreqTHz": float(freqs.min()),
           "supercell": "x".join(map(str, sc)), "natomsSupercell": len(ph.supercell),
           "nDisplacements": len(forces), "qMesh": qmesh,
           "nImagQpoints": int((freqs < -IMAG_TOL_THZ).any(axis=1).sum()), "nQpoints": int(len(freqs))}
    return (out, ph) if return_ph else out


# ---------------------------------------------------------------- hull with optional completion
def build_hull(s, e_cand, calc, model: str, st: "Settings", log) -> dict:
    """E_hull of structure s (energy e_cand eV/atom) against MP competitors relaxed with `calc`, plus
    generated competitors when hull completion is on. `model` keys the on-disk cache, so each ML model
    keeps its own relaxed references. Shared by Stage 1 (MACE) and Stage 2 (second model)."""
    elements = sorted(el.symbol for el in s.composition.elements)
    excl = s.composition.reduced_formula if st.exclude_same_composition else None
    log(f"  building the {'-'.join(elements)} hull from Materials Project structures (relaxed with the same model)…")
    refs, used, n_found = reference_entries(elements, calc, model, st.cache_dir, log, exclude_formula=excl,
                                            exclude_ids=st.exclude_ids)
    from .corrections import LABEL, correct_entry, needs_corrections, oxide_kind
    corrected = needs_corrections([s])
    kind = oxide_kind(s) if "O" in elements and len(elements) > 1 else None
    if corrected:
        log("  O, F or H present: MP2020 energy corrections applied to the candidate and all competitors")
    ehull, dist = e_above_hull(s.composition, e_cand, refs, kind)
    log(f"  E_hull = {ehull:.1f} meV/atom (signed distance to reference hull {dist:+.1f}) from {len(refs)} phases")
    dist_mp, n_mp = dist, len(refs)
    ref_formulas = [e.composition.reduced_formula for e in refs]
    n_mp_full = sum(1 for e in refs if len(e.composition.elements) == len(elements)) if len(elements) > 1 else 0
    gen_records, dist_completed, gen_on_hull = [], None, []
    if st.hull_completion:
        from . import hull_completion as HC
        need, why = HC.needs_completion(elements, ref_formulas, dist)
        if need:
            log(f"  hull completion ({why}): generating hypothetical competitors…")
            # formulas already on the MP reference list keep MP's real structure; no generated duplicate
            known = set(ref_formulas)
            gen, gen_records = HC.generated_entries(elements, known, calc, model, st.cache_dir, log,
                                                    exclude_formula=excl)
            # a generated polymorph that relaxed into the candidate itself (same formula, same energy) would
            # pin the candidate to the hull and hide a negative distance: drop such duplicates
            n_before = len(gen)
            gen = HC.drop_candidate_duplicates(gen, s.composition, e_cand)
            gen_records = HC.mark_duplicates(gen_records, gen)
            if len(gen) < n_before:
                log(f"  dropped {n_before - len(gen)} generated duplicate(s) of the candidate itself")
            if gen:
                from pymatgen.analysis.phase_diagram import PhaseDiagram
                ehull, dist = e_above_hull(s.composition, e_cand, refs + gen, kind)
                dist_completed = dist
                pd_all = PhaseDiagram([correct_entry(e) for e in refs + gen] if corrected else refs + gen)
                gen_on_hull = sorted(e.name for e in pd_all.stable_entries if str(e.name).startswith("gen:"))
                refs = refs + gen
                log(f"  completed hull: {len(gen)} generated competitors; E_hull = {ehull:.1f} meV/atom "
                    f"(signed {dist:+.1f}); generated phases on the hull: {gen_on_hull or 'none'}")
    from .hull_completion import hull_confidence
    hconf = hull_confidence(n_mp, n_mp_full, len(refs) - n_mp, dist_mp, dist_completed, gen_on_hull)
    return {"ehull": ehull, "dist": dist, "refs": refs, "used": used, "n_found": n_found, "n_mp": n_mp,
            "dist_mp": dist_mp, "gen_records": gen_records, "hconf": hconf, "kind": kind,
            "corr": f"; {LABEL}" if corrected else ""}


# ---------------------------------------------------------------- the whole stage
def soft_mode_summary(parent_imag: int, parent_min: float, sg_parent: str, sm: dict | None) -> str:
    if not sm or parent_imag == 0:
        return ""
    c = sm.get("child")
    if c is None:
        att = sm.get("attempts", [])
        other = [a for a in att if a.get("distortionOfParent") is False and a.get("gainMeV", 0) >= 1]
        tail = (f"turns into another structure ({other[0].get('spaceGroup')})" if other
                else "no stable lower distortion" if att else sm.get("note", "not followed"))
        return (f"parent {sg_parent}: {parent_imag} imag. (lowest {parent_min:.1f} THz); "
                f"{len(att)} soft-mode attempt(s): {tail}")[:120]
    return (f"parent {sg_parent}: {parent_imag} imag. (lowest {parent_min:.1f} THz) -> child "
            f"{c['spaceGroup']}, {c['gainMeV']:.1f} meV/atom lower, 0 imag.")[:120]


def run_stage1(cif: str, expected_formula: str | None = None, settings: Settings | None = None) -> dict:
    st = settings or Settings()
    log = st.log
    t0 = time.time()
    s = parse_cif(cif, expected_formula)
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.io.ase import AseAtomsAdaptor
    from .calibration import verdict_v3

    mk = model_key(st.model)
    m = MODELS[mk]
    unsupported = [el.symbol for el in s.composition.elements if el.Z > 89]
    if unsupported:
        raise Skip(f"elements outside the model's range: {unsupported}")
    from .corrections import reference_unreliable
    why = reference_unreliable(s.composition)
    if why:
        raise Skip(why)

    calc, device, dev_name = get_calculator(mk, st.device)
    log(f"  model {m['label']} on {device} ({dev_name})")
    sg_in = SpacegroupAnalyzer(s, symprec=0.01).get_space_group_symbol()
    v0 = s.volume / len(s)
    log(f"  relaxing {s.composition.reduced_formula} ({sg_in}, {len(s)} atoms) at 0 GPa…")
    atoms, e_cand, conv = relax(s, calc)
    p_in = relax.input_pressure_gpa
    log(f"  model pressure at the input geometry: {p_in:+.1f} GPa")
    if not conv:
        raise Skip(f"relaxation did not converge in {MAX_STEPS} steps")
    relaxed = AseAtomsAdaptor.get_structure(atoms)
    if relaxed.volume / len(relaxed) > 4 * v0:
        raise Skip("structure expanded more than 4x on relaxation (falls apart)")
    sg_out = SpacegroupAnalyzer(relaxed, symprec=0.01).get_space_group_symbol()
    log(f"  relaxed: E = {e_cand:.4f} eV/atom, {sg_out}, volume change {100 * (relaxed.volume / len(relaxed) / v0 - 1):+.1f}%")

    hb = build_hull(s, e_cand, calc, m["cache"], st, log)
    ehull, dist, refs, used, n_found, n_mp = hb["ehull"], hb["dist"], hb["refs"], hb["used"], hb["n_found"], hb["n_mp"]
    dist_mp, gen_records, hconf = hb["dist_mp"], hb["gen_records"], hb["hconf"]

    log("  phonons (finite displacements)…")
    ph, ph_obj = phonons(atoms, calc, return_ph=True, subtract_residual=m["subtract_residual"])
    log(f"  supercell {ph['supercell']} ({ph['natomsSupercell']} atoms, {ph['nDisplacements']} displacements),"
        f" q-mesh {ph['qMesh']}: {ph['imaginaryModes']} imaginary modes, lowest {ph['minFreqTHz']:.2f} THz")

    # ---- soft-mode following (not on the legacy MACE-MP-0b3 path, which reproduces the old numbers exactly)
    parent = {"imaginaryModes": ph["imaginaryModes"], "minFreqTHz": ph["minFreqTHz"], "spaceGroup": sg_out,
              "ePerAtom": e_cand, "eHullMeV": ehull}
    sm = None
    if ph["imaginaryModes"] > 0 and st.soft_mode and mk != LEGACY_MODEL:
        from . import softmode
        log("  soft-mode following (displace along the imaginary mode, relax without symmetry)…")
        sm = softmode.follow(atoms, ph_obj, calc, e_cand, cif_sha256(cif), IMAG_TOL_THZ,
                             {"subtract_residual": m["subtract_residual"]}, log)
        c = sm.get("child")
        if c is not None:
            atoms, e_cand, ph, ph_obj = c["atoms"], c["ePerAtom"], c["phonons"], c["ph"]
            relaxed, sg_out = c["structure"], c["spaceGroup"]
            ehull, dist = e_above_hull(s.composition, e_cand, refs, hb["kind"])
            log(f"  child {sg_out}: E_hull = {ehull:.1f} meV/atom, 0 imaginary modes (the verdict is about the child)")
    softmode_text = soft_mode_summary(parent["imaginaryModes"], parent["minFreqTHz"], parent["spaceGroup"], sm)

    # ---- hydride thermodynamics: ZPE hull and 300 K / H2-gas hull (report only)
    thermo = None
    if st.thermo and "H" in {el.symbol for el in s.composition.elements}:
        from . import thermo as TH
        log("  ZPE and 300 K hulls (phonons of the competitors on the static hull)…")
        try:
            vib_c = TH.vib_terms(ph_obj, len(atoms))
            vib_of = TH.make_vib_of(calc, mk, sorted(el.symbol for el in s.composition.elements), st.cache_dir, log)
            thermo = TH.corrected_hulls(s.composition, e_cand, vib_c, refs, vib_of)
            log(f"  E_hull static {ehull:.1f}, with ZPE {thermo['eHullZpeMeV']}, at 300 K / 1 atm H2 "
                f"{thermo['eHull300KMeV']} meV/atom")
        except Exception as ex:  # noqa: BLE001  (report-only: never blocks the verdict)
            thermo = {"error": f"{type(ex).__name__}: {ex}"[:200]}

    runtime = time.time() - t0
    vol_change = 100 * (relaxed.volume / len(relaxed) / v0 - 1)
    result = {
        "eHullMeV": ehull,
        "imaginaryModes": ph["imaginaryModes"],
        "provenance": {
            "model": m["label"],
            "modelVersion": model_version(mk),
            "packages": package_versions(mk),
            "device": f"{device}: {dev_name}"[:60],
            "workerVersion": __version__,
            "cifSha256": cif_sha256(cif),
            "relaxedFormula": relaxed.composition.reduced_formula,
            "relaxedSpaceGroup": sg_out,
            "volumeChangePct": vol_change,
            "fmaxEvA": FMAX,
            "hullDistMeV": dist,
            "nRefPhases": len(refs),
            "refSource": (f"Materials Project OPTIMADE, {len(used)} of {n_found} structures, MP E_hull<={int(REF_EHULL_CUTOFF_EV*1000)} meV"
                          if len(refs) == n_mp else
                          f"MP OPTIMADE {n_mp} phases + {len(refs) - n_mp} generated hypothetical competitors (hull completion)")[:105] + hb["corr"],
            "hullConfidence": hconf,
            "supercell": ph["supercell"],
            "qMesh": ph["qMesh"],
            "imagTolTHz": IMAG_TOL_THZ,
            "minFreqTHz": ph["minFreqTHz"],
            "runtimeS": round(runtime),
            "softMode": softmode_text,
            "eHullZpeMeV": None if not thermo or "error" in thermo else thermo["eHullZpeMeV"],
            "eHull300KMeV": None if not thermo or "error" in thermo else thermo["eHull300KMeV"],
        },
        "details": {"spaceGroupIn": sg_in, "inputPressureGPa": round(p_in, 1), "refsUsed": used, "phonons": ph, "ePerAtom": e_cand,
                    "relaxedCif": relaxed.to(fmt="cif"), "generatedCompetitors": gen_records,
                    "eHullMPOnlyMeV": max(0.0, dist_mp), "modelKey": mk, "parent": parent,
                    "softMode": None if sm is None else {
                        "attempts": sm.get("attempts"), "mode": sm.get("mode"), "note": sm.get("note"),
                        "childCif": None if sm.get("child") is None else sm["child"]["structure"].to(fmt="cif")},
                    "thermo": thermo},
    }
    e, n = stored_numbers(result)
    # Live-compatible verdict (the rules on the live site): 50 meV/atom and no imaginary modes.
    result["status"], result["stage"] = stage1_verdict(e, n)
    result["statusV2"], result["stageV2"] = stage1_verdict_v2(e, n, relaxed.composition.reduced_formula)
    # Calibrated verdict (proposed rules): pStable / pMetastable, ml_uncertain band.
    result["statusV3"], result["stageV3"], pr = verdict_v3(e, n, s.composition.reduced_formula, mk)
    result["probabilities"] = pr
    result["provenance"].update({"pStable": pr["pStable"], "pMetastable": pr["pMetastable"],
                                 "calibration": pr["calibration"]})
    if st.tc_estimate:
        from . import tc_estimate as TE
        try:
            if st.tc_estimate == "betenet":   # benchmark use only: fails on hydrides and B/C (see PHASE1-TC-REPORT.md)
                result["tcEstimate"] = TE.estimate(atoms, ph_obj, st.cache_dir, relaxed.composition.reduced_formula)
            result["mlTcEstimate"] = TE.ml_tc_estimate(relaxed)
            m_ = result["mlTcEstimate"]
            log(f"  ML Tc estimate (ranking only, not in the verdict): "
                + (f"{m_['tcK']:.1f} K" if m_["applicable"] else f"withheld ({m_['applicability']})"))
        except Exception as ex:  # noqa: BLE001
            result["mlTcEstimate"] = {"error": f"{type(ex).__name__}: {ex}"[:200], "usedInVerdict": False}
    return result
