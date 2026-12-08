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
from .model import cif_sha256, stage1_verdict, stored_numbers
from .references import fetch_chemsys, select_references, to_structure

# ---- documented settings (also written into the provenance record) ----
MODEL_NAME = "medium-0b3"          # MACE-MP-0b3 medium (MPtrj, PBE/PBE+U)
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
    model: str = MODEL_NAME
    device: str = "auto"
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "tc300-worker")
    exclude_same_composition: bool = False   # validation only
    log: callable = print


_CALC = {}


def get_calculator(model: str, device: str):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model, device)
    if key not in _CALC:
        from mace.calculators import mace_mp
        _CALC[key] = mace_mp(model=model, device=device, default_dtype="float64")
    calc = _CALC[key]
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    return calc, device, dev_name


def package_versions() -> str:
    from importlib.metadata import version
    parts = []
    for pkg in ("mace-torch", "torch", "ase", "pymatgen", "phonopy", "spglib"):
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


def relax(structure, calc, fmax=FMAX, steps=MAX_STEPS):
    """Relax positions and cell at 0 GPa, keeping the space group. Returns (atoms, energy/atom, converged)."""
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    relax.input_pressure_gpa = float(-atoms.get_stress(voigt=True)[:3].mean() * 160.21766)
    atoms.set_constraint(FixSymmetry(atoms, symprec=SYMPREC))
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


def reference_entries(elements, calc, model, cache_dir: Path, log, exclude_formula=None):
    from pymatgen.core import Composition
    from pymatgen.analysis.phase_diagram import PDEntry
    recs = fetch_chemsys(elements, cache_dir, max_nsites=MAX_REF_SITES)
    chosen = select_references(recs, elements, max_phases=MAX_REF_PHASES,
                               ehull_cutoff_ev=REF_EHULL_CUTOFF_EV, exclude_formula=exclude_formula)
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
        entries.append(PDEntry(comp, d["e_per_atom"] * comp.num_atoms, name=d["id"]))
        used.append(d["id"])
    return entries, used, len(recs)


def e_above_hull(cand_comp, cand_e_per_atom, ref_entries):
    """Returns (E_above_hull >= 0, signed distance to the reference-only hull), meV/atom."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    cand = PDEntry(cand_comp, cand_e_per_atom * cand_comp.num_atoms, name="candidate")
    pd_refs = PhaseDiagram(ref_entries)
    _, dist = pd_refs.get_decomp_and_e_above_hull(cand, allow_negative=True)
    return max(0.0, dist * 1000.0), dist * 1000.0


# ---------------------------------------------------------------- phonons
def supercell_for(atoms):
    lengths = atoms.cell.lengths()
    target = SUPERCELL_LEN
    while True:
        sc = [max(1, math.ceil(target / L)) for L in lengths]
        if len(atoms) * sc[0] * sc[1] * sc[2] <= SUPERCELL_MAX_ATOMS or target <= 6.0:
            return sc
        target -= 0.5


def phonons(atoms, calc):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from ase import Atoms
    unit = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=np.array(atoms.cell),
                        scaled_positions=atoms.get_scaled_positions())
    sc = supercell_for(atoms)
    ph = Phonopy(unit, supercell_matrix=np.diag(sc), primitive_matrix=None)
    ph.generate_displacements(distance=PHONON_DISP)
    forces = []
    for s in ph.supercells_with_displacements:
        a = Atoms(s.symbols, cell=s.cell, scaled_positions=s.scaled_positions, pbc=True)
        a.calc = calc
        f = a.get_forces()
        forces.append(f - f.mean(axis=0))   # remove residual net force
    ph.forces = np.array(forces)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_mesh(QMESH_LEN, is_gamma_center=True, with_eigenvectors=False)
    mesh = ph.get_mesh_dict()
    freqs = np.asarray(mesh["frequencies"])                # (nq, nbands), THz; imaginary < 0
    n_imag = int((freqs < -IMAG_TOL_THZ).sum(axis=1).max())  # worst q-point
    qmesh = "x".join(str(int(x)) for x in ph.mesh_numbers)
    return {"imaginaryModes": n_imag, "minFreqTHz": float(freqs.min()),
            "supercell": "x".join(map(str, sc)), "natomsSupercell": len(ph.supercell),
            "nDisplacements": len(forces), "qMesh": qmesh,
            "nImagQpoints": int((freqs < -IMAG_TOL_THZ).any(axis=1).sum()), "nQpoints": int(len(freqs))}


# ---------------------------------------------------------------- the whole stage
def run_stage1(cif: str, expected_formula: str | None = None, settings: Settings | None = None) -> dict:
    st = settings or Settings()
    log = st.log
    t0 = time.time()
    s = parse_cif(cif, expected_formula)
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.io.ase import AseAtomsAdaptor
    from mace.calculators import mace_mp  # noqa: F401  (fail early if missing)
    from importlib.metadata import version

    unsupported = [el.symbol for el in s.composition.elements if el.Z > 89]
    if unsupported:
        raise Skip(f"elements outside the model's range: {unsupported}")

    calc, device, dev_name = get_calculator(st.model, st.device)
    log(f"  model MACE-MP {st.model} on {device} ({dev_name})")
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

    elements = sorted(el.symbol for el in s.composition.elements)
    excl = s.composition.reduced_formula if st.exclude_same_composition else None
    log(f"  building the {'-'.join(elements)} hull from Materials Project structures (relaxed with the same model)…")
    refs, used, n_found = reference_entries(elements, calc, st.model, st.cache_dir, log, exclude_formula=excl)
    ehull, dist = e_above_hull(s.composition, e_cand, refs)
    log(f"  E_hull = {ehull:.1f} meV/atom (signed distance to reference hull {dist:+.1f}) from {len(refs)} phases")

    log("  phonons (finite displacements)…")
    ph = phonons(atoms, calc)
    log(f"  supercell {ph['supercell']} ({ph['natomsSupercell']} atoms, {ph['nDisplacements']} displacements),"
        f" q-mesh {ph['qMesh']}: {ph['imaginaryModes']} imaginary modes, lowest {ph['minFreqTHz']:.2f} THz")

    runtime = time.time() - t0
    result = {
        "eHullMeV": ehull,
        "imaginaryModes": ph["imaginaryModes"],
        "provenance": {
            "model": f"MACE-MP {st.model}",
            "modelVersion": f"mace-torch {version('mace-torch')} mace_mp(model='{st.model}', float64)",
            "packages": package_versions(),
            "device": f"{device}: {dev_name}"[:60],
            "workerVersion": __version__,
            "cifSha256": cif_sha256(cif),
            "relaxedFormula": relaxed.composition.reduced_formula,
            "relaxedSpaceGroup": sg_out,
            "volumeChangePct": 100 * (relaxed.volume / len(relaxed) / v0 - 1),
            "fmaxEvA": FMAX,
            "hullDistMeV": dist,
            "nRefPhases": len(refs),
            "refSource": f"Materials Project OPTIMADE, {len(used)} of {n_found} structures, MP E_hull<={int(REF_EHULL_CUTOFF_EV*1000)} meV",
            "supercell": ph["supercell"],
            "qMesh": ph["qMesh"],
            "imagTolTHz": IMAG_TOL_THZ,
            "minFreqTHz": ph["minFreqTHz"],
            "runtimeS": round(runtime),
        },
        "details": {"spaceGroupIn": sg_in, "inputPressureGPa": round(p_in, 1), "refsUsed": used, "phonons": ph, "ePerAtom": e_cand,
                    "relaxedCif": relaxed.to(fmt="cif")},
    }
    e, n = stored_numbers(result)
    result["status"], result["stage"] = stage1_verdict(e, n)
    return result
