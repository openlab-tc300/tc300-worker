"""Soft-mode following ("ML-computed, approximate — not DFT").

An imaginary phonon mode means the structure is a saddle point, not necessarily that the compound cannot
exist: often a slightly distorted, lower-symmetry version of it is the real minimum (review F5). Instead of
refuting the parent straight away we:

1. take the most negative mode on the q-mesh whose commensurate supercell has <= MAX_MOD_ATOMS atoms;
2. displace the atoms along it (largest displacement SOFT_AMP_A, attempt 1 = +, attempt 2 = -), plus a
   tiny seeded random displacement (seed from the CIF hash, so the same input gives the same output);
3. relax positions and cell WITHOUT any symmetry constraint, find the new space group, reduce to its
   primitive cell and tidy it with a symmetry-kept relaxation;
4. if the child is at least GAIN_MIN_MEV lower in energy than the parent, run phonons on it (same settings).

A child is adopted only if it is a DISTORTION of the parent: it must still match the parent with loose
tolerances (pymatgen StructureMatcher, MATCH_TOL). A reconstructive change into another structure type (e.g.
made-up simple-cubic Mg collapsing to close packing, or H3S falling apart into H2S + H2) is recorded but
not adopted: then the parent stays refuted (it is not a new compound, it turns into something else).
The adopted child with the lowest energy and no imaginary modes is reported; the verdict is then about the
child (new space group), and the parent's imaginary modes are kept in the record. Cost is bounded: at most
MAX_ATTEMPTS relaxations and phonon runs, no recursion.
"""
from __future__ import annotations

import hashlib
from fractions import Fraction

import numpy as np

SOFT_AMP_A = 0.15         # Å, largest atomic displacement along the mode
NOISE_A = 0.002           # Å, seeded random displacement that breaks any leftover symmetry
MAX_ATTEMPTS = 2
MAX_MOD_ATOMS = 96        # cap on the modulated supercell
GAIN_MIN_MEV = 1.0        # meV/atom: smaller energy gains count as "went back to the parent"
FREE_FMAX = 0.01          # eV/Å, symmetry-free relaxation
FREE_STEPS = 800
CHILD_SYMPREC = 0.01      # Å, space-group search on the relaxed child
MATCH_TOL = {"ltol": 0.2, "stol": 0.3, "angle_tol": 5}   # pymatgen defaults: "the parent, distorted"
# (looser values, e.g. 0.3 / 0.6 / 15, accept simple-cubic -> close-packed collapses as "distortions")


def is_distortion(parent, child) -> bool:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True, **MATCH_TOL)
    try:
        return bool(sm.fit(parent, child))
    except Exception:  # noqa: BLE001
        return False


def soft_seed(key: str, attempt: int) -> int:
    return int(hashlib.sha256(f"tc300-softmode:{key}:{attempt}".encode()).hexdigest()[:13], 16)


def commensurate_dim(q, max_den: int = 64) -> list[int]:
    return [Fraction(float(x)).limit_denominator(max_den).denominator for x in q]


def soft_modes(ph, natoms: int, tol: float, max_atoms: int = MAX_MOD_ATOMS) -> list[dict]:
    """Imaginary modes on the mesh (most negative first) whose modulation fits in max_atoms.
    Deterministic order: frequency, then q-point index, then band."""
    mesh = ph.get_mesh_dict()
    qs, fr = np.asarray(mesh["qpoints"]), np.asarray(mesh["frequencies"])
    out = []
    for iq, ib in zip(*np.where(fr < -tol)):
        dim = commensurate_dim(qs[iq])
        if natoms * int(np.prod(dim)) <= max_atoms:
            out.append({"q": [float(x) for x in qs[iq]], "band": int(ib), "freqTHz": float(fr[iq, ib]),
                        "dim": dim, "iq": int(iq)})
    out.sort(key=lambda d: (round(d["freqTHz"], 6), d["iq"], d["band"]))
    return out


def modulated_atoms(ph, mode: dict, sign: int, amp: float = SOFT_AMP_A, seed: int = 0):
    """ASE Atoms: commensurate supercell displaced along the mode, largest displacement = amp (Å)."""
    from ase import Atoms
    ph.run_modulations(dimension=mode["dim"], phonon_modes=[[mode["q"], mode["band"], 1.0, 0.0]])
    mods, sc = ph.get_modulations_and_supercell()
    m = np.asarray(mods[0])
    u = np.real(m) if np.abs(np.real(m)).max() >= np.abs(np.imag(m)).max() else np.imag(m)
    flat = u.reshape(-1)
    k = int(np.argmax(np.abs(flat)))          # canonical sign: largest component positive
    u = u * (np.sign(flat[k]) or 1.0)
    u = sign * amp * u / np.linalg.norm(u, axis=1).max()
    rng = np.random.default_rng(seed)
    u = u + rng.uniform(-NOISE_A, NOISE_A, size=u.shape)
    return Atoms(sc.symbols, cell=np.array(sc.cell), positions=np.array(sc.positions) + u, pbc=True)


def relax_free(atoms, calc, fmax: float = FREE_FMAX, steps: int = FREE_STEPS):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    atoms = atoms.copy()
    atoms.calc = calc
    opt = FIRE(FrechetCellFilter(atoms, scalar_pressure=0.0), logfile=None)
    conv = bool(opt.run(fmax=fmax, steps=steps))
    return atoms, conv


def follow(atoms, ph, calc, e_parent: float, key: str, tol: float, phonon_kwargs: dict, log=print) -> dict:
    """Follow the imaginary modes of `atoms` (phonopy object `ph`, mesh already run). See module doc."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from .pipeline import phonons, relax
    modes = soft_modes(ph, len(ph.primitive), tol)
    parent_s = AseAtomsAdaptor.get_structure(atoms)
    if not modes:
        return {"attempts": [], "child": None, "note": f"no imaginary mode with a supercell <= {MAX_MOD_ATOMS} atoms"}
    mode = modes[0]
    attempts, best = [], None
    for i, sign in enumerate((+1, -1)[:MAX_ATTEMPTS]):
        rec = {"attempt": i + 1, "sign": sign, "q": [round(x, 4) for x in mode["q"]], "band": mode["band"],
               "parentFreqTHz": round(mode["freqTHz"], 2), "dim": mode["dim"]}
        try:
            a0 = modulated_atoms(ph, mode, sign, seed=soft_seed(key, i))
            a1, conv_free = relax_free(a0, calc)
            s1 = AseAtomsAdaptor.get_structure(a1)
            prim = SpacegroupAnalyzer(s1, symprec=CHILD_SYMPREC).find_primitive() or s1
            child, e_child, conv = relax(prim, calc)
            cs = AseAtomsAdaptor.get_structure(child)
            sg = SpacegroupAnalyzer(cs, symprec=CHILD_SYMPREC).get_space_group_symbol()
            gain = 1000 * (e_parent - e_child)
            dist_ok = is_distortion(parent_s, cs)
            rec.update({"spaceGroup": sg, "natoms": len(child), "gainMeV": round(gain, 2),
                        "converged": bool(conv and conv_free), "distortionOfParent": dist_ok})
            if gain >= GAIN_MIN_MEV and not dist_ok:
                rec["result"] = "turned into a different structure type (not adopted: the parent is not a new compound)"
            elif gain >= GAIN_MIN_MEV:
                res, ph_c = phonons(child, calc, return_ph=True, **phonon_kwargs)
                rec.update({"imaginaryModes": res["imaginaryModes"], "minFreqTHz": round(res["minFreqTHz"], 2)})
                if res["imaginaryModes"] == 0 and (best is None or e_child < best["ePerAtom"]):
                    best = {"atoms": child, "structure": cs, "ePerAtom": e_child, "spaceGroup": sg,
                            "phonons": res, "ph": ph_c, "gainMeV": gain, "attempt": i + 1}
            else:
                rec["result"] = "relaxed back to the parent (no energy gain)"
        except Exception as ex:  # noqa: BLE001  (a failed attempt is recorded, never fatal)
            rec["error"] = f"{type(ex).__name__}: {ex}"[:160]
        log(f"    soft-mode attempt {i + 1} ({'+' if sign > 0 else '-'}{SOFT_AMP_A} Å along "
            f"{mode['freqTHz']:.2f} THz at q={rec['q']}): {rec.get('spaceGroup', '?')}, "
            f"gain {rec.get('gainMeV', '?')} meV/atom, imag {rec.get('imaginaryModes', '-')}")
        attempts.append(rec)
    return {"attempts": attempts, "child": best, "mode": {k: mode[k] for k in ("q", "band", "freqTHz", "dim")}}
