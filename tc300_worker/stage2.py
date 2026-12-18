"""Stage 2: independent re-check of Stage-1 passes.  "ML-computed, approximate — not DFT".

Independence comes from four things, none of which a Stage-1 worker controls:
1. a different worker identity (the rules refuse mlStage2.workerUid == mlStage1.workerUid);
2. a different ML interatomic potential from the one Stage 1 used (stage2_model_key): MACE-MPA-0 when Stage 1
   ran the primary model Orb v3, Orb v3 when Stage 1 ran MACE (MACE-MP-0b3 legacy, or MACE-MPA-0).
   Different architecture and training set. Relaxed reference phases are cached per model;
3. different numerical settings: bigger phonon supercell (>= 12 Å target, else the next different one),
   larger finite displacement (0.015 Å), denser q-mesh, looser symmetry tolerance, and the forces left in
   the undisplaced supercell are subtracted before building force constants (for hydrogen, a 0.004 eV/Å
   relaxation residue alone gives spurious imaginary modes of ~10-20 THz; found on MgH2 with Orb);
4. a deterministically perturbed start: every atom is moved by up to PERTURB_AMP_A per Cartesian
   component and the cell scaled by up to +-PERTURB_STRAIN, from a seed derived from the candidate id
   (the same candidate always gets the same perturbation; FixSymmetry keeps its space group).

Plus the anti-cheating check: the Stage-1 model (read from the submitted provenance) is re-run on the stored
CIF with the Stage-1 settings (cheap, references are cached), and the submitted Stage-1 numbers must be
reproduced (model.reproduction_ok). Stage 2 also follows soft modes (softmode.py) with its own model and
settings, and reports its own calibrated pStable (calibration.py); it passes when pStable >= 0.5 and there
are no imaginary modes.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from . import __version__
from .model import cif_sha256, reproduction_ok, stage2_pass, stage2_status, stored_numbers
from .pipeline import (FMAX, IMAG_TOL_THZ, LEGACY_MODEL, MAX_STEPS, MODELS, PRIMARY_MODEL, SUPERCELL_LEN,
                       SUPERCELL_MAX_ATOMS, Settings, Skip, build_hull, e_above_hull, get_calculator, model_key,
                       model_version, package_versions, parse_cif, phonons, relax, run_stage1, supercell_for)

STAGE2_MODEL = "orb-v3-conservative-inf-mpa"   # (legacy name, kept for old scripts)
STAGE2_PRECISION = "float64"


def stage2_model_key(stage1_model: str | None) -> str:
    """The second model: always a different architecture from the Stage-1 model."""
    k = stage1_model_key(stage1_model)
    return "mace-mpa-0" if MODELS[k]["kind"] == "orb" else "orb-v3"


def stage1_model_key(stage1_model: str | None) -> str:
    """Stage-1 model from the submitted provenance; records without one predate 2026-12-12 (MACE-MP-0b3)."""
    return model_key(stage1_model) if stage1_model else LEGACY_MODEL
SYMPREC2 = 0.03                 # Å; above the perturbation size, so FixSymmetry re-finds the space group
PERTURB_AMP_A = 0.005           # Å, max displacement per Cartesian component (pair differences stay < SYMPREC2)
PERTURB_STRAIN = 0.01           # max isotropic cell scaling (+-1 %)
SUPERCELL_LEN2 = 12.0           # Å target (Stage 1: 10)
SUPERCELL_MAX_ATOMS2 = 320      # (Stage 1: 250)
PHONON_DISP2 = 0.015            # Å (Stage 1: 0.01)
QMESH_LEN2 = 36.0               # (Stage 1: 30)

def get_stage2_calculator(device: str = "auto", model: str = "orb-v3"):
    return get_calculator(model, device)


def package_versions2(model: str = "orb-v3") -> str:
    return package_versions(model)


# ---------------------------------------------------------------- deterministic perturbation
def perturbation_seed(key: str) -> int:
    """Seed from the candidate id (offline: the CIF hash). < 2**52, so it is exact in JavaScript too."""
    return int(hashlib.sha256(("tc300-stage2:" + key).encode("utf-8")).hexdigest()[:13], 16)


def perturb_structure(structure, seed: int, amp: float = PERTURB_AMP_A, strain: float = PERTURB_STRAIN):
    """A copy of `structure`, cell scaled isotropically by (1 + strain*u), every atom moved by a uniform
    random vector in [-amp, amp]^3. Same seed -> same structure, bit for bit."""
    rng = np.random.default_rng(seed)
    u = float(rng.uniform(-1.0, 1.0))
    disp = rng.uniform(-amp, amp, size=(len(structure), 3))
    s = structure.copy()
    s.scale_lattice(structure.volume * (1.0 + strain * u) ** 3)
    for i in range(len(s)):
        s.translate_sites([i], disp[i], frac_coords=False, to_unit_cell=True)
    return s


def stage2_supercell(atoms, stage1_supercell: str | None = None):
    """Prefer a supercell different from Stage 1's (bigger first, then smaller); same only if nothing else fits."""
    s1 = stage1_supercell or "x".join(map(str, supercell_for(atoms, SUPERCELL_LEN, SUPERCELL_MAX_ATOMS)))
    for target in (SUPERCELL_LEN2, SUPERCELL_LEN2 + 2.0, 8.5):
        sc = supercell_for(atoms, target, SUPERCELL_MAX_ATOMS2)
        if "x".join(map(str, sc)) != s1:
            return sc, True
    return supercell_for(atoms, SUPERCELL_LEN2, SUPERCELL_MAX_ATOMS2), False


# ---------------------------------------------------------------- the anti-cheating re-run (Stage-1 model)
def reproduce_stage1(cif: str, formula: str | None, stage1: dict, settings: Settings) -> dict:
    """Re-run Stage 1 with the Stage-1 model and settings on the stored CIF. Hull completion on/off follows
    the submitted provenance (refSource mentions 'hull completion' when it was used). Thermodynamic
    extras are skipped (they do not enter the numbers being checked)."""
    from dataclasses import replace
    mk = stage1_model_key(stage1.get("model"))
    st = replace(settings, model=mk, hull_completion="hull completion" in str(stage1.get("refSource", "")),
                 tc_estimate=False, thermo=False, log=lambda *a, **k: None)
    t = time.time()
    try:
        r = run_stage1(cif, formula, st)
    except Exception as e:  # noqa: BLE001  (Skip or crash: not reproducible)
        return {"model": MODELS[mk]["label"], "eHullMeV": None, "imaginaryModes": None,
                "error": f"{type(e).__name__}: {e}"[:120], "seconds": round(time.time() - t)}
    e, n = stored_numbers(r)
    return {"model": MODELS[mk]["label"], "eHullMeV": e, "imaginaryModes": n, "pStable": r["probabilities"]["pStable"],
            "hullCompletion": st.hull_completion, "seconds": round(time.time() - t)}


# ---------------------------------------------------------------- the whole stage
def run_stage2(cif: str, expected_formula: str | None, cand_key: str, stage1: dict,
               settings: Settings | None = None, repro: bool = True, repro_result: dict | None = None) -> dict:
    """stage1 = {'eHullMeV', 'imaginaryModes', and optionally 'model', 'supercell', 'refSource'} as submitted.
    Raises Skip when the second model cannot screen this structure honestly."""
    from .calibration import verdict_v3
    st = settings or Settings()
    log = st.log
    t0 = time.time()
    s0 = parse_cif(cif, expected_formula)
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    mk2 = stage2_model_key(stage1.get("model"))
    m2 = MODELS[mk2]
    calc, device, dev_name = get_calculator(mk2, st.device)
    log(f"  Stage 2 model {m2['label']} on {device} ({dev_name})")
    seed = perturbation_seed(cand_key)
    s = perturb_structure(s0, seed)
    sg_in = SpacegroupAnalyzer(s0, symprec=0.01).get_space_group_symbol()
    v0 = s0.volume / len(s0)
    log(f"  relaxing {s0.composition.reduced_formula} ({sg_in}) from a perturbed start (seed {seed})…")
    atoms, e_cand, conv = relax(s, calc, FMAX, MAX_STEPS, symprec=SYMPREC2)
    p_in = relax.input_pressure_gpa
    if not conv:
        raise Skip(f"Stage 2 relaxation did not converge in {MAX_STEPS} steps")
    relaxed = AseAtomsAdaptor.get_structure(atoms)
    if relaxed.volume / len(relaxed) > 4 * v0:
        raise Skip("structure expanded more than 4x on relaxation (falls apart)")
    sg_out = SpacegroupAnalyzer(relaxed, symprec=0.01).get_space_group_symbol()
    log(f"  relaxed: E = {e_cand:.4f} eV/atom, {sg_out}, volume change {100 * (relaxed.volume / len(relaxed) / v0 - 1):+.1f}%")

    hb = build_hull(s0, e_cand, calc, m2["cache"], st, log)
    ehull, dist = hb["ehull"], hb["dist"]

    sc, differs = stage2_supercell(atoms, stage1.get("supercell"))
    log(f"  phonons, supercell {'x'.join(map(str, sc))} ({'differs from' if differs else 'same as'} Stage 1)…")
    ph, ph_obj = phonons(atoms, calc, return_ph=True, supercell=sc, disp=PHONON_DISP2, qmesh_len=QMESH_LEN2,
                         subtract_residual=True)
    log(f"  {ph['imaginaryModes']} imaginary modes, lowest {ph['minFreqTHz']:.2f} THz (q-mesh {ph['qMesh']})")
    parent = {"imaginaryModes": ph["imaginaryModes"], "minFreqTHz": ph["minFreqTHz"], "spaceGroup": sg_out}
    sm = None
    if ph["imaginaryModes"] > 0 and st.soft_mode:
        from . import softmode
        from .pipeline import soft_mode_summary
        sm = softmode.follow(atoms, ph_obj, calc, e_cand, f"stage2:{cand_key}", IMAG_TOL_THZ,
                             {"target_len": SUPERCELL_LEN2, "max_atoms": SUPERCELL_MAX_ATOMS2, "disp": PHONON_DISP2,
                              "qmesh_len": QMESH_LEN2, "subtract_residual": True}, log)
        c = sm.get("child")
        if c is not None:
            e_cand, ph, relaxed, sg_out = c["ePerAtom"], c["phonons"], c["structure"], c["spaceGroup"]
            ehull, dist = e_above_hull(s0.composition, e_cand, hb["refs"], hb["kind"])
            log(f"  child {sg_out}: E_hull {ehull:.1f} meV/atom, 0 imaginary modes")
    from .pipeline import soft_mode_summary
    sm_text = soft_mode_summary(parent["imaginaryModes"], parent["minFreqTHz"], parent["spaceGroup"], sm)

    e2, n2 = stored_numbers({"eHullMeV": ehull, "imaginaryModes": ph["imaginaryModes"]})
    _, _, pr = verdict_v3(e2, n2, s0.composition.reduced_formula, mk2)
    e1, n1 = float(stage1["eHullMeV"]), int(stage1["imaginaryModes"])
    if repro_result is not None:      # offline 'stage2 compute' already ran Stage 1 on this CIF itself
        rep = repro_result
    elif repro:
        log("  anti-cheating check: re-running Stage 1 (its own model) on the stored CIF…")
        rep = reproduce_stage1(cif, expected_formula, stage1, st)
        log(f"  Stage-1 re-run: E_hull {rep['eHullMeV']} meV/atom, {rep['imaginaryModes']} imag. "
            f"(submitted {e1}, {n1}) in {rep['seconds']} s")
    else:
        rep = {"model": "not run", "eHullMeV": None, "imaginaryModes": None, "error": "skipped (--no-repro)"}
    ok = reproduction_ok(e1, n1, rep["eHullMeV"], rep["imaginaryModes"])
    status = stage2_status(e2, n2, ok, pr["pStable"])
    runtime = time.time() - t0
    return {
        "eHullMeV": ehull,
        "imaginaryModes": ph["imaginaryModes"],
        "stage2Pass": stage2_pass(e2, n2, pr["pStable"]),
        "probabilities": pr,
        "repro": rep,
        "reproOk": ok,
        "status": status,
        "provenance": {
            "model": m2["label"],
            "modelVersion": model_version(mk2),
            "packages": package_versions(mk2),
            "device": f"{device}: {dev_name}"[:60],
            "workerVersion": __version__,
            "cifSha256": cif_sha256(cif),
            "relaxedFormula": relaxed.composition.reduced_formula,
            "relaxedSpaceGroup": sg_out,
            "volumeChangePct": 100 * (relaxed.volume / len(relaxed) / v0 - 1),
            "hullDistMeV": dist,
            "nRefPhases": len(hb["refs"]),
            "refSource": (f"MP OPTIMADE {hb['n_mp']} phases" + (
                f" + {len(hb['refs']) - hb['n_mp']} generated (hull completion)" if len(hb["refs"]) > hb["n_mp"] else "")
                + f", relaxed with {m2['name']}")[:105] + hb["corr"],
            "hullConfidence": hb["hconf"],
            "supercell": ph["supercell"],
            "supercellDiffers": differs,
            "qMesh": ph["qMesh"],
            "imagTolTHz": IMAG_TOL_THZ,
            "phononDispA": PHONON_DISP2,
            "minFreqTHz": ph["minFreqTHz"],
            "perturbSeed": seed,
            "perturbAmpA": PERTURB_AMP_A,
            "runtimeS": round(runtime),
            "pStable": pr["pStable"],
            "calibration": pr["calibration"],
            "softMode": sm_text,
        },
        "details": {"spaceGroupIn": sg_in, "inputPressureGPa": round(p_in, 1),
                    "ePerAtom": e_cand, "refsUsed": hb["used"], "phonons": ph, "parent": parent,
                    "generatedCompetitors": hb["gen_records"], "eHullMPOnlyMeV": max(0.0, hb["dist_mp"]),
                    "softMode": None if sm is None else {"attempts": sm.get("attempts"), "note": sm.get("note")},
                    "relaxedCif": relaxed.to(fmt="cif")},
    }
