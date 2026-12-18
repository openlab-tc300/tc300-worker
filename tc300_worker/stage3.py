"""Stage 3: plain DFT energy check of a hydride ("DFT energy at the ML geometry: not a full DFT study").

The fast model (Orb v3) supplies the crystal shapes and says which competitors matter; Quantum ESPRESSO supplies the
energies. Competitors are added until none is missing: every phase the candidate could break into must have its
own DFT energy. Phases without one are kept on the hull at their ML energy minus SAFETY_MEV, so a competitor the ML model
makes slightly too unstable still gets computed.

Scope, from the trial of 2026-12-16 (10 known materials): metal hydrides were right to about 2 meV/atom (worst 4.4);
carbides were off by 13 for a reason not yet known, so they get no verdict. Magnetic elements, +U metals with O or F and
covalent hydrogen compounds were not tested and are refused.

It does not check vibrations (no DFT phonons) and says nothing about superconductivity.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path

from . import __version__, dft
from .calibration import STABLE_LIMIT_MEV

LABEL3 = "DFT energy at the ML geometry (PBE), no DFT phonons"
BAND_MEV = 5.0           # trial: worst hydride error 4.4 meV/atom
SAFETY_MEV = 10.0        # Orb v3's average hydride error is about 9 meV/atom
MAX_PHASES = 20
MAGNETIC = {"Cr", "Mn", "Fe", "Co", "Ni", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb"}
MAX_ATOMS = 30           # trial: 25 atoms took 3.7 h and 5.9 GB on one core


def out_of_scope(comp) -> str | None:
    from .corrections import NONMETALS_ABOVE_H
    els = {e.symbol for e in comp.elements}
    if "H" not in els or len(els) < 2:
        return "Stage 3 is only tested for hydrides"
    if els & MAGNETIC:
        return f"magnetic elements are not tested in Stage 3: {', '.join(sorted(els & MAGNETIC))}"
    bad = els & (NONMETALS_ABOVE_H | {"P", "B"})
    if bad:
        return f"Stage 3 is only tested for metal hydrides, not with {', '.join(sorted(bad))}"
    if any(e.Z > 83 for e in comp.elements):
        return "elements heavier than bismuth are not tested in Stage 3"
    return None


def verdict(e_hull_mev: float) -> str:
    """Within BAND_MEV of the 50 meV/atom limit the method cannot tell."""
    if e_hull_mev <= STABLE_LIMIT_MEV - BAND_MEV:
        return "dft_supported"
    if e_hull_mev > STABLE_LIMIT_MEV + BAND_MEV:
        return "dft_refuted"
    return "dft_uncertain"


def structure_hash(s) -> str:
    """Exact geometry, rounded to 1e-6: the same structure file always gives the same key."""
    t = [f"{v + 0.0:.6f}" for r in s.lattice.matrix for v in r]
    t += [f"{x.specie.symbol}:" + ",".join(f"{v + 0.0:.6f}" for v in x.frac_coords) for x in s]
    return hashlib.sha256("|".join(t).replace("-0.000000", "0.000000").encode()).hexdigest()


def closed_hull(cand, refs, dft_energy, safety_mev: float = SAFETY_MEV, max_phases: int = MAX_PHASES, log=print):
    """Distance of cand to the DFT hull (meV/atom, signed) and what it breaks into.

    cand, refs: PDEntries with raw ML energies. dft_energy(list of entries) -> raw DFT energies per atom, same order.
    Energies are compared as formation energies from the elements, each method against its own elements, plus the MP2020
    corrections; that makes ML and DFT numbers comparable while the needed competitors are being found."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from .corrections import correction_ev
    els = {e.symbol for e in cand.composition.elements}
    elem = {}
    for e in refs:
        if len(e.composition.elements) == 1:
            k = e.composition.elements[0].symbol
            if k not in elem or e.energy_per_atom < elem[k].energy_per_atom:
                elem[k] = e
    assert set(elem) >= els, "an element is missing from the reference list"
    done: dict[int, float] = {}

    def compute(entries):
        new = [e for e in entries if id(e) not in done]
        if len(done) + len(new) > max_phases:
            raise dft.DftError(f"more than {max_phases} phases are needed")
        for e, v in zip(new, dft_energy(new)):
            done[id(e)] = v
        return new

    compute([*elem.values(), cand])

    def formation(e, use_dft):
        c = e.composition
        ref = sum(c[k] * (done[id(elem[k])] if use_dft else elem[k].energy_per_atom) for k in els if c[k])
        return (done[id(e)] if use_dft else e.energy_per_atom) * c.num_atoms - ref + correction_ev(c)

    def entry(e):
        d = id(e) in done
        shift = 0 if d else safety_mev / 1000 * e.composition.num_atoms
        p = PDEntry(e.composition, formation(e, d) - shift, name=str(e.name))
        p.source = e
        return p
    corner = {id(e) for e in elem.values()}
    comp = [e for e in refs if id(e) not in corner]
    while True:
        hull = PhaseDiagram([PDEntry(e.composition, 0.0, name=str(e.name)) for e in elem.values()] + [entry(e) for e in comp])
        me = PDEntry(cand.composition, formation(cand, True), name="candidate")
        dec, x = hull.get_decomp_and_e_above_hull(me, allow_negative=True)
        need = [d.source for d, f in dec.items() if f > 1e-8 and hasattr(d, "source") and id(d.source) not in done]
        if not need:
            return 1000 * x, sorted(d.composition.reduced_formula for d, f in dec.items() if f > 1e-8), len(done)
        log("  competitors to compute: " + ", ".join(sorted(e.composition.reduced_formula for e in need)))
        compute(need)


def run_stage3(cif: str, expected_formula: str | None = None, settings=None, dft_settings: dft.DftSettings | None = None,
               name: str | None = None, jobdesk=None) -> dict:
    """jobdesk (dft_jobs.JobDesk): take the energies from the volunteers' shared jobs instead of computing them here;
    raises dft_jobs.Pending while some are missing.
    Raises Skip when the material is outside the tested scope or too heavy for this computer."""
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from .pipeline import MODELS, PRIMARY_MODEL, Settings, Skip, build_hull, cif_sha256, get_calculator, parse_cif, relax
    from .thermo import entry_structure
    st, ds = settings or Settings(), dft_settings or dft.DftSettings()
    log, t0 = st.log, time.time()
    s = parse_cif(cif, expected_formula)
    why = out_of_scope(s.composition)
    if why:
        raise Skip(why)
    els = sorted(e.symbol for e in s.composition.elements)
    root = Path(st.cache_dir) / "dft"
    pseudo_dir = Path(ds.pseudo_dir or root / "pseudo").resolve()
    try:
        sssp = dft.load_sssp(pseudo_dir)
        if jobdesk is None:
            pw = dft.find_pw(ds.pw)
            dft.check_pseudos(sssp, pseudo_dir, els)
    except dft.DftError as ex:
        raise Skip(str(ex)) from ex
    ecut, erho = dft.cutoffs(sssp, els)

    m = MODELS[PRIMARY_MODEL]
    calc, _, _ = get_calculator(PRIMARY_MODEL, st.device)
    log(f"  relaxing {s.composition.reduced_formula} with {m['label']}…")
    atoms, e_cand, conv = relax(s, calc)
    if not conv:
        raise Skip("the ML relaxation did not converge")
    hb = build_hull(s, e_cand, calc, m["cache"], st, log)
    cand = PDEntry(s.composition, e_cand * s.composition.num_atoms, name="candidate")
    records, lock = {}, threading.Lock()
    sdir, edir = root / "structures" / m["cache"], root / "energies"
    sdir.mkdir(parents=True, exist_ok=True)
    edir.mkdir(parents=True, exist_ok=True)

    def primitive(a):
        return SpacegroupAnalyzer(AseAtomsAdaptor.get_structure(a), symprec=0.01).get_primitive_standard_structure()

    def geometry(e):
        if e is cand:
            return primitive(atoms)
        key = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(e.name))[:120]
        f = sdir / f"{key}_{e.composition.reduced_formula}.json"
        if f.exists():
            return Structure.from_dict(json.loads(f.read_text()))
        src = entry_structure(e, els, st.cache_dir, m["cache"])
        if src is None:
            raise dft.DftError(f"structure of competitor {e.composition.reduced_formula} not found")
        a, _, ok = relax(src, calc)
        if not ok:
            raise dft.DftError(f"the ML relaxation of competitor {e.composition.reduced_formula} did not converge")
        g = primitive(a)
        f.write_text(json.dumps(g.as_dict()))
        return g

    def energy(job):
        e, g = job
        h = structure_hash(g)
        f = edir / f"{h[:24]}_{ecut:g}-{erho:g}_{dft.SETTINGS_ID}.json"
        what = e.composition.reduced_formula
        if f.exists():
            r = json.loads(f.read_text())
        else:
            r = dft.run_pw(g, ecut, erho, sssp, pseudo_dir, pw, root / "runs" / f.stem, ds)
            r.update(structureSha256=h, formula=what)
            f.write_text(json.dumps(r, indent=1))
            log(f"    DFT energy of {what}: {r['natoms']} atoms, {r['minutes']} min, {r['peakMB']} MB")
        with lock:
            records[str(e.name)] = {k: r.get(k) for k in ("natoms", "ePerAtom", "minutes", "peakMB", "kpoints", "qeVersion",
                                                          "pressureGPa", "structureSha256")} | {"formula": what}
        return r["ePerAtom"]

    def same_crystal(g, ml):
        from .dft_jobs import GEOMETRY_TOL_EV
        a = AseAtomsAdaptor.get_atoms(g)
        a.calc = calc
        return abs(a.get_potential_energy() / len(a) - ml) <= GEOMETRY_TOL_EV

    job_ids: list[str] = []

    def shared_energy(entries):
        phases = [{"phase": f"cand:{cif_sha256(cif)[:32]}" if e is cand else str(e.name), "structure": geometry(e),
                   "formula": e.composition.reduced_formula, "ml": e.energy_per_atom} for e in entries]
        big = [p for p in phases if len(p["structure"]) > MAX_ATOMS]
        if big:
            raise dft.DftError(f"{big[0]['formula']} has {len(big[0]['structure'])} atoms per cell, limit {MAX_ATOMS}")
        for e, j in zip(entries, jobdesk.energies(phases, m["cache"], ecut, erho, same_crystal)):
            job_ids.append(j["id"])
            runs = [j[r] for r in ("r1", "r2", "r3") if j.get(r)]
            records[str(e.name)] = {"natoms": j["natoms"], "ePerAtom": j["energy"], "minutes": sum(r["minutes"] for r in runs),
                                    "peakMB": max(r["peakMB"] for r in runs), "formula": j["formula"]}
        return [records[str(e.name)]["ePerAtom"] for e in entries]

    def dft_energy(entries):
        jobs = [(e, geometry(e)) for e in entries]          # ML model: one at a time
        big = [g for _, g in jobs if len(g) > MAX_ATOMS]
        if big:
            raise dft.DftError(f"{big[0].composition.reduced_formula} has {len(big[0])} atoms per cell, limit {MAX_ATOMS}")
        ds.cancel.clear()
        with ThreadPoolExecutor(max(1, ds.jobs)) as pool:
            futures = [pool.submit(energy, j) for j in jobs]
            try:
                wait(futures, return_when=FIRST_EXCEPTION)
                failed = [f.exception() for f in futures if f.done() and f.exception()]
                if failed:
                    raise failed[0]
                return [f.result() for f in futures]
            except BaseException:          # one failed, or Ctrl+C: stop the others
                ds.cancel.set()
                raise
    try:
        dist, products, n = closed_hull(cand, hb["refs"], shared_energy if jobdesk else dft_energy, log=log)
    except dft.DftError as ex:
        raise Skip(str(ex)) from ex
    e_hull = round(max(0.0, dist), 1)
    return {"name": name or s.composition.reduced_formula, "formula": s.composition.reduced_formula, "label": LABEL3,
            "eHullMeV": e_hull, "hullDistMeV": round(dist, 1), "status": verdict(e_hull), "limitMeV": STABLE_LIMIT_MEV,
            "bandMeV": BAND_MEV, "mlEHullMeV": round(hb["ehull"], 1), "breaksInto": products, "nPhases": n,
            "ecutRy": ecut, "erhoRy": erho, "settings": dft.SETTINGS_ID, "phases": records, "jobs": job_ids, "cifSha256": cif_sha256(cif),
            "coreMinutes": round(sum(r["minutes"] for r in records.values()), 1),
            "maxPeakMB": max(r["peakMB"] for r in records.values()), "workerVersion": __version__,
            "runtimeS": round(time.time() - t0)}
