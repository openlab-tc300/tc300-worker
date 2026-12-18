"""Fast ML Tc estimate, for RANKING candidates only.  "ML-computed, approximate — not DFT".

Method (chosen after a benchmark, see PHASE1-TC-REPORT.md):

1. Phonons of the MACE-relaxed structure (same phonopy settings as Stage 1), projected onto each
   atom (site-projected phonon DOS).
2. BETE-NET "CPD" ensemble (Gibson, Hire, Hennig et al., "Accelerating superconductor discovery
   through tempered deep learning of the electron-phonon spectral function", npj Comput. Mater. 11, 7
   (2025), arXiv:2401.16611; code and weights github.com/henniggroup/BETE-NET, Apache-2.0,
   commit 56bc783). It predicts the Eliashberg function a2F(w) on 0-100 meV from the crystal graph
   plus the site-projected phonon DOS. The paper fed DFT phonons; here we feed MACE phonons
   (a substitution we benchmark ourselves). The "CSO" ensemble (structure only) is also available.
3. lambda, omega_log, omega_2 from a2F, then Allen-Dynes Tc for mu* = 0.10 and 0.13.

Known blind spots (also written into every result):
- BETE-NET never sees electrons: it cannot tell a metal from an insulator. A separate, crude
  electron-count check (`metal_check`) flags compounds that are probably insulating.
- a2F is only predicted up to 100 meV. Hydrogen modes (100-250 meV) are cut off: hydride
  estimates are out of the training domain and are flagged.
- Training data: 806 DFT e-ph calculations (mostly elements and simple intermetallics, many heavy
  elements, lambda median 0.35). `in_training_set` reports overlap by reduced formula.

The network code below is a lightly adapted copy of BETE-NET utils/model.py (Apache-2.0,
Copyright the BETE-NET authors), itself built on e3nn's gate_points_2101 example network.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

LABEL = "ML-computed, approximate — not DFT"
MODEL_NAME = "BETE-NET CPD (ensemble)"
BETENET_COMMIT = "56bc783908a60e8a15e31b60018e6f3c3e48f593"
BETENET_URL = "https://raw.githubusercontent.com/henniggroup/BETE-NET/" + BETENET_COMMIT
CITATION = ("Gibson, Hire, Hennig et al., npj Comput. Mater. 11, 7 (2025), arXiv:2401.16611; "
            "BETE-NET Apache-2.0")
N_MODELS_DEFAULT = 20                     # of the 100 published ensemble members
FREQ_BINS = np.arange(0.25, 101, 2)       # meV, 51 bins (BETE-NET's grid)
KB_MEV_PER_K = 0.08617                    # value used by BETE-NET's own notebooks
THZ_TO_MEV = 4.135667696
R_MAX = 4.0
# Mean number of neighbours (r < 4 A, self included) over the 806 training structures, recomputed
# from BETE-NET's structures/ folder exactly as its get_neighbors() does. Not stored in the weights.
NUM_NEIGHBORS = 16.84626135569532
MU_STAR = (0.10, 0.13)
TRAINING_FORMULAS_FILE = Path(__file__).with_name("data") / "betenet_training_formulas.json"


# ---------------------------------------------------------------- Eliashberg moments, Allen-Dynes
def lambda_from_a2f(w_mev, a2f) -> float:
    """lambda = 2 * integral a2F(w)/w dw (same discretisation as BETE-NET's notebooks)."""
    w = np.asarray(w_mev, float)
    a = np.asarray(a2f, float)
    dw = np.diff(w)
    return float(2.0 * np.sum(a[1:] / w[1:] * dw))


def omega_log_mev(w_mev, a2f, lam) -> float:
    w = np.asarray(w_mev, float)
    a = np.asarray(a2f, float)
    if lam <= 0:
        return 0.0
    s = np.sum(a[1:] * np.log(w[1:]) / w[1:] * np.diff(w))
    return float(math.exp(2.0 * s / lam))


def omega_2_mev(w_mev, a2f, lam) -> float:
    w = np.asarray(w_mev, float)
    a = np.asarray(a2f, float)
    if lam <= 0:
        return 0.0
    return float(math.sqrt(max(0.0, 2.0 * np.sum(a[1:] * w[1:] * np.diff(w)) / lam)))


def allen_dynes_tc(lam: float, omega_log_k: float, mu_star: float = 0.10,
                   omega_2_k: float | None = None) -> float:
    """Allen-Dynes (1975) Tc in K.

    Without omega_2: the modified McMillan formula  Tc = w_log/1.2 * exp(-1.04(1+l)/(l - mu*(1+0.62 l))).
    With omega_2: also the strong-coupling (f1) and spectral-shape (f2) corrections.
    Returns 0 when the exponent's denominator is not positive (no superconductivity in this formula).
    """
    den = lam - mu_star * (1.0 + 0.62 * lam)
    if lam <= 0 or omega_log_k <= 0 or den <= 0:
        return 0.0
    tc = omega_log_k / 1.2 * math.exp(-1.04 * (1.0 + lam) / den)
    if omega_2_k is not None and omega_2_k > 0:
        lam1 = 2.46 * (1.0 + 3.8 * mu_star)
        f1 = (1.0 + (lam / lam1) ** 1.5) ** (1.0 / 3.0)
        r = omega_2_k / omega_log_k
        lam2 = 1.82 * (1.0 + 6.3 * mu_star) * r
        f2 = 1.0 + (r - 1.0) * lam ** 2 / (lam ** 2 + lam2 ** 2)
        tc *= f1 * f2
    return float(tc)


def moments_and_tc(a2f) -> dict:
    lam = lambda_from_a2f(FREQ_BINS, a2f)
    wlog = omega_log_mev(FREQ_BINS, a2f, lam) / KB_MEV_PER_K
    w2 = omega_2_mev(FREQ_BINS, a2f, lam) / KB_MEV_PER_K
    out = {"lambda": lam, "omegaLogK": wlog, "omega2K": w2}
    for mu in MU_STAR:
        out[f"tcK_mu{int(round(mu * 100)):03d}"] = allen_dynes_tc(lam, wlog, mu, w2)
    return out


# ---------------------------------------------------------------- crude metal / insulator check
_NONMETAL = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Ge", "As", "Se", "Br", "Sb", "Te", "I"}


def metal_check(formula: str) -> dict:
    """Electron counting only (not a band structure). Returns {'verdict', 'reason'}.

    - element: metal unless it is a non-metal;
    - only s/p-block elements and the formula is charge-balanced with common oxidation states
      (MgO, NaCl, MgH2, LiAlH4): 'likely-insulator';
    - only s/p-block and NOT balanceable (MgB2, CaC6, SrB3C3): 'likely-metal' (electron or hole surplus);
    - contains d/f elements: 'unknown' (d-electron counting is not attempted here).
    """
    from pymatgen.core import Composition
    comp = Composition(formula)
    els = [e for e in comp.elements]
    if len(els) == 1:
        sym = els[0].symbol
        return ({"verdict": "likely-insulator", "reason": f"{sym} is a non-metal"} if sym in _NONMETAL
                else {"verdict": "likely-metal", "reason": "elemental metal"})
    if any(e.is_transition_metal or e.is_lanthanoid or e.is_actinoid for e in els):
        return {"verdict": "unknown", "reason": "contains d/f elements; needs a DFT band structure"}
    try:
        guesses = comp.oxi_state_guesses(all_oxi_states=False, max_sites=-1)
    except Exception:  # noqa: BLE001
        guesses = []
    # one integer oxidation state per element: pymatgen otherwise "balances" CaC6 as Ca+2 with a mix of
    # C-4/C+4 sites, which is not a closed-shell salt
    guesses = [g for g in guesses if all(abs(v - round(v)) < 1e-6 for v in g.values())]
    if guesses:
        g = ", ".join(f"{k}{v:+g}" for k, v in sorted(guesses[0].items()))
        return {"verdict": "likely-insulator", "reason": f"charge-balanced with common oxidation states ({g})"}
    return {"verdict": "likely-metal", "reason": "s/p compound not charge-balanced with common oxidation states"}


# ---------------------------------------------------------------- phonon input
def site_pdos_features(ph) -> tuple[np.ndarray, dict]:
    """Site-projected phonon DOS on BETE-NET's 51-bin grid (states/meV per atom, ~3 per atom).

    `ph` is a phonopy object with force constants. Uses the same smoothing as BETE-NET's
    process_phdos (interpolate to 0.1 meV, Savitzky-Golay 101/3, sample bins, clip < 0).
    """
    from scipy.signal import savgol_filter
    ph.run_mesh(30.0, is_gamma_center=True, with_eigenvectors=True, is_mesh_symmetry=False)
    fmax_thz = float(np.max(ph.get_mesh_dict()["frequencies"]))
    ph.run_projected_dos(freq_min=0.0, freq_max=max(fmax_thz, 1.0) * 1.05 + 0.5,
                         freq_pitch=0.1 / THZ_TO_MEV * 2, sigma=0.5 / THZ_TO_MEV)
    pd = ph.get_projected_dos_dict()
    x = np.asarray(pd["frequency_points"]) * THZ_TO_MEV
    ys = np.asarray(pd["projected_dos"]) / THZ_TO_MEV            # (natoms, nfreq), per meV
    xl = np.arange(0.25, 101, 0.1)
    feats = []
    for y in ys:
        yl = np.interp(xl, x, y, left=0.0, right=0.0)
        yl = savgol_filter(yl, 101, 3, mode="interp")
        f = np.interp(FREQ_BINS, xl, yl)
        feats.append(np.where(f > 0, f, 0.0))
    total = ys.sum(axis=0)
    norm = float(np.trapezoid(total, x)) or 1.0
    above = float(np.trapezoid(np.where(x > 100.25, total, 0.0), x)) / norm
    info = {"maxFreqMeV": round(fmax_thz * THZ_TO_MEV, 1), "fracAbove100meV": round(above, 3),
            "perAtomIntegral": round(norm / len(ys), 2)}
    return np.asarray(feats), info


# ---------------------------------------------------------------- the network (BETE-NET, Apache-2.0)
def _build_network(phdos: bool):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    # e3nn 0.4.4 loads its own constants.pt with a pickled `slice`; torch >= 2.6 needs it allow-listed
    # (MACE does the same when it is imported first). `slice` is a builtin, nothing executable.
    torch.serialization.add_safe_globals([slice])
    from e3nn import o3
    from e3nn.math import soft_one_hot_linspace
    from e3nn.nn import Dropout, FullyConnectedNet, Gate
    from e3nn.o3 import FullyConnectedTensorProduct, TensorProduct

    # --- copied from e3nn 0.4.4 nn/models/gate_points_2101.py (MIT licence, (c) 2020 The Regents of
    # the University of California / LBNL); only change: torch_scatter.scatter -> index_add_, so
    # torch_geometric / torch_cluster / torch_scatter are not needed.
    class Convolution(nn.Module):
        def __init__(self, irreps_in, irreps_node_attr, irreps_edge_attr, irreps_out, number_of_basis,
                     radial_layers, radial_neurons, num_neighbors):
            super().__init__()
            self.irreps_in = o3.Irreps(irreps_in)
            self.irreps_node_attr = o3.Irreps(irreps_node_attr)
            self.irreps_edge_attr = o3.Irreps(irreps_edge_attr)
            self.irreps_out = o3.Irreps(irreps_out)
            self.num_neighbors = num_neighbors
            self.sc = FullyConnectedTensorProduct(self.irreps_in, self.irreps_node_attr, self.irreps_out)
            self.lin1 = FullyConnectedTensorProduct(self.irreps_in, self.irreps_node_attr, self.irreps_in)
            irreps_mid, instructions = [], []
            for i, (mul, ir_in) in enumerate(self.irreps_in):
                for j, (_, ir_edge) in enumerate(self.irreps_edge_attr):
                    for ir_out in ir_in * ir_edge:
                        if ir_out in self.irreps_out:
                            k = len(irreps_mid)
                            irreps_mid.append((mul, ir_out))
                            instructions.append((i, j, k, "uvu", True))
            irreps_mid = o3.Irreps(irreps_mid)
            irreps_mid, p, _ = irreps_mid.sort()
            instructions = [(i1, i2, p[io], mode, tr) for i1, i2, io, mode, tr in instructions]
            tp = TensorProduct(self.irreps_in, self.irreps_edge_attr, irreps_mid, instructions,
                               internal_weights=False, shared_weights=False)
            self.fc = FullyConnectedNet([number_of_basis] + radial_layers * [radial_neurons] + [tp.weight_numel],
                                        torch.nn.functional.silu)
            self.tp = tp
            self.lin2 = FullyConnectedTensorProduct(irreps_mid, self.irreps_node_attr, self.irreps_out)

        def forward(self, node_input, node_attr, edge_src, edge_dst, edge_attr, edge_length_embedded):
            weight = self.fc(edge_length_embedded)
            x = node_input
            s = self.sc(x, node_attr)
            x = self.lin1(x, node_attr)
            ef = self.tp(x[edge_src], edge_attr, weight)
            agg = ef.new_zeros((x.shape[0], ef.shape[1])).index_add_(0, edge_dst, ef)
            x = agg.div(self.num_neighbors ** 0.5)
            x = self.lin2(x, node_attr)
            c_s, c_x = math.sin(math.pi / 8), math.cos(math.pi / 8)
            m = self.sc.output_mask
            c_x = (1 - m) + c_x * m
            return c_s * s + c_x * x

    def smooth_cutoff(x):
        u = 2 * (x - 1)
        y = (math.pi * u).cos().neg().add(1).div(2)
        y[u > 0] = 0
        y[u < -1] = 1
        return y

    def tp_path_exists(irreps_in1, irreps_in2, ir_out):
        irreps_in1 = o3.Irreps(irreps_in1).simplify()
        irreps_in2 = o3.Irreps(irreps_in2).simplify()
        ir_out = o3.Irrep(ir_out)
        return any(ir_out in ir1 * ir2 for _, ir1 in irreps_in1 for _, ir2 in irreps_in2)
    # --- end of e3nn copy

    class CustomCompose(nn.Module):
        def __init__(self, first, second):
            super().__init__()
            self.first, self.second = first, second

        def forward(self, *inp):
            return self.second(self.first(*inp))

    class Net(nn.Module):
        def __init__(self, in_dim, em_dim, out_dim, layers=2, mul=32, lmax=1, max_radius=R_MAX,
                     number_of_basis=10, radial_layers=1, radial_neurons=100, num_neighbors=NUM_NEIGHBORS):
            super().__init__()
            self.max_radius, self.number_of_basis = max_radius, number_of_basis
            irreps_in = o3.Irreps(f"{em_dim}x0e")
            irreps_hidden = o3.Irreps([(mul, (l, p)) for l in range(lmax + 1) for p in [-1, 1]])
            irreps_out = o3.Irreps(f"{out_dim}x0e")
            irreps_node_attr = o3.Irreps(f"{em_dim}x0e")
            self.irreps_edge_attr = o3.Irreps.spherical_harmonics(lmax)
            irreps = irreps_in
            act = {1: F.silu, -1: torch.tanh}
            act_gates = {1: torch.sigmoid, -1: torch.tanh}
            self.layers = nn.ModuleList()
            self.drop_outs = nn.ModuleList()
            for _ in range(layers):
                sc = o3.Irreps([(m, ir) for m, ir in irreps_hidden
                                if ir.l == 0 and tp_path_exists(irreps, self.irreps_edge_attr, ir)])
                gated = o3.Irreps([(m, ir) for m, ir in irreps_hidden
                                   if ir.l > 0 and tp_path_exists(irreps, self.irreps_edge_attr, ir)])
                ir = "0e" if tp_path_exists(irreps, self.irreps_edge_attr, "0e") else "0o"
                gates = o3.Irreps([(m, ir) for m, _ in gated])
                gate = Gate(sc, [act[ir.p] for _, ir in sc], gates, [act_gates[ir.p] for _, ir in gates], gated)
                conv = Convolution(irreps, irreps_node_attr, self.irreps_edge_attr, gate.irreps_in,
                                   number_of_basis, radial_layers, radial_neurons, num_neighbors)
                irreps = gate.irreps_out
                self.layers.append(CustomCompose(conv, gate))
            self.layers.append(Convolution(irreps, irreps_node_attr, self.irreps_edge_attr, irreps_out,
                                           number_of_basis, radial_layers, radial_neurons, num_neighbors))
            self.drop_outs.append(Dropout(irreps_out, 0.0))
            self.em = nn.Linear(in_dim, em_dim)

        def forward(self, d):
            x = F.relu(self.em(d["x"]))
            z = F.relu(self.em(d["z"]))
            src, dst, vec = d["edge_src"], d["edge_dst"], d["edge_vec"]
            sh = o3.spherical_harmonics(self.irreps_edge_attr, vec, True, normalization="component")
            ln = vec.norm(dim=1)
            emb = soft_one_hot_linspace(ln, 0.0, self.max_radius, self.number_of_basis,
                                        basis="gaussian", cutoff=False).mul(self.number_of_basis ** 0.5)
            attr = smooth_cutoff(ln / self.max_radius)[:, None] * sh
            for lay in self.layers:
                x = lay(x, z, src, dst, attr, emb)
            return torch.relu(x).mean(dim=0)       # mean over atoms (scatter_mean, one structure)

    in_dim = 118 + (51 if phdos else 0)
    return Net(in_dim=in_dim, em_dim=64, out_dim=51)


def featurize(atoms, site_pdos: np.ndarray | None):
    """Graph input exactly as BETE-NET's build_data (r_max 4 A, self-interaction edges)."""
    import torch
    from ase.data import atomic_masses
    from ase.neighborlist import neighbor_list
    pos = torch.tensor(atoms.positions, dtype=torch.float64)
    cell = torch.tensor(np.array(atoms.cell), dtype=torch.float64)
    i, j, S = neighbor_list("ijS", a=atoms, cutoff=R_MAX, self_interaction=True)
    vec = pos[torch.from_numpy(j)] - pos[torch.from_numpy(i)] + torch.tensor(S, dtype=torch.float64) @ cell
    Z = atoms.get_atomic_numbers()
    x = torch.zeros((len(atoms), 118), dtype=torch.float64)
    z = torch.zeros((len(atoms), 118), dtype=torch.float64)
    for k, zz in enumerate(Z):
        x[k, zz - 1] = float(atomic_masses[zz])
        z[k, zz - 1] = 1.0
    if site_pdos is not None:
        p = torch.tensor(site_pdos, dtype=torch.float64)
        x = torch.cat([x, torch.ones_like(p)], 1)
        z = torch.cat([z, p], 1)
    return {"x": x, "z": z, "edge_src": torch.from_numpy(i).long(), "edge_dst": torch.from_numpy(j).long(),
            "edge_vec": vec}


def model_dir(cache_dir: Path, kind: str) -> Path:
    return Path(cache_dir) / "betenet" / kind.upper()


def ensure_models(cache_dir: Path, kind: str = "cpd", n: int = N_MODELS_DEFAULT, log=print) -> list[Path]:
    """Download (once) n ensemble members from the pinned BETE-NET commit. ~19.7 MB each."""
    import requests
    d = model_dir(cache_dir, kind)
    d.mkdir(parents=True, exist_ok=True)
    first = 100 if kind == "cpd" else 0
    tag = "cpd" if kind == "cpd" else "cso"
    paths = []
    for k in range(first, first + n):
        f = d / f"model_{tag}_{k}.pt"
        if not f.exists():
            log(f"    downloading BETE-NET {kind.upper()}/{f.name}")
            r = requests.get(f"{BETENET_URL}/{kind.upper()}/{f.name}", timeout=300)
            r.raise_for_status()
            f.write_bytes(r.content)
        paths.append(f)
    return paths


_NETS: dict = {}


def load_ensemble(cache_dir: Path, kind: str = "cpd", n: int = N_MODELS_DEFAULT):
    import torch
    key = (str(cache_dir), kind, n)
    if key not in _NETS:
        nets = []
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            for f in ensure_models(cache_dir, kind, n):
                net = _build_network(phdos=(kind == "cpd"))
                net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
                net.eval()
                nets.append(net)
        finally:
            torch.set_default_dtype(old)
        _NETS[key] = nets
    return _NETS[key]


def predict_a2f(atoms, site_pdos, cache_dir: Path, kind: str = "cpd", n: int = N_MODELS_DEFAULT) -> np.ndarray:
    """(n_models, 51) predicted a2F on FREQ_BINS. CPU, float64 (deterministic)."""
    import torch
    nets = load_ensemble(cache_dir, kind, n)
    d = featurize(atoms, site_pdos if kind == "cpd" else None)
    with torch.no_grad():
        return np.stack([net(d).numpy() for net in nets])


def _training_formulas() -> dict:
    if TRAINING_FORMULAS_FILE.exists():
        return json.loads(TRAINING_FORMULAS_FILE.read_text())
    return {}


def in_training_set(formula: str) -> str | None:
    from pymatgen.core import Composition
    return _training_formulas().get(Composition(formula).reduced_formula)


def estimate(atoms, ph, cache_dir: Path, formula: str | None = None, n_models: int = N_MODELS_DEFAULT,
             with_cso: bool = True) -> dict:
    """Full estimate for a relaxed structure `atoms` with phonopy object `ph` (force constants set)."""
    formula = formula or atoms.get_chemical_formula(empirical=True)
    feats, info = site_pdos_features(ph)
    res = {"label": LABEL, "model": MODEL_NAME, "nModels": n_models, "citation": CITATION,
           "betenetCommit": BETENET_COMMIT[:7], "phononInput": info}
    preds = predict_a2f(atoms, feats, cache_dir, "cpd", n_models)
    mean = preds.mean(axis=0)
    m = moments_and_tc(mean)
    per = [moments_and_tc(p) for p in preds]
    res.update({k: round(v, 3) for k, v in m.items()})
    res["lambdaStd"] = round(float(np.std([p["lambda"] for p in per])), 3)
    res["tcK_mu010_p10_p90"] = [round(float(np.percentile([p["tcK_mu010"] for p in per], q)), 2) for q in (10, 90)]
    res["a2F"] = [round(float(v), 5) for v in mean]
    if with_cso:
        c = moments_and_tc(predict_a2f(atoms, None, cache_dir, "cso", n_models).mean(axis=0))
        res["cso"] = {k: round(v, 3) for k, v in c.items()}
    res["metalCheck"] = metal_check(formula)
    res["inTrainingSet"] = in_training_set(formula)
    flags = []
    if info["fracAbove100meV"] > 0.05:
        flags.append(f"{100 * info['fracAbove100meV']:.0f}% of phonon states above 100 meV (H modes?): "
                     "outside BETE-NET's 0-100 meV window, estimate unreliable")
    if res["metalCheck"]["verdict"] == "likely-insulator":
        flags.append("probably not a metal (electron count): a phonon-only model cannot see this; treat Tc as 0")
    res["flags"] = flags
    res["rankScoreK"] = 0.0 if res["metalCheck"]["verdict"] == "likely-insulator" else res["tcK_mu010"]
    return res


def estimate_structure(structure, settings=None, relax_first: bool = True, n_models: int = N_MODELS_DEFAULT,
                       with_cso: bool = True) -> dict:
    """Relax (Stage-1 settings) -> phonons -> BETE-NET. `structure` is a pymatgen Structure."""
    import time
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from . import pipeline as P
    st = settings or P.Settings()
    t0 = time.time()
    calc, device, _ = P.get_calculator(st.model, st.device)
    s = structure.get_primitive_structure()
    conv = True
    if relax_first:
        atoms, e, conv = P.relax(s, calc)
    else:
        atoms = AseAtomsAdaptor.get_atoms(s)
        atoms.calc = calc
    relaxed = AseAtomsAdaptor.get_structure(atoms)
    ph_info, ph = P.phonons(atoms, calc, return_ph=True)
    res = estimate(atoms, ph, st.cache_dir, relaxed.composition.reduced_formula, n_models, with_cso)
    res["structure"] = {"formula": relaxed.composition.reduced_formula, "natoms": len(atoms),
                        "spaceGroup": SpacegroupAnalyzer(relaxed, symprec=0.01).get_space_group_symbol(),
                        "relaxConverged": bool(conv),
                        "volumeChangePct": round(100 * (relaxed.volume / s.volume - 1), 1),
                        "imaginaryModes": ph_info["imaginaryModes"],
                        "minFreqTHz": round(ph_info["minFreqTHz"], 2)}
    if ph_info["imaginaryModes"] > 0:
        res["flags"].append(f"{ph_info['imaginaryModes']} imaginary phonon branches (dynamically unstable in MACE);"
                            " imaginary part of the DOS is dropped")
    res["runtimeS"] = round(time.time() - t0, 1)
    res["device"] = device
    return res


def a2f_digest(a2f) -> str:
    return hashlib.sha256(json.dumps([round(float(v), 6) for v in a2f]).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- ALIGNN2 Alexandria superconductor models
ALIGNN_MODEL_NAME = "ALIGNN2 alex_supercon (Tc, lambda, w_log)"
ALIGNN_VERSION = "alignn 2026.11.2 / alex_supercon_{Tc,la,wlog}"
ALIGNN_CITATION = ("ALIGNN: Choudhary & DeCost, npj Comput. Mater. 7, 185 (2021); Alexandria superconductor data: "
                   "Cerqueira, Sanna, Marques et al. (Alexandria database); NIST licence")
_ALIGNN_PROPS = ("alex_supercon_Tc", "alex_supercon_la", "alex_supercon_wlog")
_alignn_calc = None


def alignn_tc(structure) -> dict:
    """Structure-only Tc / lambda / w_log from the ALIGNN2 Alexandria models (no phonons needed).
    `structure` is a pymatgen Structure (use the relaxed one). Units as trained: Tc in K, w_log in K."""
    global _alignn_calc
    from pymatgen.io.ase import AseAtomsAdaptor
    if _alignn_calc is None:
        from alignn.ff.unified_calculator import AlignnUnifiedCalculator, AlignnUnifiedConfig
        _alignn_calc = AlignnUnifiedCalculator(AlignnUnifiedConfig(energy=False, forces=False, stress=False,
                                                                   properties=list(_ALIGNN_PROPS)))
    atoms = AseAtomsAdaptor.get_atoms(structure)
    _alignn_calc.calculate(atoms, properties=[])
    r = _alignn_calc.predictions()
    tc, lam, wlog = (float(r[k]) for k in _ALIGNN_PROPS)
    return {"model": ALIGNN_MODEL_NAME, "version": ALIGNN_VERSION, "label": LABEL,
            "tcK": round(max(tc, 0.0), 2), "tcRawK": round(tc, 2), "lambda": round(lam, 3), "omegaLogK": round(wlog, 1),
            "tcAllenDynesFromLaWlogK": round(allen_dynes_tc(max(lam, 0.0), max(wlog, 0.0), 0.10), 2)}


# ---------------------------------------------------------------- applicability gate (from the Phase-1 benchmark)
_UNCONVENTIONAL = ({"Cu", "O"}, {"Fe", "As"}, {"Fe", "Se"}, {"Fe", "P"}, {"Ni", "O"}, {"V", "Sb"}, {"Cs", "V", "Sb"})


def applicability(formula: str) -> tuple[bool, str]:
    """Is a phonon-mediated ML Tc number meaningful for this composition? Based on benchmark/alignn_benchmark.md
    and benchmark/tc_benchmark.md: both models fail on hydrides (Mg2IrH6 11 K / 0 K vs 160 K predicted) and on
    s/p-metal borides and carbides (MgB2 1 K / 0.2 K vs 39 K; CaC6 0.1 K / 0.6 K vs 11.5 K), and phonon models
    say nothing about cuprates, pnictides or kagome metals."""
    from pymatgen.core import Composition
    els = {e.symbol for e in Composition(formula).elements}
    if "H" in els:
        return False, "hydride: ML Tc models fail on hydrides (benchmark), number withheld"
    if any(u <= els for u in _UNCONVENTIONAL):
        return False, "likely unconventional superconductor family: phonon Tc models do not apply"
    has_tm = any(e.is_transition_metal for e in Composition(formula).elements)
    if els & {"B", "C"} and not has_tm:
        return False, "s/p-metal boride/carbide (MgB2/CaC6 type): models fail here (benchmark), number withheld"
    if metal_check(formula)["verdict"] == "likely-insulator":
        return False, "probably an insulator (electron count)"
    return True, "in domain: d-metal / intermetallic / TM carbide-nitride (benchmark Spearman ~0.7)"


def ml_tc_estimate(structure) -> dict:
    """Optional Stage-1b field 'mlTcEstimate' (local only, never part of the verdict). ALIGNN2 Alexandria
    model; the number is only given when the composition is inside the benchmarked domain."""
    f = structure.composition.reduced_formula
    ok, why = applicability(f)
    out = {"model": ALIGNN_MODEL_NAME, "version": ALIGNN_VERSION, "label": LABEL, "applicable": ok,
           "applicability": why, "usedInVerdict": False}
    if ok:
        a = alignn_tc(structure)
        out.update({"tcK": a["tcK"], "lambda": a["lambda"], "omegaLogK": a["omegaLogK"]})
    else:
        out["tcK"] = None
    return out
