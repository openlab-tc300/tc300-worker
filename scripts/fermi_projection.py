"""Where do the electron states at the Fermi level sit? Lowdin projection from pw.x output files.

Replaces projwfc.x: in the MSYS2 build of Quantum ESPRESSO 7.6 every program crashes when it reads a saved run.
Reads tmp/x.save (data-file-schema.xml, wfc*.hdf5, the UPF files). Norm-conserving, ultrasoft and PAW.
Built-in check: <psi|S|psi> must be 1 for every state used, which fails if the projectors or overlaps are wrong.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
from scipy.special import spherical_jn

RY_EV, HA_EV = 13.605693123, 27.211386246


def _nums(t):
    return np.array(re.sub(r"[dD](?=[+-]\d)", "E", t).split(), float)


def read_upf(path):
    """{'beta': [(l, r*beta)], 'chi': [(l, r*chi)], 'q': matrix, 'r', 'rab'} from a UPF file (version 1 or 2)."""
    t = Path(path).read_text(errors="replace")
    if "<UPF version=\"2" not in t:
        return _read_upf1(t)

    def tag(name):
        m = re.search(rf"<{re.escape(name)}(\s[^>]*)?>(.*?)</{re.escape(name)}>", t, re.S)
        return (m[1] or "", m[2]) if m else None

    def attr(a, k):
        return re.search(rf'\b{k}\s*=\s*"\s*([^"]*?)\s*"', a)[1]
    r, rab = _nums(tag("PP_R")[1]), _nums(tag("PP_RAB")[1])
    beta, chi = [], []
    while (x := tag(f"PP_BETA.{len(beta) + 1}")):
        beta.append((int(attr(x[0], "angular_momentum")), _nums(x[1])))
    while (x := tag(f"PP_CHI.{len(chi) + 1}")):
        chi.append((int(attr(x[0], "l")), _nums(x[1]), float(attr(x[0], "occupation"))))
    q = tag("PP_Q")
    q = _nums(q[1]).reshape(len(beta), len(beta)) if q else np.zeros((len(beta),) * 2)
    return {"r": r, "rab": rab, "beta": beta, "chi": [(a, b) for a, b, o in chi if o >= 0], "q": q}


def _read_upf1(t):
    def sec(name):
        return re.search(rf"<{name}>(.*?)</{name}>", t, re.S)[1]
    beta = []
    for x in re.findall(r"<PP_BETA>(.*?)</PP_BETA>", t, re.S):
        head, npts, body = x.strip().split("\n", 2)
        beta.append((int(head.split()[1]), _nums(body)[:int(npts.split()[0])]))
    chi, r = [], _nums(sec("PP_R"))
    for m in re.finditer(r"^\s*\S+\s+(\d)\s+(-?[\d.]+)\s+Wavefunction\s*\n((?:[ \d.+\-EeDd]+\n)+)", sec("PP_PSWFC"), re.M):
        if float(m[2]) >= 0:
            chi.append((int(m[1]), _nums(m[3])[:len(r)]))
    q = np.zeros((len(beta),) * 2)
    for i, j, v in re.findall(r"^\s*(\d+)\s+(\d+)\s+\d+\s+i\s+j.*?\n\s*(\S+)\s+Q_int", t, re.M):
        q[int(i) - 1, int(j) - 1] = q[int(j) - 1, int(i) - 1] = float(v)
    return {"r": r, "rab": _nums(sec("PP_RAB")), "beta": beta, "chi": chi, "q": q}


def _radial(l, f, r, rab, qs):
    """4 pi * integral of r * (r f) * j_l(q r), Simpson on the UPF mesh."""
    n = min(len(f), len(r))
    n -= (n + 1) % 2
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4, 2
    g = r[:n] * f[:n] * rab[:n] * w / 3
    return 4 * np.pi * np.array([np.dot(g, spherical_jn(l, q * r[:n])) for q in qs])


def _ylm(l, v):
    """Real spherical harmonics, rows m; v = vectors (n, 3)."""
    q = np.linalg.norm(v, axis=1)
    x, y, z = (v / np.where(q > 1e-9, q, 1)[:, None]).T
    if l == 0:
        return np.full((1, len(v)), np.sqrt(1 / (4 * np.pi)))
    if l == 1:
        return np.sqrt(3 / (4 * np.pi)) * np.array([x, y, z])
    if l == 2:
        return np.sqrt(15 / (4 * np.pi)) * np.array([x * y, y * z, z * x, (x * x - y * y) / 2,
                                                     (2 * z * z - x * x - y * y) / (2 * np.sqrt(3))])
    if l == 3:
        c = np.sqrt(7 / (4 * np.pi))
        return c * np.array([z * (2 * z * z - 3 * x * x - 3 * y * y) / 2,
                             np.sqrt(3 / 8) * x * (4 * z * z - x * x - y * y),
                             np.sqrt(3 / 8) * y * (4 * z * z - x * x - y * y),
                             np.sqrt(15) / 2 * z * (x * x - y * y), np.sqrt(15) * x * y * z,
                             np.sqrt(5 / 8) * x * (x * x - 3 * y * y), np.sqrt(5 / 8) * y * (3 * x * x - y * y)])
    raise RuntimeError(f"angular momentum {l}")


def fermi_projection(save: Path, degauss_ry=0.01, light=("H", "B", "C")) -> dict:
    root = ET.parse(save / "data-file-schema.xml").getroot()
    out = root.find("output")
    cell = np.array([_nums(out.find(f"atomic_structure/cell/a{i}").text) for i in (1, 2, 3)])
    vol = abs(np.linalg.det(cell))
    atoms = [(a.get("name"), _nums(a.text)) for a in out.find("atomic_structure/atomic_positions")]
    files = {s.get("name"): s.find("pseudo_file").text.strip() for s in out.find("atomic_species").iter("species")}
    bs = out.find("band_structure")
    ef = float(bs.find("fermi_energy").text) * HA_EV
    ks = bs.findall("ks_energies")
    wk = np.array([float(k.find("k_point").get("weight")) for k in ks])
    wk /= wk.sum()
    sig = degauss_ry * RY_EV
    qmax = np.sqrt(2 * float(out.find("basis_set/ecutwfc").text)) + 0.5
    grid = np.arange(0, qmax + 0.02, 0.01)
    pp = {}
    for el, f in files.items():
        u = read_upf(save / f)
        u["tb"] = [(l, _radial(l, b, u["r"], u["rab"], grid)) for l, b in u["beta"]]
        u["tc"] = [(l, _radial(l, c, u["r"], u["rab"], grid)) for l, c in u["chi"]]
        pp[el] = u

    def orbitals(table, v, qn, phase):
        rows = []
        for l, tb in table:
            rows.append((-1j) ** l * np.interp(qn, grid, tb) * _ylm(l, v) * phase / np.sqrt(vol))
        return rows
    dos = 0.0
    on = np.zeros(len(atoms))
    worst = 0.0
    for ik, k in enumerate(ks):
        e = _nums(k.find("eigenvalues").text) * HA_EV
        g = np.exp(-((e - ef) / sig) ** 2) / (sig * np.sqrt(np.pi))
        use = np.flatnonzero(g > 1e-6)
        if not len(use):
            continue
        with h5py.File(save / f"wfc{ik + 1}.hdf5") as h:
            mi = h["MillerIndices"]
            b = np.array([mi.attrs[f"bg{i}"] for i in (1, 2, 3)])
            v = np.asarray(h.attrs["xk"]) + mi[()] @ b
            c = h["evc"][()][use]
            psi = (c[:, 0::2] + 1j * c[:, 1::2]) * float(h.attrs["scale_factor"])
        qn = np.linalg.norm(v, axis=1)
        phi, owner, s_phi_extra, s_psi_extra = [], [], [], []
        bs_all, q_all = [], []
        for ia, (el, tau) in enumerate(atoms):
            ph = np.exp(-1j * (v @ tau))
            for block in orbitals(pp[el]["tc"], v, qn, ph):
                phi.append(block)
                owner += [ia] * len(block)
            br = orbitals(pp[el]["tb"], v, qn, ph)
            if br and np.any(pp[el]["q"]):
                ls = [l for l, _ in pp[el]["tb"]]
                off = np.cumsum([0] + [2 * l + 1 for l in ls])
                Q = np.zeros((off[-1],) * 2)
                for i, li in enumerate(ls):
                    for j, lj in enumerate(ls):
                        if li == lj:
                            Q[off[i]:off[i + 1], off[j]:off[j + 1]] = pp[el]["q"][i, j] * np.eye(2 * li + 1)
                bs_all.append(np.vstack(br))
                q_all.append(Q)
        phi = np.vstack(phi)
        O = phi.conj() @ phi.T
        A = phi.conj() @ psi.T
        norm = np.einsum("ij,ij->i", psi.conj(), psi).real
        for B, Q in zip(bs_all, q_all):
            bp, bf = B.conj() @ psi.T, B.conj() @ phi.T
            O = O + bf.conj().T @ Q @ bf
            A = A + bf.conj().T @ Q @ bp
            norm = norm + np.einsum("in,ij,jn->n", bp.conj(), Q, bp).real
        w, U = np.linalg.eigh(O)
        P = np.abs((U / np.sqrt(w)) @ U.conj().T @ A) ** 2
        worst = max(worst, float(np.abs(norm - 1).max()))
        gw = 2 * wk[ik] * g[use]
        dos += gw.sum()
        np.add.at(on, np.array(owner), P @ gw)
    li = sum(x for x, (el, _) in zip(on, atoms) if re.match(r"[A-Z][a-z]?", el)[0] in light)
    return {"nEf": float(dos / len(atoms)), "lightShareEf": float(li / on.sum()), "projected": float(on.sum() / dos),
            "normError": worst, "fermiEV": ef, "kpoints": len(ks)}
