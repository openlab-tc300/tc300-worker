"""Competing phases for the convex hull, fetched from the Materials Project OPTIMADE endpoint.

No API key is needed. Only the crystal structures are used: every reference phase is relaxed
again with the SAME ML potential as the candidate, so the hull is internally consistent.
MP's own (DFT) hull data is used only to choose which phases to include.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

OPTIMADE_URL = "https://optimade.materialsproject.org/v1/structures"
FIELDS = ("nsites,chemical_formula_reduced,lattice_vectors,cartesian_site_positions,"
          "species_at_sites,species,elements,_mp_stability")
QUERY_TTL_S = 30 * 86400


class ReferenceError_(RuntimeError):
    pass


def _ehull(attrs: dict) -> float:
    st = attrs.get("_mp_stability") or {}
    for key in ("gga_gga+u", "gga_gga+u_r2scan", "r2scan"):
        v = (st.get(key) or {}).get("energy_above_hull")
        if v is not None:
            return float(v)
    return 99.0


def fetch_full_system(elements: list[str], cache_dir: Path, max_nsites: int = 40) -> list[dict]:
    """MP structures containing exactly these elements, all of them (no sub-systems). Cached."""
    return fetch_chemsys(elements, cache_dir, max_nsites=max_nsites, full_only=True)


def fetch_chemsys(elements: list[str], cache_dir: Path, max_records: int = 3000,
                  max_nsites: int = 60, full_only: bool = False) -> list[dict]:
    """All MP structures whose elements are a subset of `elements` (cached on disk).
    full_only: only structures that contain every one of `elements`."""
    els = sorted(set(elements))
    cache = cache_dir / "optimade" / f"{'-'.join(els)}_n{max_nsites}{'_full' if full_only else ''}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < QUERY_TTL_S:
        return json.loads(cache.read_text())
    if full_only:
        flt = ("elements HAS ALL " + ",".join(f'"{e}"' for e in els)
               + f" AND nelements={len(els)} AND nsites<={max_nsites}")
    else:
        flt = "elements HAS ONLY " + ",".join(f'"{e}"' for e in els) + f" AND nsites<={max_nsites}"
    url = OPTIMADE_URL + "?" + urlencode({"filter": flt, "page_limit": 100, "response_fields": FIELDS})
    out: list[dict] = []
    http = requests.Session()
    http.headers["User-Agent"] = "tc300-worker"
    while url and len(out) < max_records:
        for attempt in range(4):
            try:
                r = http.get(url, timeout=120)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        else:
            raise ReferenceError_(f"OPTIMADE query failed: {url[:120]}")
        body = r.json()
        for d in body.get("data", []):
            a = d["attributes"]
            out.append({
                "id": d["id"],
                "formula": a["chemical_formula_reduced"],
                "nsites": a["nsites"],
                "elements": a["elements"],
                "ehull": _ehull(a),
                "lattice": a["lattice_vectors"],
                "positions": a["cartesian_site_positions"],
                "species_at_sites": a["species_at_sites"],
                "species": {s["name"]: s["chemical_symbols"][0] for s in a["species"]},
            })
        nxt = (body.get("links") or {}).get("next")
        url = nxt["href"] if isinstance(nxt, dict) else nxt
        if url and url.startswith("http://"):
            url = "https://" + url[len("http://"):]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def select_references(records: list[dict], elements: list[str], max_phases: int = 40,
                      ehull_cutoff_ev: float = 0.05, exclude_formula: str | None = None) -> list[dict]:
    """Lowest-energy MP polymorph per composition, within `ehull_cutoff_ev` of MP's hull.

    Every element is always included (its lowest MP polymorph). Capped at `max_phases`
    (elements first, then by MP E_hull). `exclude_formula` (reduced formula) is used by
    the validation run to compare a known compound against everything except itself.
    """
    from pymatgen.core import Composition
    # OPTIMADE writes reduced formulas alphabetically ("H2Mg"); compare as pymatgen compositions.
    excl = Composition(exclude_formula).reduced_formula if exclude_formula else None
    best: dict[str, dict] = {}
    for r in records:
        if excl and len(r["elements"]) > 1 and Composition(r["formula"]).reduced_formula == excl:
            continue
        cur = best.get(r["formula"])
        if cur is None or (r["ehull"], r["nsites"]) < (cur["ehull"], cur["nsites"]):
            best[r["formula"]] = r
    elems = []
    for el in elements:
        cands = [r for r in best.values() if r["elements"] == [el]]
        if not cands:
            raise ReferenceError_(f"no elemental reference for {el} with <= max sites in MP OPTIMADE")
        elems.append(min(cands, key=lambda r: (r["ehull"], r["nsites"])))
    others = sorted((r for r in best.values() if len(r["elements"]) > 1 and r["ehull"] <= ehull_cutoff_ev),
                    key=lambda r: (r["ehull"], r["nsites"]))
    return elems + others[: max(0, max_phases - len(elems))]


def to_structure(rec: dict):
    from pymatgen.core import Lattice, Structure
    species = [rec["species"][s] for s in rec["species_at_sites"]]
    return Structure(Lattice(rec["lattice"]), species, rec["positions"], coords_are_cartesian=True)
