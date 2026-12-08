# tc300-worker

Volunteer compute worker for **OpenLab · T<sub>c</sub> = 300 K**, the open search for a superconductor that
works at room temperature and ambient pressure (https://lovely-pie-745ca3.netlify.app).

This is **Stage 1: the ML stability screen**. Every number it produces is labelled

> **ML-computed, approximate — not DFT**

It uses a machine-learning model of atomic forces (MACE-MP-0), not quantum-mechanical (DFT) calculations.
It is much better than an AI guess, and much worse than DFT. It does **not** compute T<sub>c</sub>.

---

## What it computes

For each open candidate on the board that has a crystal structure (CIF):

1. **Relaxation at 0 GPa.** Atoms and cell are relaxed with the MACE-MP-0b3 (medium) universal
   interatomic potential, keeping the space group, until forces are below 0.005 eV/Å.
2. **E<sub>hull</sub> (thermodynamic stability).** Competing phases in the same chemical system are fetched from
   the Materials Project OPTIMADE service (no account needed): every element, plus the lowest-energy
   structure of each compound within 50 meV/atom of Materials Project's own hull, at most 40 phases and
   60 atoms per cell. Each one is relaxed **with the same ML model**, so the hull is internally consistent,
   and pymatgen measures how far the candidate sits above it. Relaxed reference energies are cached on disk.
3. **Phonons (dynamical stability).** Finite displacements (0.01 Å) with phonopy on a supercell of at least
   ~10 Å per side (at most 250 atoms), then frequencies on a Γ-centred q-mesh. A mode counts as imaginary
   only if it is below **−0.3 THz** (≈ −10 cm⁻¹); smaller values are numerical noise near Γ. The stored
   number is the largest count of imaginary modes at any q-point.
4. **Verdict.** E<sub>hull</sub> ≤ 50 meV/atom and no imaginary modes → **"Stable (ML), Tc not computed"**
   (status `ml_stable`). Otherwise **"Unstable (ML)"** (status `refuted`, archived in the graveyard).

Each result carries a provenance record (model and version, package versions, hardware, supercell, q-mesh,
tolerances, number of reference phases, SHA-256 of the input CIF, runtime, worker id), under 2 KB.

## What it does not do

* **No T<sub>c</sub>.** Stage 1 says nothing about superconductivity, only whether the structure is plausibly stable.
* **Not DFT.** ML potentials have typical energy errors of a few tens of meV/atom and can be badly wrong far
  from the materials they were trained on (see the H<sub>3</sub>S result below).
* **No invented structures.** A candidate without a usable CIF (missing, unreadable, disordered, overlapping
  atoms, or not matching its formula) is skipped: the lease is released and the reason is recorded.
* No energy corrections (Materials Project's MP2020 corrections are not applied); this mainly affects
  oxides, fluorides and some transition-metal compounds.

## Install

You need **Python 3.10–3.12** (tested on 3.12) and 3–5 GB of disk (5 GB with the CUDA build of PyTorch).

### Windows (PowerShell)

```powershell
git clone https://github.com/openlab-tc300/tc300-worker
cd tc300-worker
python -m venv .venv
.venv\Scripts\activate
# NVIDIA GPU: install the CUDA build of PyTorch first (skip this line for CPU only)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install .
```

### Linux / macOS

```bash
git clone https://github.com/openlab-tc300/tc300-worker
cd tc300-worker
python3 -m venv .venv
source .venv/bin/activate
# NVIDIA GPU on Linux: pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install .
```

The first run downloads the MACE-MP-0b3 model file (~80 MB) into `~/.cache/mace`.

## Run

```bash
tc300-worker validate              # run the known-answer tests below (offline), ~5 min
tc300-worker compute my.cif        # Stage 1 on a local file, offline, nothing sent anywhere
tc300-worker run --dry-run         # read the live board, compute the next candidate, write nothing
tc300-worker handle @yourname      # your public name on the leaderboard
tc300-worker run                   # lease -> compute -> submit, repeat; Ctrl+C to stop
tc300-worker run --once            # just one candidate
tc300-worker propose my.cif --program hydrides [--rationale "..."] [--compute]
tc300-worker list                  # candidates currently open for Stage 1 (read-only)
```

Options: `--device cpu|cuda|auto`, `--cache-dir PATH`, `--program NAME` (for `run`).

**Identity.** On the first write the worker signs in anonymously and keeps its id and refresh token in
`%APPDATA%\tc300-worker\config.json` (Windows) or `~/.config/tc300-worker/config.json` (Linux/macOS), so it
keeps the same identity and points. Delete the file to start over. Nothing else about you is stored.
`run --dry-run`, `list`, `compute` and `validate` never sign in and never write.

## How long it takes, hardware

| | first run in a chemical system | later runs (references cached) |
|---|---|---|
| NVIDIA RTX 3080 (CUDA, float64) | 1–4 min | 2–15 s |
| 16-core CPU only | 1–12 min | 5–30 s |

Most of the first-run time is relaxing the reference phases; those are cached. The CPU and GPU give the same numbers. Because the model runs in double precision, a gaming GPU is only about 1–3x faster than a 16-core CPU. Any NVIDIA GPU with CUDA
helps; AMD/Apple GPUs are not used (the CPU path works everywhere). 8 GB RAM is enough. A lease lasts
15 minutes and the worker renews it every 4 minutes while it computes.

## Validation (known answers, run offline)

Structures are built from published lattice parameters (`tc300_worker/validation.py`, CIFs in
`validation/validation-cifs/`). Results from 2026-12-08, MACE-MP-0b3 medium, float64:

| Material | Expected at 0 GPa | E<sub>hull</sub> (meV/atom) | Imag. modes | Verdict | GPU time (cold / warm) | CPU time (cold) |
|---|---|---|---|---|---|---|
| MgB<sub>2</sub>, P6/mmm (a=3.086, c=3.524 Å; Nagamatsu 2001) | stable | 3.5 | 0 | Stable (ML) ✔ | 60 s / 14 s | 71 s |
| MgH<sub>2</sub>, rutile (Bortz 1999) | stable | 0.0 (−170 without its own MP entry) | 0 | Stable (ML) ✔ | 32 s / 4 s | 47 s |
| H<sub>3</sub>S, Im-3m at its ~150 GPa lattice (Einaga 2016) | unstable | 500 | 0 (DFT: unstable) | Unstable (ML) ✔ | 245 s / 4 s | 700 s |
| Mg on a simple-cubic lattice (made up) | unstable | 357 | 2 (lowest −4.6 THz) | Unstable (ML) ✔ | 4 s / 2 s | 3 s |

Honest notes:
* **MgB<sub>2</sub>** comes out 3.5 meV/atom above the Mg–MgB<sub>4</sub> line (DFT puts it on the hull). That is within
  the model's error and well inside the 50 meV limit.
* **MgH<sub>2</sub>** is 170 meV/atom below the Mg + H<sub>2</sub> line when its own Materials Project entry is left out,
  so the "on the hull" result is not circular.
* **H<sub>3</sub>S** is refuted for the right reason (far above H<sub>2</sub>S + H<sub>2</sub>), but the ML model gets its physics
  wrong: at the 150 GPa geometry it predicts −92 GPa (tension) instead of about +150 GPa, the cell shrinks
  16 % on relaxation, and it finds no imaginary phonons where DFT does. **Treat Stage 1 results for
  unusual hydrogen bonding (compressed hydrides) with particular caution.** The run details record the
  model's pressure at the input geometry; a large value is a warning sign.

## Data model (shared with the website and `firestore.rules`)

Candidate documents live in `artifacts/tc300-lab/public/data/candidates/{id}`.

* AI-guess fields, written only by the website's Gemini agent or by contributors: `eHullMeV`,
  `imaginaryModes`, `predictedTcK`, `lambdaEP`. **The worker never writes them.**
* Stage 1 fields, written only by the worker that holds the lease:
  `mlEHullMeV` (0–10000), `mlImaginaryModes` (integer 0–1000), `mlStage1` (provenance map, `label` must be
  exactly "ML-computed, approximate — not DFT", `cifSha256` must equal the SHA-256 of the stored CIF,
  `workerUid` must be the writer, `completedAt` is server time).
* `mlSkip` (`reason`, `cifSha256`, `workerUid`, `at`): a worker could not run Stage 1 on this CIF. Workers do
  not lease it again unless the CIF changes; people can still screen it on the website.
* Status values: `conjecture`, `in_work`, `checked` (AI-screened), **`ml_stable`** (Stage 1 passed,
  Tc not computed), `refuted`.

What the worker may write (enforced by the rules):

| Action | Allowed when |
|---|---|
| Propose (`source: 'worker'`) | has a CIF (≤ 2000 characters), AI-guess fields are null, status open or leased to itself |
| Lease | candidate is `conjecture`, `checked` (AI-screened) or has an expired lease; done in a transaction |
| Heartbeat | it holds the lease |
| Release | it holds the lease; back to `conjecture` (or `checked` if the AI numbers pass), optional `mlSkip` |
| Submit Stage 1 | it holds the lease, no Stage 1 result yet, only `ml*` + status + lease fields + `refereeLog`, status must match the ML numbers |
| Graveyard, feed, points | same rules as the website |

**Later stages (not built yet, not designed out).** Stage 2 = an independent re-check by a second worker:
it will lease `ml_stable` candidates (rules to add: lease from `ml_stable`, release back to `ml_stable`,
submit an `mlStage2` map whose `workerUid` must differ from `mlStage1.workerUid`). Stage 3 = DFT and
electron-phonon (EPW) T<sub>c</sub> on candidates that pass Stage 2. Each stage adds its own fields; earlier
results are never overwritten.

## Tests

```bash
pip install -e .[test] && pytest tests          # fast unit tests

cd rules-tests && npm install                   # needs Node 20+ and Java 11+
npx firebase emulators:exec --only firestore,auth --project demo-tc300 \
  "node --test rules.test.mjs && python worker_e2e.py"
```

`rules.test.mjs` checks every website write and every worker write against the site's
`firestore.rules` (allowed and denied cases). `worker_e2e.py` runs the real worker CLI against the
emulators. Both expect the site repository next to this one (`../tc300-site/firestore.rules`) or
`RULES_PATH` pointing to the rules file. If you have no Java 11+, `pip install jdk4py` gives a portable
runtime: point `JAVA_HOME` at its `java-runtime` folder.

## Credits and licences

* Code: MIT (see `LICENSE`).
* MACE and the MACE-MP-0 foundation models: ACEsuit, https://github.com/ACEsuit/mace and
  https://github.com/ACEsuit/mace-mp (Batatia et al., "A foundation model for atomistic materials chemistry",
  arXiv:2401.00096; please cite it if you use results from this worker). The MACE-MP-0b3 model is
  MIT-licensed (per https://github.com/ACEsuit/mace-foundations); this worker downloads it, it does not ship it.
* Reference structures: Materials Project (CC BY 4.0), via OPTIMADE, https://optimade.materialsproject.org.
* pymatgen, ASE, phonopy, spglib, PyTorch: their respective open-source licences.
