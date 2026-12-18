# tc300-worker

Volunteer compute worker for **OpenLab · T<sub>c</sub> = 300 K**, the open search for a superconductor that
works at room temperature and ambient pressure (https://lovely-pie-745ca3.netlify.app).

This is **Stage 1: the ML stability screen**. Every number it produces is labelled

> **ML-computed, approximate — not DFT**

It uses a machine-learning model of atomic forces (since 2026-12-12: **Orb v3**; before: MACE-MP-0b3), not
quantum-mechanical (DFT) calculations. What changed on 2026-12-12 and why: `REVIEW-FIXES-REPORT.md`.
It is much better than an AI guess, and much worse than DFT. It does **not** compute T<sub>c</sub>.

---

## What it computes

For each open candidate on the board that has a crystal structure (CIF):

1. **Relaxation at 0 GPa.** Atoms and cell are relaxed with the Orb v3 universal interatomic potential
   (`orb-v3-conservative-inf-mpa`, float32-highest, neighbour cap 500; `--model mace-mp-0b3` selects the old model and reproduces the old
   numbers exactly, `--model mace-mpa-0` MACE-MPA-0), keeping the space group, until forces are below 0.005 eV/Å.
   The model is recorded in the provenance (`model`, `modelVersion`).
2. **E<sub>hull</sub> (thermodynamic stability).** Competing phases in the same chemical system are fetched from
   the Materials Project OPTIMADE service (no account needed): every element, plus the lowest-energy
   structure of each compound within 50 meV/atom of Materials Project's own hull, at most 40 phases and
   60 atoms per cell. Each one is relaxed **with the same ML model**, so the hull is internally consistent,
   and pymatgen measures how far the candidate sits above it. Relaxed reference energies are cached on disk.
3. **Phonons (dynamical stability).** Finite displacements (0.01 Å) with phonopy on a supercell of at least
   ~10 Å per side (at most 250 atoms), then frequencies on a Γ-centred q-mesh. A mode counts as imaginary
   only if it is below **−0.3 THz** (≈ −10 cm⁻¹); smaller values are numerical noise near Γ. The stored
   number is the largest count of imaginary modes at any q-point.
4. **Soft-mode following.** If there are imaginary modes, the atoms are pushed along the most unstable mode
   (±0.15 Å, at most 2 attempts, modulated cell ≤ 96 atoms, seeded from the CIF hash), relaxed without any
   symmetry constraint and re-checked with phonons. If that gives a lower-energy, dynamically stable
   *distortion of the same structure* (new space group), the verdict is about that child structure and the
   parent's imaginary modes are kept in the record (`softMode`). A collapse into a different structure type is
   recorded but not adopted (the parent stays refuted).
5. **Calibrated probability.** From the ML E<sub>hull</sub>, the model and the family (hydride / boride-carbide /
   oxide / other), `pStable` = P(DFT E<sub>hull</sub> ≤ 50 meV/atom) and `pMetastable` = P(within the family's
   metastable band: 150 for most compounds, none for hydrides and B-C frameworks), from an error model fitted on
   Materials Project DFT hull distances (`tc300_worker/calibration.py`, `benchmark/probability_calibration.md`).
6. **Hydrides, report only:** E<sub>hull</sub> with harmonic zero-point energy, and at 300 K with H<sub>2</sub> gas
   at 1 atm (NIST-JANAF), next to the static number (`thermo.py`). Competitors within 30 meV/atom of the static
   hull get their own phonons; the others are left out of the corrected hull.
7. **Verdict.** Live rules (default): E<sub>hull</sub> ≤ 50 meV/atom and no imaginary modes → **"Stable (ML), Tc
   not computed"** (`ml_stable`), otherwise **"Unstable (ML)"** (`refuted`). With `--rules-v2` (needs the
   proposed rules): `ml_stable` if pStable ≥ 0.5, `ml_metastable` if pMetastable ≥ 0.5, **`ml_uncertain`** if the
   better one is between 0.2 and 0.5 (not refuted: worth a DFT look), else `refuted`; imaginary modes that
   survive soft-mode following always refute.

Each result carries a provenance record (model and version, package versions, hardware, supercell, q-mesh,
tolerances, number of reference phases, SHA-256 of the input CIF, runtime, worker id), under 2 KB.

## What it does not do

* **No T<sub>c</sub>.** Stage 1 says nothing about superconductivity, only whether the structure is plausibly stable.
* **Not DFT.** ML potentials have typical energy errors of a few tens of meV/atom and can be badly wrong far
  from the materials they were trained on (see the H<sub>3</sub>S result below).
* **No invented structures.** A candidate without a usable CIF (missing, unreadable, disordered, overlapping
  atoms, or not matching its formula) is skipped: the lease is released and the reason is recorded.
* **Iron oxypnictides and oxychalcogenides (the LaFeAsO family) are skipped.** The DFT data we compare against
  wrongly calls them unstable. Other oxides and fluorides are screened with Materials Project's MP2020 energy
  corrections (`benchmark/oxide_correction_effect.md`), and so are hydrides, with one difference: every hydrogen bound
  to metals is treated alike, because MP's rule gives arbitrary answers for Ir, Pd, Ru and similar metals
  (`benchmark/hydrogen_correction.md`). All other hulls stay uncorrected.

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
pip install . -c requirements-tested.txt
```

### Linux / macOS

```bash
git clone https://github.com/openlab-tc300/tc300-worker
cd tc300-worker
python3 -m venv .venv
source .venv/bin/activate
# NVIDIA GPU on Linux: pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install . -c requirements-tested.txt
```

The first run downloads the Orb v3 weights (~100 MB). Stage 2
downloads MACE-MPA-0 (~80 MB). Both go to `~/.cache/tc300-worker/models` and are opened only if their fingerprint matches.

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

## Stage 3: DFT energy check (experimental)

`stage3 compute my.cif` relaxes a metal hydride and its competitors with Orb v3, then recomputes their energies with
plain DFT (PBE, Quantum ESPRESSO) and keeps adding competitors until none is missing. `compute` submits nothing.

```bash
tc300-worker stage3 setup --pw /path/to/pw.x        # downloads the pseudopotentials (about 60 MB), checks pw.x
tc300-worker stage3 compute my.cif --pw /path/to/pw.x --jobs 4 --max-gb 4
```

You install Quantum ESPRESSO yourself (7.x): conda-forge `qe` or your distribution on Linux and macOS, the MSYS2 package
`mingw-w64-ucrt-x86_64-quantum-espresso` on Windows. The Windows build crashes until the stack size of `pw.exe` is raised
to 1 GiB (`editbin /STACK:1073741824 pw.exe`). Only the Windows build has been tested.

`tc300-worker stage3 run --pw /path/to/pw.x` shares the work (needs the proposed database rules; not live yet). One job
is one crystal phase. Volunteers compute jobs one at a time; an energy counts when two different identities agree within
1 meV/atom, a third one settles a disagreement, and the verdict is written once every needed energy is agreed. This
catches broken computers and wrong settings. It does not stop one person with two identities (`tc300_worker/dft_jobs.py`).

* Verdicts: `dft_supported` (at most 45 meV/atom above the hull), `dft_uncertain` (45 to 55), `dft_refuted` (above 55).
* Tested on 6 known hydrides: average error 2 meV/atom, worst 4.4. That is a small, non-magnetic test set.
* Refused: anything without hydrogen, magnetic elements, compounds with B, C, N, O, P, S or halogens, cells above 30 atoms.
* One core per calculation, `--jobs` at once; a calculation above `--max-gb` or `--max-minutes` is stopped.
  Most take seconds to 30 minutes and under 1 GB; the heaviest so far (25 atoms) took 3.7 hours and 5.9 GB.
* Not checked: vibrations with DFT, superconductivity.

## How long it takes, hardware

| | first run in a chemical system | later runs (references cached) |
|---|---|---|
| NVIDIA RTX 3080 (CUDA) | 1–20 min (hydrides with boron are the slow ones) | 2–60 s; up to ~4 min with soft modes |
| 16-core CPU only | 1–12 min | 5–30 s |

Most of the first-run time is relaxing the reference phases; those are cached. The CPU row is from the old MACE
default and has not been re-measured with Orb v3. Orb runs in `float32-highest`: on a gaming GPU that is about 15x
faster per force call than float64, and it changes energies by about 0.0001 meV/atom. Any NVIDIA GPU with CUDA
helps; AMD/Apple GPUs are not used (the CPU path works everywhere). 8 GB RAM is enough. A lease lasts
15 minutes and the worker renews it every 4 minutes while it computes.

## Validation (known answers, run offline)

Structures are built from published lattice parameters (`tc300_worker/validation.py`, CIFs in
`validation/validation-cifs/`). Results from 2026-12-16, Orb v3 (`tc300-worker validate`, 4 of 4 pass); the old
MACE-MP-0b3 numbers are kept for comparison:

| Material | Expected at 0 GPa | Orb v3: E<sub>hull</sub> (meV/atom) / imag. | P(stable) | Verdict | before (MACE-MP-0b3) |
|---|---|---|---|---|---|
| MgB<sub>2</sub>, P6/mmm (a=3.086, c=3.524 Å; Nagamatsu 2001) | stable | 0.0 / 0 | 0.95 | Stable (ML) ✔ | 3.5 / 0 |
| MgH<sub>2</sub>, rutile (Bortz 1999) | stable | 0.0 / 0 | 0.95 | Stable (ML) ✔ | 0.0 / 0 |
| H<sub>3</sub>S, Im-3m at its ~150 GPa lattice (Einaga 2016) | unstable | 857.6 / 4 | 0.00 | Unstable (ML) ✔ | 499.8 / 0 (missed the phonon instability) |
| Mg on a simple-cubic lattice (made up) | unstable | 429.9 / 2 | 0.00 | Unstable (ML) ✔ | 357.2 / 2 |

**Larger check (39 known cases, `scripts/validation_extra.py`, `benchmark/validation_extra.md`).** Each Materials
Project case is run with its own entry left out of the hull; "right" = `ml_stable` exactly when DFT puts it within
50 meV/atom.

| | right | wrongly "stable" | wrongly not stable |
|---|---|---|---|
| before: MACE-MP-0b3, fixed 50 meV rule | 31 / 39 | B2Cr, B3V5, GaV, Mg2IrH6 | H3Sc, H2V, B3H3K, HLi4N |
| after: Orb v3, calibrated | **36 / 39** | Mg2IrH6 (47.6; since the hydrogen correction, rejected by Stage 3) | H3Sc, **GaV3 (new error)** |

These materials are in both models' training data, so this is a consistency check, not proof of skill on new ones.

**Calibration (369 entries, 77 systems, `benchmark/probability_calibration.md`).** Fitted on half the systems, tested
on the other half (199 entries), Orb v3:

| predicted P(stable) | entries | mean P | really stable in DFT |
|---|---|---|---|
| 0–0.2 | 51 | 0.03 | 0 % |
| 0.2–0.5 | 11 | 0.36 | 9 % |
| 0.5–0.8 | 31 | 0.66 | 65 % |
| 0.8–0.95 | 63 | 0.90 | 100 % |
| 0.95–1 | 43 | 0.96 | 95 % |

Honest notes (written for the old MACE model; kept because `--model mace-mp-0b3` still behaves this way):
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
| Lease | candidate is `conjecture`, `checked` (AI-screened) or has an expired lease; refused if it changed since it was read |
| Heartbeat | it holds the lease |
| Release | it holds the lease; back to `conjecture` (or `checked` if the AI numbers pass), optional `mlSkip` |
| Submit Stage 1 | it holds the lease, no Stage 1 result yet, only `ml*` + status + lease fields + `refereeLog`, status must match the ML numbers |
| Graveyard, feed, points | same rules as the website |

**Later stages.** Stage 2 (below) is built and tested locally; it needs the proposed rules
(`proposed-rules/firestore.rules`, see `proposed-rules-change.md`) before it can write to the live database.
Stage 3 = DFT and electron-phonon (EPW) T<sub>c</sub> on candidates that pass Stage 2. Each stage adds its own
fields; earlier results are never overwritten.

## Stage 2: independent re-check (local; needs the proposed rules)

A Stage-1 pass is only one volunteer computer's word. Stage 2 re-checks it **independently**:

* **another identity**: a worker never re-checks its own Stage-1 result (the worker skips it and the rules refuse it);
* **another ML model** than Stage 1: MACE-MPA-0 when Stage 1 used Orb v3 (the default since 2026-12-12), Orb v3
  (`orb-v3-conservative-inf-mpa`, Orbital Materials, **Apache-2.0**, trained on MPtrj + Alexandria) when Stage 1 used MACE. Different architecture and a larger, partly different training
  set. It installs into the same environment without changing torch or mace (`pip install .[stage2]`);
  its relaxed reference phases are cached separately (`~/.cache/tc300-worker/refs/orb-v3-…`);
* **other numerical settings**: phonon supercell of at least 12 Å (always a different one from Stage 1 when
  the size cap allows), 0.015 Å displacements, denser q-mesh, forces of the undisplaced supercell subtracted;
* **a perturbed start**: every atom moved by up to 0.005 Å and the cell scaled by up to ±1 %, from a seed
  derived from the candidate id (the same candidate always gets the same start; the space group is kept);
* **an anti-cheating check**: the Stage-1 model is re-run on the stored CIF with the Stage-1 settings (cheap, references
  are cached). If it does not land within **15 meV/atom** of the submitted E<sub>hull</sub> or gives a different
  number of imaginary modes, the Stage-1 numbers are "not reproduced".

**Agreement rule.** Stage 2 passes when its own pStable is ≥ 0.5 (old results without pStable: E<sub>hull</sub> ≤ 50
meV/atom) and it finds no imaginary modes. It only opens for candidates that passed Stage 1.
`ml_verified` ("Verified by two independent ML models (not DFT)") = Stage 2 passes **and** Stage 1 was
reproduced; otherwise `disputed`. The size of the disagreement (`deltaEHullMeV`, `deltaImaginaryModes`) and a
plain-language reason are always stored. Stage-1 fields are never changed. Stage 2 also reports its own hull
confidence. Results live in the `mlStage2` map (fields in `proposed-rules-change.md`).

```bash
pip install .[stage2]                      # adds orb-models (first run downloads the Orb v3 weights, ~100 MB)
tc300-worker stage2 compute my.cif         # offline: Stage 1 (MACE) then Stage 2 (Orb) on a local file
tc300-worker stage2 compute my.cif --stage1-ehull 0 --stage1-imag 0   # check someone else's Stage-1 numbers
tc300-worker stage2 list                   # Stage-1 passes waiting for a re-check (read-only)
tc300-worker stage2 run --dry-run          # read the board, compute, write nothing
tc300-worker stage2 run [--once]           # lease -> re-check -> submit (needs the proposed rules)
```

### Old setup: Stage 2 validation (MACE-MP-0b3 first, Orb v3 second; 2026-12-12, float64; `scripts/stage2_benchmark.py`, `benchmark/stage2_benchmark.md`)

E<sub>hull</sub> in meV/atom with hull completion, each model relaxing its own competitors. "Imag." = imaginary phonon branches.

| material | expected at 0 GPa | MACE-MP-0b3 E<sub>hull</sub> / imag. | Orb v3 E<sub>hull</sub> / imag. | same verdict? |
|---|---|---|---|---|
| MgB<sub>2</sub> | stable | 3.5 / 0 | 0.0 / 0 | yes |
| MgH<sub>2</sub> | stable | 0.0 / 0 | 0.0 / 0 | yes |
| H<sub>3</sub>S (150 GPa geometry) | unstable | 499.8 / 0 | 857.3 / 4 | yes (Orb also finds the phonon instability that MACE misses) |
| Mg simple cubic (made up) | unstable | 357.2 / 2 | 429.9 / 2 | yes |
| Mg<sub>2</sub>IrH<sub>6</sub> (control; never made, Mg<sub>2</sub>IrH<sub>5</sub> is) | not stable | 0.0 / 0 | 63.2 / 0 | **no**: Orb agrees with experiment, MACE over-stabilises |
| SrB<sub>3</sub>C<sub>3</sub> (control; made at high pressure) | metastable | 393.6 / 0 | 366.8 / 0 | yes (both far above the hull) |
| Ca<sub>2</sub>AuH<sub>6</sub> (idea) | unknown | 10.4 / 0 | 207.5 / 2 | **no** |

Both models pass every known answer. They disagree strongly on the gold and iridium hexahydrides; Orb's
answer for Mg<sub>2</sub>IrH<sub>6</sub> matches the experiment, which is a reason to take Stage 2 seriously,
but one control is not proof. Neither model is DFT.

### The seven earlier passes and the controls, before and after (offline, 2026-12-16)

E<sub>hull</sub> (meV/atom) / imaginary branches. Full table: `benchmark/review_rerun.md`.

| candidate | before: Stage 1 (MACE-MP-0b3) | before: Stage 2 (Orb v3) | now: Stage 1 (Orb v3), P(stable) | now: Stage 2 (MACE-MPA-0), P | now: status |
|---|---|---|---|---|---|
| CaCuO<sub>2</sub> | 1.9 / 0 | 8.0 / 0 verified | 8.0 / 0, 0.93 | 7.4 / 0, 0.90 | **ml_verified** |
| CaFe<sub>2</sub>As<sub>2</sub> | 0.0 / 0 | 0.0 / 0 verified | 0.0 / 0, 0.95 | 1.0 / 0, 0.93 | **ml_verified** |
| Mg<sub>2</sub>CoH<sub>6</sub> | 0.0 / 0 | 22.4 / 0 verified | 22.4 / 0, 0.85 | 2.1 / 0, 0.93 | **ml_verified** |
| Ca<sub>2</sub>IrH<sub>6</sub> | 0.0 / 0 | 10.4 / 0 verified | 10.4 / 0, 0.92 | 0.0 / 0, 0.94 | **ml_verified** |
| Ca<sub>2</sub>AuH<sub>6</sub> | 10.4 / 0 | 207.5 / 2 disputed | 207.5 / 2, 0.00 | not opened | refuted |
| Sr<sub>2</sub>AuH<sub>6</sub> | 43.3 / 0 | 171.7 / 2 disputed | 171.7 / 2, 0.00 | not opened | refuted |
| BaV<sub>3</sub>Sb<sub>5</sub> | 0.0 / 0 | 0.0 / 1 disputed | 0.0 / 0 (distorted child), 0.95 | 0.0 / 3 | disputed |
| Mg<sub>2</sub>IrH<sub>6</sub> (control, never made) | 0.0 / 0 **wrong pass** | 63.2 / 0 disputed | 63.2 / 0, 0.29 | not opened (MACE-MPA-0 alone: 19.5 / 0, would wrongly pass) | ml_uncertain |
| SrB<sub>3</sub>C<sub>3</sub> (control) | 393.6 / 0 | 366.8 / 0 disputed | 366.8 / 0, 0.00 | not opened | refuted |

"ml_verified" means two ML models agree. It is not DFT, and the two models share training data.

Timing: about 0.5–35 min per candidate on the RTX 3080 when the competitors are not cached (hydride systems
with hull completion are the slow ones), seconds to a minute when they are.

## Tests

```bash
pip install -e .[test] && pytest tests          # fast unit tests

cd rules-tests && npm install                   # needs Node 20+ and Java 11+
npx firebase emulators:exec --only firestore,auth --project demo-tc300 \
  "node --test rules.test.mjs && python worker_e2e.py"
```

`rules.test.mjs` checks every website write and every worker write against the site's
`firestore.rules` (allowed and denied cases). With `RULES_PATH=../proposed-rules/firestore.rules` it also runs
the Stage-2 and `ml_metastable` cases (46 tests; against the live rules those 13 are skipped), and
`worker_e2e.py` adds a Stage 1 → Stage 2 run with two identities, including a dishonest Stage-1 submission
that must end up `disputed`. `worker_e2e.py` runs the real worker CLI against the
emulators. Both expect the site repository next to this one (`../tc300-site/firestore.rules`) or
`RULES_PATH` pointing to the rules file. If you have no Java 11+, `pip install jdk4py` gives a portable
runtime: point `JAVA_HOME` at its `java-runtime` folder.

## Credits and licences

* Code: MIT (see `LICENSE`).
* MACE and the MACE-MP-0 foundation models: ACEsuit, https://github.com/ACEsuit/mace and
  https://github.com/ACEsuit/mace-mp (Batatia et al., "A foundation model for atomistic materials chemistry",
  arXiv:2401.00096; please cite it if you use results from this worker). The MACE-MP-0b3 model is
  MIT-licensed (per https://github.com/ACEsuit/mace-foundations); this worker downloads it, it does not ship it.
* Orb v3 (Stage 2): Orbital Materials, https://github.com/orbital-materials/orb-models, Apache-2.0 (code and
  model weights, per its README); Rhodes et al., "Orb-v3: atomistic simulation at scale", arXiv:2504.06231.
  Downloaded on first use, not shipped.
* Reference structures: Materials Project (CC BY 4.0), via OPTIMADE, https://optimade.materialsproject.org.
* pymatgen, ASE, phonopy, spglib, PyTorch: their respective open-source licences.
