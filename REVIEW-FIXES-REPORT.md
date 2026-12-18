# Review fixes: recommendations 2 and 3

Finished 2026-12-16. Everything here is ML-computed and approximate, not DFT. Nothing was pushed, deployed or
written to the live database. The five settings in section 6 **await the user's approval**.

## 1. In short

- The old method wrongly passed Mg2IrH6, a compound nobody has made (E_hull 0.0). The new one gives 63.2 meV/atom
  and does not pass it. After the user's decision on setting 3 (2026-12-16) it is labelled "uncertain".
- On 39 known cases the verdict is right 37 times (before: 31), with no wrong "stable" (before: 4).
  *Later (2026-12-16): with the hydrogen correction it is 36 of 39, and Mg2IrH6 (47.6) wrongly passes Stage 1 and 2;
  the Stage 3 DFT check rejects it (62.5).*
- Four of the seven earlier passes stay `ml_verified`: CaCuO2, CaFe2As2, Mg2CoH6, Ca2IrH6. Ca2AuH6 and Sr2AuH6 are
  refuted. BaV3Sb5 stays disputed.
- The uncertainty estimate is tested only on materials the models were trained on. That is its main weakness.

## 2. Stage 1 model: Orb v3

| | Orb v3 (conservative-inf-mpa) | MACE-MPA-0 | old: MACE-MP-0b3 |
|---|---|---|---|
| licence | Apache-2.0 | MIT | MIT |
| Matbench Discovery F1 / phonon error (kSRME, lower is better) | 0.906 / 0.210 | 0.852 / 0.412 | not looked up for 0b3 |
| our 186 calibration entries: mean error (meV/atom) | 9.2 | 13.4 | 31.1 (21 hydrides only) |
| right at the plain 50 meV/atom cut | 94.1 % | 94.1 % | 76 % (21 only) |
| Brier score on the held-out half (lower is better) | 0.066 | **0.060** | 0.126 (17 only) |
| Mg2IrH6 (published DFT about +60, see section 5) | 63.2 | 19.5 | 0.0 |

Orb v3 is Stage 1, MACE-MPA-0 is Stage 2. On our own stable/unstable test the two are about equal (MACE-MPA-0 is
slightly ahead on the Brier score). Orb was chosen for its smaller energy error, better phonons and the Mg2IrH6
control. The old model remains available with `--model mace-mp-0b3`; its calibration pass was stopped at 21 entries.

## 3. Results

**Calibration, Orb v3** (fitted on 72 entries, tested on 114 from other chemical systems):

| predicted P(stable) | entries | mean P | really within 50 meV/atom in DFT |
|---|---|---|---|
| 0-0.2 | 25 | 0.03 | 0 % |
| 0.2-0.5 | 8 | 0.39 | 13 % |
| 0.5-0.8 | 17 | 0.69 | 71 % |
| 0.8-0.95 | 21 | 0.92 | 100 % |
| 0.95-1 | 43 | 0.96 | 95 % |

**Seven earlier passes and controls** (E_hull in meV/atom / imaginary branches):

| candidate | before: Stage 1 | before: Stage 2 | now: Stage 1, P | now: Stage 2 | now |
|---|---|---|---|---|---|
| CaCuO2 | 1.9 / 0 | 8.0 / 0 | 8.0 / 0, 0.93 | 7.4 / 0 | ml_verified |
| CaFe2As2 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0, 0.95 | 1.0 / 0 | ml_verified |
| Mg2CoH6 | 0.0 / 0 | 22.4 / 0 | 22.4 / 0, 0.85 | 2.1 / 0 | ml_verified |
| Ca2IrH6 | 0.0 / 0 | 10.4 / 0 | 10.4 / 0, 0.92 | 0.0 / 0 | ml_verified |
| Ca2AuH6 | 10.4 / 0 | 207.5 / 2 | 207.5 / 2, 0.00 | not opened | refuted |
| Sr2AuH6 | 43.3 / 0 | 171.7 / 2 | 171.7 / 2, 0.00 | not opened | refuted |
| BaV3Sb5 | 0.0 / 0 | 0.0 / 1 | 0.0 / 0, 0.95 (distorted child) | 0.0 / 3 | disputed |
| Mg2IrH6 (control) | 0.0 / 0 | 63.2 / 0 | 63.2 / 0, 0.29 | not opened | ml_uncertain |
| SrB3C3 (control) | 393.6 / 0 | 366.8 / 0 | 366.8 / 0, 0.00 | not opened | refuted |

**Zero-point energy and H2 gas** (E_hull, meV/atom):

| hydride | static | with ZPE, 0 K | 300 K, H2 at 1 atm | breaks up into (300 K) |
|---|---|---|---|---|
| Mg2CoH6 | 22.4 | 21.5 | 39.4 | Mg2CoH5 + H2 |
| Ca2IrH6 | 10.4 | 1.7 | 3.1 | Ca2IrH5 + Ca3(IrH6)2 + CaH2 |
| Mg2IrH6 | 63.2 | 57.7 | 75.6 | Mg2IrH5 + H2 |
| Ca2AuH6 | 207.5 | 188.4 | 239.1 | CaAu2 + CaH2 + H2 |
| Sr2AuH6 | 171.7 | 157.6 | 211.5 | SrAu2 + SrH2 + H2 |
| H3S at 0 GPa | 857.6 | 797.1 | 859.3 | H2S + H2 |

**Following soft modes:** BaV3Sb5 finds a distorted child 1.7 meV/atom lower with no imaginary modes. The gold
hydrides distort to a lower structure (27-30 meV/atom) that is still unstable. H3S falls apart into something else.

**Tests:** pytest 42/42; `validate` 4/4; rules tests 49/49 and worker end-to-end 39/39, each against both the
proposed rules and the combined tc300-api rules; tc300-api tests 27/27.

## 4. Speed, and two faults found on the way

**Why Orb was slow.** (1) It ran in double precision, which an RTX 3080 does about 15 times slower per call than
`float32-highest` (1677 vs 109 ms on 108 atoms). (2) Only the new method follows soft modes, which was about 80-95 % of the
time for H3S and H3Sc. (3) The first run in a chemical system also relaxes its reference phases. Memory was not the
problem in the measured runs (peak 2-5 GB). Contention from the game could not be checked afterwards.

**Fix applied:** `float32-highest`. Energies move by 0.0001 meV/atom and forces by 0.005 meV/A. KBH4 went from
6985 to 1242 s, and the calibration pass from 29 to 12 min.

**Fault 1: results did not repeat.** Orb's adapter keeps 120 neighbours per atom by default. Dense hydrides have more
(H3S: 134), and which ones were dropped varied from call to call. The lowest H3Sc mode came out between -6.1 and
-6.9 THz for the same input, in double precision too. The limit is now 500: repeated runs agree to 0.0001 meV/atom and
0.002 THz. The 12 Orb rows made earlier and the whole Orb calibration were redone; the largest change was
0.13 meV/atom in 186 entries and the fit is the same to every digit shown. Old files: `benchmark/superseded_nn120/`.

**Fault 2: wrong ZPE and 300 K numbers.** Competitors without a vibrational correction stayed on the corrected hull
and undercut the corrected ones, which made hydrides look up to about 110 meV/atom worse (Mg2IrH6: 168.9 instead of
57.7). Fixed, with a test that fails on the old code. These numbers are report-only, so no verdict was affected.

## 5. What got worse, and what could not be verified

Worse:
- **GaV3 (V3Ga), a real superconductor, is now refuted.** Orb finds 3 imaginary modes (-1.1 THz); the old model found
  none. Any soft mode that survives following still refutes, so other A15-type superconductors may be lost this way.
- **H3Sc is still wrongly refuted**, and its E_hull moved away from DFT (75.5; DFT 37.9; old model 21.1).
- **MACE-MPA-0 alone would wrongly pass Mg2IrH6** (19.5 meV/atom, P 0.85). Only Stage 1 stops it, so on this type of
  compound Stage 2 is a weak safeguard.
- **More labels say "metastable".** Five of the 39 known-unstable cases (B3V5, VC, CrC, GaV, Nb3Si) now read
  `ml_metastable`, because the general band is 150 meV/atom.
- Hydrides take longer (phonons of competitors, soft modes).

Not verified:
- **Skill on new materials.** Every calibration and Materials Project test case is in the models' training data. An
  extra 20 meV/atom of uncertainty was added as an allowance; its size is a judgement, not a measurement. A clean test
  needs the WBM set, which is a bulk download and was out of bounds.
- **The "+60 meV/atom" for Mg2IrH6** comes from the review. It is not in the abstract of arXiv:2406.09538, and the full
  text was not checked. The 39-case score counts Mg2IrH6 as "not stable" on that basis.
- **BaV3Sb5's distorted child.** Its lowest mode (-0.25 THz) is only just inside the -0.3 THz noise limit, it is not
  the known charge-density-wave cell, and MACE-MPA-0 still finds 3 imaginary modes.
- ZPE is harmonic and uses ML phonons. Imaginary modes are left out, so it is unreliable for the gold hydrides and H3S.
- `float32-highest` was compared with double precision on three materials (H3S, H3Sc, HNb), not on all.
- Boron hydrides were left out of the calibration (their references were too slow at the time), so P for that family
  rests on the other hydrides.
- The database rules cannot recompute P. A dishonest worker could send a P that is too high; Stage 2 catches it.
- `tc300-site-v3/firestore.rules` is a different variant and was not updated.
- CPU run times have not been re-measured with Orb.

## 6. Five settings, approved by the user on 2026-12-16

**Settings 1, 2, 4 and 5 were approved as they are. Setting 3 was changed from 80 to 50 meV/atom, so hydrides have
no metastable band.** The table below is the evidence as it was presented, with 3 still at 80.

None of these was tuned to make a candidate pass.

| # | setting now | evidence for | evidence against / what it does |
|---|---|---|---|
| 1 | Pass when P(stable) >= 0.5 | Held-out half: 74 of 81 entries above the cut are really stable (about 91 %); 1 of 33 below it is. 39 cases: no wrong "stable" | About 1 in 11 passes is wrong, on training data. In practice it is a cut near 47-50 meV/atom, close to the old one; most of the gain comes from the better model |
| 2 | "Uncertain" when the better probability is 0.2-0.5 | Below 0.2, 0 of 25 were stable; between 0.2 and 0.5, 1 of 8 was | Only 8 test entries. None of the 39 cases landed in it: for hydrides it covers about 80-101 meV/atom, for most others about 148-167, because "metastable" takes the range below |
| 3 | Hydride metastable band up to 80 meV/atom | ML error on hydrides is about 10 meV/atom (22.6 with the allowance), and the H2 and ZPE terms move hydrides by up to about 40 (60 for H3S) | **Weakest of the five.** The four hydrides known to be made and metastable lie at 13 meV/atom or less in DFT. The 80 band is what labels Mg2IrH6, never made, "metastable". With 50 it would read "uncertain" |
| 4 | ZPE and 300 K numbers are reported, not used in the verdict | Harmonic ML phonons, no DFT or experiment to calibrate them, and a fault was found in them this week | They matter: Mg2CoH6 goes from 22.4 to 39.4 at 300 K. None of the four verified candidates would cross 50 |
| 5 | A distorted child counts only if it is still recognisably the parent structure | Otherwise made-up structures pass as something else: simple-cubic Mg relaxes into ordinary hcp Mg, and H3S drops about 850 meV/atom into another structure | Real but large distortions are rejected (possibly H3Sc -> Cm and HNb -> Imm2). Adopted once in all runs (BaV3Sb5) |

The band for 3 can be reopened if a hydride that has really been made turns up above 50.

Two smaller choices made along the way: Stage 2's free-text fields share one 876-character limit (to stay inside
Firestore's rule limits), and competitors within 30 meV/atom of the hull get their own phonons.

## 7. Files and cost

- `tc300_worker/`: `pipeline.py`, `calibration.py` (new), `thermo.py` (new), `softmode.py` (new), `stage2.py`,
  `model.py`, `db.py`, `cli.py`, `validation.py`, `data/stability_calibration.json` (new)
- `scripts/`: `calibrate_probability.py`, `validation_extra.py`, `review_rerun.py` (new). Outputs in `benchmark/`:
  `probability_calibration.md`, `validation_extra.md`, `review_rerun.md`
- `proposed-rules/firestore.rules`, `proposed-rules-change.md`, `rules-tests/`, `tests/`
- `tc300-api`: `firestore.rules`, `functions/src/schemas.ts`
- `tc300-site-v3`: `ml_uncertain` label, colour, filter and explanation; the verdict line follows P(stable)
- GPU time: roughly 9 hours in total, over the original 5-hour cap. About 3.5 hours of that was the slow
  double-precision validation run on 15 December.
