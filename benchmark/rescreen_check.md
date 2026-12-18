# Check of the 30-idea re-screen (2026-12-16)

28 refutations stand. Two do not count as verdicts: **NdFeAsO** (833 meV/atom) and **Sr4Ni3O10** (253).

Cause: Orb v3 learned raw Materials Project energies, where Co, Cr, Fe, Mn, Mo, Ni, V and W get DFT+U in oxides and
fluorides but not elsewhere. Without the MP2020 corrections, an oxide is compared unfairly with U-free phases.
NdFeAsO loses 2.256 eV per Fe = 564 meV/atom. With corrections: NdFeAsO 269, Sr4Ni3O10 23.
The stored structures are right (Fe in As tetrahedra), and all uncorrected numbers were reproduced.

Limits: the stability calibration has no oxides, so P(stable) is not meaningful there even with corrections.
NdFeAsO stays at 269 although it exists; MP's own value for the LaFeAsO entry we built it from is 172.
Numbers: `energy_corrections_check.txt` (from `scripts/check_energy_corrections.py`).

## Update, same day: fixed

MP2020 corrections are now applied to every hull with O or F (`tc300_worker/corrections.py`), and P(stable) has its own
oxide calibration (183 known entries, `oxide_correction_effect.md`, `probability_calibration.md`).

* Sr4Ni3O10: Stage 1 passes (23.7, P 0.79); Stage 2 finds 4 imaginary modes (38.0) -> **disputed**.
* NdFeAsO: MP's own DFT gives 281 for a compound that exists, so no correction can rescue the verdict. Iron
  oxypnictides and oxychalcogenides are now **skipped**.
* CaCuO2 re-run: still `ml_verified` (8.0, P 0.90).

Totals for the 37 ideas: 6 Stage-1 passes (4 verified, 2 disputed), 30 refuted, 1 not judged.
