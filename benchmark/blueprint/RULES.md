# Blueprint test: rules fixed before any result (2026-12-16)

Question: does our written description of a good conventional superconductor pick out real superconductors among
similar materials that are not? Plan: `tc300-review/PLAN.md`, step 3b. No score had been computed when this was written.

## Score
Plain DFT (PBE, non-magnetic, Quantum ESPRESSO) at the Materials Project geometry (CaC6: published geometry).
- **L**: share of atoms that are H, B or C.
- **N**: electron states at the Fermi level per eV and atom (both spins), divided by 0.5 and capped at 1.
- **P**: share of those states that sits on the H, B, C atoms (Lowdin projection).
- **Score = (L x N x P)^(1/3)**; 0 if N(E_F) < 0.02 states/eV/atom (not a metal). Equal weights, nothing is fitted.
- Distance to the hull is not scored here: every test material exists, so it cannot separate them.
  It stays a gate in the real search.
Numerics: SSSP 1.3 efficiency, k-spacing 0.12 1/A, cold smearing 0.01 Ry; Fermi-level states read with Gaussian 0.01 Ry.

## Materials
Superconductor: accepted Tc of 4 K or more at ambient pressure. Decoy: Tc of 2.2 K or less, or none found.
Only metals with H, B or C: insulators would be easy points.

| set | superconductors (Tc, K) | decoys |
|---|---|---|
| A (test) | MgB2 39, NbC 11, YNi2B2C 15.5, YB6 8, CaC6 11.5, PdH 9, Y2C3 18, Mo2B 5 | AlB2, TiB2, HfB2, TiC, LaNi2B2C, LaB6, LiC6, RuB2 1.6, LaC2 1.6 |
| B (held back) | TaC 10, LuNi2B2C 16.6, ZrB12 6, MgNi3C 8, La2C3 13, Li2Pd3B 7, Re3B 4.7 | ZrB2, VB2, HfC, LuB12 0.4, BaC6, ZnNi3C, OsB2 2.1 |

Left out as disputed: TaB2, NbB2, ZrC, WC, VC, NbB. Hydride decoys (YH2, ZrH2, TiH2) are left out because no
measurement of "no superconductivity" was found. So **hydrides are barely tested** (PdH only).
Weak labels: ZnNi3C (samples may lack carbon). Tc values partly from standard handbooks, not re-checked one by one.

## Pass mark (set A), both needed
1. MgB2 is in the top 3 of 17.
2. Without MgB2, a superconductor outscores a decoy in at least 75% of pairs (AUC >= 0.75) and the exact one-sided
   permutation p is <= 0.05.

If A passes, B is run once, unchanged, as confirmation: AUC >= 0.70. If A fails, the score may be revised once, using A
only, and B decides (AUC >= 0.75, p <= 0.05, MgB2 still top 3 in A). If that fails, we stop and report.
A material whose calculation fails is listed and left out, never replaced.
Also reported, not part of the verdict: L alone, N alone, P alone.

## Notes added before judging set A (no change to the score, materials or pass marks)
- Li2Pd3B is not in Materials Project, so set B has 13 materials.
- `projwfc.x` crashes in our Windows build; the same Lowdin projection is done by `scripts/fermi_projection.py`
  (check: every state normalised to 1 within 1e-5).
- TiC, MgB2, PdH and LaB6 were computed first to test that code; their raw numbers were seen, nothing was changed.

## Set A result (2026-12-17): FAILED
MgB2 ranked 2nd of 17 (passes), but the rest are separated no better than chance: AUC 0.540, p 0.42 (needed 0.75, 0.05).
L alone 0.333, N alone 0.778, P alone 0.397.

## The one revision, fixed before any set B calculation
**Score 2 = N(E_F)^2 x P**, N per eV and atom, no cap; still 0 below 0.02.
- L is dropped: light atoms raise the vibration frequency, so they say how high Tc could be, not whether a material
  superconducts. In set A it pointed the wrong way.
- N counts twice: it was the only measure with a signal. P stays, or MgB2 would not stand out.
- Chosen by looking at set A, after also trying N alone (MgB2 only 8th) and N x P (AUC 0.59). So its set A numbers
  are optimistic and prove nothing. Only set B counts.

Set B decides, as fixed above: AUC >= 0.75 and p <= 0.05 (MgB2 top 3 in set A is checked here too). 13 materials is a small
test: with 6 superconductors and 7 decoys only a clear separation can reach p <= 0.05. If it fails, we stop.
For information only: the original score and N, P, L alone on set B.
