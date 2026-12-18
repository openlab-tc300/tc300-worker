# Blueprint test: verdict (2026-12-17): FAILED twice, stopped

Question and pass marks: RULES.md, each version committed before its results existed. Tables: set_A_original.md, set_A.md, set_B.md.

| | AUC | p | needed | result |
|---|---|---|---|---|
| Original score, set A (8 vs 9, MgB2 left out: 7 vs 9) | 0.540 | 0.42 | 0.75, 0.05 | failed |
| Revised score, set B (5 vs 7) | 0.743 | 0.10 | 0.75, 0.05 | failed |

So the blueprint is not used to search for materials.

Checks on the second failure
- **LuNi2B2C** hit our 3-hour limit and is left out, as the rules say. Even if it had ranked first, the result would be
  AUC 0.786, p 0.0507: still a fail.
- **ZnNi3C** ranked 2nd as a decoy. Its label was marked weak beforehand (samples may lack carbon). Without it the revised
  score would reach 0.833, p 0.041. We do not use that: dropping a material after seeing its result is not a test.
- **BaC6**: the projection catches only 75% of its Fermi-level states (the Ba file has no d orbitals). Counting the
  missing part as Ba does not change the ranking result.

What we learned
- The number of electron states at the Fermi level carries some signal: AUC 0.78 and 0.77 alone on the two sets. This is
  known physics, not a discovery, and was not a pre-set test.
- A high share of light atoms, and Fermi-level states on them, did not separate superconductors from decoys
  (AUC 0.33-0.40 in both sets). They matter for how high Tc can be, not for whether a material superconducts.
- The missing piece is how strongly the electrons feel the vibrations. That needs a real electron-phonon calculation.

Limits: 29 materials in all; hydrides almost untested (PdH only); non-magnetic PBE at fixed geometry. This does not show that
inverse design cannot work, only that this cheap score is not good enough.
