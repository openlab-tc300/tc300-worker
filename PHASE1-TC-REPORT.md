# Phase 1: fast Tc estimate + stability-check fix — final report (2026-12-12)

All numbers here are **ML-computed and approximate, not DFT**. Local work only: nothing pushed, the live
site, rules and database were not touched, no accounts.

## Status at a glance
| item | state |
|---|---|
| (A) BETE-NET port | benchmarked. **Not usable for our tracks** (hydrides, B/C). |
| (A) ALIGNN2 Alexandria Tc | benchmarked. Best overall, but **also fails on hydrides and MgB2/CaC6**. |
| (A) CaC6 metal/insulator bug | **fixed** (one integer oxidation state per element). |
| (A) optional Stage 1b `mlTcEstimate` | wired in **with an applicability gate**, off by default, never in the verdict. Every screened candidate is out of domain, so **no number is given for any of them**. |
| (B1) hull completion | **run and verified** on 8 hydrides + 3 others; a duplicate bug found and fixed. Still **off by default** (see "Decisions"). |
| (B2) metastable calibration | **run**. Band applied only to the "other" family (≤150 meV/atom); hydrides and B-C cages stay at 50. |
| `proposed-rules-change.md` | written (not applied). |
| tests | **19/19 pass** (7 old + 12 new). |
| `tc300-worker validate` | **4/4 unchanged**: MgB2 3.5 ml_stable, MgH2 0.0 ml_stable, H3S 499.8 refuted, sc-Mg 357.2 refuted. |

GPU time: about 1 h 20 min in total (15 min in the first session, about 65 min now).

## (A) Tc estimators: benchmark (31 experimental ambient-pressure materials, + Mg2IrH6 prediction)
| model | Spearman, all 31 | known superconductor ranked above Tc=0 material | MgB2 (lit. 39 K) | CaC6 (11.5 K) | Mg2IrH6 (predicted ~160 K) |
|---|---|---|---|---|---|
| BETE-NET CPD + MACE phonons | 0.51 (0.58 on 16 not in training) | 92% | 0.2 K | 0.6 K | 0 K |
| ALIGNN2 alex_supercon_Tc | 0.71 (0.76 with insulator check) | 94% (97%) | 1.0 K | 0.1 K | 11 K |

Training overlap for ALIGNN is **unknown**: the Alexandria superconductor dataset (needed to map training IDs
to formulas) was not downloaded (a download needs the user's permission). Elemental metals and simple
carbides/nitrides are probably in it, so 0.71 may be optimistic.

ALIGNN is good on d-metals, A15s and transition-metal carbides/nitrides (Nb3Sn 15 vs 18, NbN 16 vs 16,
NbC 14 vs 11, Pb 6.7 vs 7.2), wrong on MgO (5.5 K for an insulator; caught by the electron-count check).
Among non-zero superconductors alone its Spearman is only 0.33.

**Verdict: neither model can rank our tracks.** Both put MgB2 near 1 K and the Mg2IrH6 hydride far below
the published prediction. A number from them on a hydride or B-C candidate would mislead.
Files: `benchmark/alignn_benchmark.{md,json}`, `benchmark/tc_benchmark.{md,json}`.

### What was wired in
`tc_estimate.applicability(formula)` withholds the number for: hydrides; s/p-metal borides/carbides
(MgB2/CaC6 type, includes B-C cages); cuprate, iron-pnictide/chalcogenide, nickelate and V-Sb kagome
families; and probable insulators. Otherwise `ml_tc_estimate` gives the ALIGNN2 Tc, lambda and w_log.
The result field is `mlTcEstimate = {model, version, label, applicable, applicability, tcK, usedInVerdict: false}`.
It is turned on with `Settings(tc_estimate=True)`, and off by default. All 11 screened passes and controls are
out of domain, so no number is reported for them.

## (B1) Hull completion: before/after (E_hull in meV/atom, signed distance in brackets)
| candidate | MP-only hull | completed hull | generated kept/tried | generated phases on the completed hull | live status | hull confidence |
|---|---|---|---|---|---|---|
| Mg2IrH6 (control) | 0 (−264) | 0 (**−73**) | 22/30 | Mg3IrH6 (Na3RhH6 type), MgIrH3 | ml_stable | low |
| Ca2IrH6 | 0 (−282) | 0 (**−67**) | 20/30 | Ca3(IrH6)2, Ca3IrH6 | ml_stable | low |
| Mg2CoH6 | 0 (−51) | 0 (−51) | 21/29 | none | ml_stable | low |
| Ca2AuH6 | 0 (−13) | **10.4** | 25/27 | CaAuH3, CaAuH2, a Ca2AuH6 polymorph | ml_stable | medium |
| Sr2AuH6 | 25.9 | **43.3** | 20/23 | lower Sr2AuH6 polymorphs, SrAuH3 | ml_stable | medium |
| Na2AuH6 | 36.4 | **93.3** | 23/28 | Na2AuH4, Na2AuH2, NaAuH2 | **refuted** (was ml_stable) | medium |
| Ba2AuH6 | 49.5 | **82.2** | 20/22 | lower Ba2AuH6 polymorphs | **refuted** (was ml_stable) | medium |
| Rb2CuH6 | 48.8 | **91.5** | 28/30 | Rb3CuH5, Rb2CuH4 | **refuted** (was ml_stable) | medium |
| Ca(FeAs)2 | 0 | 0 | 12/12 | Ca(FeAs3)4 | ml_stable | medium |
| BaV3Sb5 | 0 (−87) | 0 (−87) | 1/1 | none | ml_stable | low |
| CaCuO2 | 1.9 | not needed | 0 | – | ml_stable | high |

**Mg2IrH5 check (not as expected):** the Mg2IrH5 built from the Mg2CoH5 prototype comes out **28 meV/atom
above** the completed hull, and Mg2IrH6 still sits 73 meV/atom *below* it. Experiment made Mg2IrH5, not Mg2IrH6,
so the ML model (MACE) very likely over-stabilises the Ir/Rh hexahydrides. Completion removes most of the false
"265 below the hull", but **it cannot fix a model error**. For Ir/Co hexahydrides E_hull stays unreliable
(confidence "low").

Bug found and fixed: several generated Mg2IrH6 polymorphs relaxed into the candidate itself and pinned it
to the hull, which hid the negative distance. They are now dropped as duplicates (energy within 2 meV/atom,
same formula, `hull_completion.drop_candidate_duplicates`). Lower polymorphs are kept.

## (B2) Metastable calibration (17 synthesized controls, MP-only hull)
ML minus DFT (MP) E_hull over 16 controls: mean **−23**, spread (SD) **29**, worst **86** meV/atom (Ba8Si46).
The ML model tends to put metastable compounds *closer* to the hull than DFT does.

| family | controls | how many above 50 | largest ML E_hull | band applied |
|---|---|---|---|---|
| hydride | γ-MgH2 1.4, α-AlH3 0*, γ-AlH3 5.5, LiAlH4 0* | 0 | 5.5 | **none (limit stays 50)** |
| bc-framework | SrB3C3 356.9 | 1 | 356.9 | **none**: one example is not enough (rule: at least 3 above 50) |
| other | carbides, diamond, c-BN, A15s, clathrates | 5 (Co2C 94, Co3C 82†, Ni3C 81, diamond 142, Nb3Si 105) | 142.4 | **≤150** |

\* α-AlH3 and LiAlH4 are MP's lowest polymorph of their formula, so they are in the reference set themselves
(0 by construction, not informative). † Co3C also shows 2 imaginary modes: a made compound that the phonon
rule would reject.
Effect on the ideas: LiB2 (140, never made) would be `ml_metastable` under 150 and refuted under 110 (the limit
without diamond). All B-C cage ideas (451–984) remain refuted. Files: `tc300_worker/data/metastable_calibration.json`,
`benchmark/metastable_calibration.md`.

## Re-ranked Stage-1 passes (completed hull, local statusV2)
1. **CaCuO2** 1.9, hull confidence high (unconventional family; ML Tc not applicable)
2. **Ca(FeAs)2** 0.0, medium (known material)
3. **Ca2AuH6** 10.4, medium: **best hydride** with a trustworthy hull
4. **Sr2AuH6** 43.3, medium (only just passes; lower Sr2AuH6 polymorphs exist)
5. Mg2CoH6, Ca2IrH6, BaV3Sb5: pass, but **hull confidence low** (still 50–87 meV/atom below the completed hull: a model or competitor gap, unproven)
6. Dropped to refuted after completion: Na2AuH6 93, Rb2CuH6 92, Ba2AuH6 82.

No Tc ranking is possible (see A).

## Decisions made (for the user to approve)
- No ML Tc number is shown for hydrides, B-C, or unconventional families. ALIGNN2 is used only inside its benchmarked domain, as optional local info.
- Hull completion stays **off by default** in live runs. It works and changes verdicts (3 passes become
  refuted), but turning it on changes live results, which needs the user's approval. Turn it on with
  `Settings(hull_completion=True)`. Recommended: turn it on.
- A metastable band needs at least 3 synthesized controls above 50 meV/atom in the family. Today only the
  "other" family qualifies (≤150; 110 is the stricter alternative).
- The CaC6 fix also changes the BETE-NET benchmark (Spearman 0.46 → 0.51).

## Limitations
- Everything is MACE-MP-0b3 + ML; no DFT. MACE seems to over-stabilise the Ir/Co hexahydrides.
- ALIGNN training overlap is unknown. BETE-NET was trained on DFT phonons, not MACE ones.
- Hull completion only uses prototypes from MP analogue systems (≤30 per system). Phases with no analogue in MP can still be missing.
- The calibration rests on 17 controls and only one B-C cage.

## Files (worker, local, uncommitted)
Changed: `tc300_worker/tc_estimate.py` (metal check fix, ALIGNN wrapper, applicability, `ml_tc_estimate`),
`pipeline.py` (`mlTcEstimate` hook, duplicate filter), `hull_completion.py` (`drop_candidate_duplicates`,
`mark_duplicates`), `scripts/calibrate_metastable.py` (rule of 3), and the earlier-session changes to
`model.py` and `references.py`.
Added: `scripts/alignn_tc_benchmark.py`, `scripts/hull_completion_run.py`, `tests/test_phase1.py`,
`tc300_worker/data/metastable_calibration.json`, `benchmark/{alignn_benchmark,hull_completion,metastable_calibration}.{md,json}`,
`proposed-rules-change.md`.
