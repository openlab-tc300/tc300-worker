# Blueprint test, set B

Rules: RULES.md. Plain DFT at fixed geometry.

| rank | material | Tc (K) | L | N(E_F) /eV/atom | P | score 1 | score 2 |
|---|---|---|---|---|---|---|---|
| 1 | MgNi3C | 8 | 0.20 | 1.035 | 0.10 | 0.268 | 0.1029 |
| 2 | ZnNi3C | decoy | 0.20 | 0.974 | 0.10 | 0.268 | 0.0912 |
| 3 | La2C3 | 13 | 0.60 | 0.540 | 0.26 | 0.535 | 0.0744 |
| 4 | TaC | 10 | 0.50 | 0.356 | 0.28 | 0.466 | 0.0360 |
| 5 | BaC6 | decoy | 0.86 | 0.230 | 0.65 | 0.636 | 0.0346 |
| 6 | VB2 | decoy | 0.67 | 0.403 | 0.10 | 0.383 | 0.0169 |
| 7 | ZrB12 | 6 | 0.92 | 0.144 | 0.71 | 0.572 | 0.0146 |
| 8 | OsB2 | decoy | 0.67 | 0.213 | 0.31 | 0.446 | 0.0141 |
| 9 | Re3B | 4.7 | 0.25 | 0.569 | 0.04 | 0.218 | 0.0134 |
| 10 | HfC | decoy | 0.50 | 0.116 | 0.68 | 0.428 | 0.0091 |
| 11 | LuB12 | decoy | 0.92 | 0.060 | 0.68 | 0.422 | 0.0024 |
| 12 | ZrB2 | decoy | 0.67 | 0.082 | 0.24 | 0.298 | 0.0016 |

| measure (without MgB2) | AUC | permutation p |
|---|---|---|
| score 1 (original) | 0.543 | 0.438 |
| **score 2 (revised)** | 0.743 | 0.101 |
| L alone | 0.329 | 0.851 |
| N alone | 0.771 | 0.074 |
| P alone | 0.400 | 0.735 |

Not computed: LuNi2B2C, Li2Pd3B.
