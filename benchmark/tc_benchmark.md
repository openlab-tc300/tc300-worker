# Tc estimate benchmark (ML-computed, approximate — not DFT)

Model: BETE-NET CPD (ensemble), 20 members, fed with MACE-MP-0b3 phonons. Gibson, Hire, Hennig et al., npj Comput. Mater. 11, 7 (2025), arXiv:2401.16611; BETE-NET Apache-2.0.

| material | lit. Tc (K) | in BETE-NET training data | lambda (CPD) | w_log (K) | Tc mu*=0.10 | Tc mu*=0.13 | CSO Tc mu*=0.10 | metal check | imag. modes | rank score |
|---|---|---|---|---|---|---|---|---|---|---|
| MgB2 | 39 | yes | 0.29 ± 0.12 | 636 | 0.2 | 0.0 | 4.5 | likely-metal | 0 | 0.2 |
| Nb3Sn | 18.3 | no | 0.62 ± 0.19 | 173 | 4.6 | 3.3 | 1.1 | unknown | 0 | 4.6 |
| V3Si | 17.1 | no | 1.02 ± 0.24 | 215 | 16.3 | 13.9 | 5.5 | unknown | 0 | 16.3 |
| NbN | 16 | yes | 0.57 ± 0.24 | 191 | 3.8 | 2.6 | 0.9 | unknown | 3 | 3.8 |
| YNi2B2C | 15.5 | no | 0.27 ± 0.05 | 317 | 0.1 | 0.0 | 0.1 | unknown | 0 | 0.1 |
| CaC6 | 11.5 | no | 0.34 ± 0.11 | 395 | 0.6 | 0.2 | 2.5 | likely-metal | 2 | 0.6 |
| NbC | 11.1 | yes | 0.72 ± 0.24 | 256 | 9.9 | 7.6 | 9.8 | unknown | 0 | 9.9 |
| TaC | 10.3 | yes | 0.79 ± 0.30 | 208 | 10.0 | 8.0 | 11.2 | unknown | 0 | 10.0 |
| ZrN | 10 | yes | 0.75 ± 0.27 | 271 | 11.5 | 9.0 | 3.9 | unknown | 0 | 11.5 |
| Nb | 9.25 | yes | 1.09 ± 0.48 | 158 | 13.2 | 11.5 | 8.7 | likely-metal | 0 | 13.2 |
| Pb | 7.19 | yes | 1.74 ± 0.73 | 52 | 7.8 | 7.0 | 4.9 | likely-metal | 0 | 7.8 |
| TiN | 5.6 | yes | 0.40 ± 0.12 | 363 | 1.4 | 0.6 | 6.9 | unknown | 0 | 1.4 |
| V | 5.38 | yes | 1.44 ± 0.36 | 206 | 25.0 | 22.4 | 17.1 | likely-metal | 2 | 25.0 |
| Ta | 4.47 | yes | 0.63 ± 0.12 | 146 | 4.0 | 2.9 | 1.5 | likely-metal | 0 | 4.0 |
| Sn | 3.72 | no | 1.02 ± 0.60 | 55 | 4.3 | 3.6 | 0.2 | likely-metal | 0 | 4.3 |
| In | 3.41 | no | 1.38 ± 0.63 | 45 | 5.3 | 4.7 | 0.8 | likely-metal | 1 | 5.3 |
| Tl | 2.38 | no | 2.31 ± 1.57 | 44 | 8.9 | 8.1 | 2.6 | likely-metal | 0 | 8.9 |
| Al | 1.18 | yes | 0.59 ± 0.20 | 224 | 5.0 | 3.5 | 1.9 | likely-metal | 0 | 5.0 |
| Mo | 0.92 | yes | 0.82 ± 0.25 | 196 | 10.1 | 8.2 | 2.1 | likely-metal | 0 | 10.1 |
| Zn | 0.85 | yes | 0.65 ± 0.23 | 123 | 3.6 | 2.6 | 0.0 | likely-metal | 0 | 3.6 |
| Cu | 0 | no | 0.11 ± 0.04 | 186 | 0.0 | 0.0 | 0.0 | likely-metal | 0 | 0.0 |
| Ag | 0 | no | 0.41 ± 0.17 | 90 | 0.4 | 0.2 | 0.2 | likely-metal | 0 | 0.4 |
| Au | 0 | no | 0.54 ± 0.61 | 62 | 1.1 | 0.7 | 0.0 | likely-metal | 0 | 1.1 |
| Na | 0 | no | 0.82 ± 0.29 | 76 | 4.0 | 3.2 | 2.0 | likely-metal | 0 | 4.0 |
| K | 0 | no | 0.45 ± 0.31 | 66 | 0.5 | 0.3 | 0.0 | likely-metal | 0 | 0.5 |
| Mg | 0 | no | 0.34 ± 0.14 | 205 | 0.3 | 0.1 | 0.5 | likely-metal | 0 | 0.3 |
| AlB2 | 0 | yes | 0.27 ± 0.07 | 449 | 0.1 | 0.0 | 0.9 | likely-metal | 0 | 0.1 |
| TiB2 | 0 | yes | 0.21 ± 0.03 | 492 | 0.0 | 0.0 | 0.0 | unknown | 0 | 0.0 |
| ZrB2 | 0 | no | 0.28 ± 0.07 | 460 | 0.1 | 0.0 | 1.0 | unknown | 0 | 0.1 |
| MgO | 0 | no | 0.44 ± 0.18 | 370 | 2.5 | 1.3 | 11.0 | likely-insulator | 0 | 0.0 |
| NaCl | 0 | no | 0.67 ± 0.22 | 123 | 4.0 | 3.0 | 2.8 | likely-insulator | 0 | 0.0 |
| Mg2IrH6 (prediction) | 160 | no | 0.23 ± 0.09 | 282 | 0.0 | 0.0 | 0.4 | unknown | 0 | 0.0 |

```
{
 "label": "ML-computed, approximate \u2014 not DFT",
 "model": "BETE-NET CPD (ensemble)",
 "nModels": 20,
 "citation": "Gibson, Hire, Hennig et al., npj Comput. Mater. 11, 7 (2025), arXiv:2401.16611; BETE-NET Apache-2.0",
 "wallS": 0,
 "all_experimental": {
  "rankScoreK": {
   "n": 31,
   "spearman": 0.513,
   "scAboveNonSC": 0.923
  },
  "tcK_mu010": {
   "n": 31,
   "spearman": 0.43,
   "scAboveNonSC": 0.873
  },
  "lambda": {
   "n": 31,
   "spearman": 0.267,
   "scAboveNonSC": 0.811
  },
  "cso_rank": {
   "n": 31,
   "spearman": 0.629,
   "scAboveNonSC": 0.886
  }
 },
 "not_in_training_set": {
  "rankScoreK": {
   "n": 16,
   "spearman": 0.579,
   "scAboveNonSC": 0.873
  },
  "tcK_mu010": {
   "n": 16,
   "spearman": 0.467,
   "scAboveNonSC": 0.81
  },
  "lambda": {
   "n": 16,
   "spearman": 0.292,
   "scAboveNonSC": 0.746
  },
  "cso_rank": {
   "n": 16,
   "spearman": 0.542,
   "scAboveNonSC": 0.825
  }
 },
 "MgB2_above_Cu": true
}
```