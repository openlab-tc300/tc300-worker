# ALIGNN2 Alexandria Tc benchmark (ML-computed, approximate — not DFT)

Model: alignn 2026.11.2 / alex_supercon_{Tc,la,wlog}. ALIGNN: Choudhary & DeCost, npj Comput. Mater. 7, 185 (2021); Alexandria superconductor data: Cerqueira, Sanna, Marques et al. (Alexandria database); NIST licence.
Structures relaxed with MACE first. Training-set overlap unknown (dataset not downloaded).

| material | lit. Tc (K) | ALIGNN Tc (K) | ALIGNN Tc, unrelaxed input | lambda | w_log | BETE-NET rank (K) | metal check |
|---|---|---|---|---|---|---|---|
| MgB2 | 39 | 1.0 | 1.0 | 0.26 | 581 | 0.2 | likely-metal |
| Nb3Sn | 18.3 | 15.2 | 15.2 | 1.38 | 119 | 4.58 | unknown |
| V3Si | 17.1 | 8.2 | 8.2 | 0.58 | 300 | 16.31 | unknown |
| NbN | 16 | 15.9 | 15.9 | 0.95 | 272 | 3.83 | unknown |
| YNi2B2C | 15.5 | 4.2 | 4.2 | 0.49 | 306 | 0.05 | unknown |
| CaC6 | 11.5 | 0.1 | 0.2 | 0.27 | 577 | 0.64 | likely-metal |
| NbC | 11.1 | 13.7 | 13.7 | 0.72 | 350 | 9.89 | unknown |
| TaC | 10.3 | 11.1 | 11.1 | 0.72 | 286 | 10.04 | unknown |
| ZrN | 10 | 10.8 | 10.8 | 0.66 | 364 | 11.5 | unknown |
| Nb | 9.25 | 13.3 | 13.3 | 1.01 | 161 | 13.23 | likely-metal |
| Pb | 7.19 | 6.7 | 6.7 | 1.60 | 33 | 7.76 | likely-metal |
| TiN | 5.6 | 8.9 | 8.9 | 0.58 | 426 | 1.44 | unknown |
| V | 5.38 | 16.5 | 16.5 | 0.98 | 210 | 24.98 | likely-metal |
| Ta | 4.47 | 10.3 | 10.3 | 0.91 | 138 | 3.98 | likely-metal |
| Sn | 3.72 | 6.2 | 5.7 | 1.00 | 86 | 4.28 | likely-metal |
| In | 3.41 | 2.6 | 3.0 | 0.58 | 85 | 5.33 | likely-metal |
| Tl | 2.38 | 4.6 | 4.5 | 0.90 | 57 | 8.91 | likely-metal |
| Al | 1.18 | 2.2 | 2.2 | 0.44 | 278 | 4.97 | likely-metal |
| Mo | 0.92 | 1.9 | 1.9 | 0.48 | 259 | 10.06 | likely-metal |
| Zn | 0.85 | 0.5 | 0.4 | 0.41 | 149 | 3.6 | likely-metal |
| Cu | 0 | 0.0 | 0.0 | 0.13 | 221 | 0.0 | likely-metal |
| Ag | 0 | 0.0 | 0.0 | 0.32 | 174 | 0.42 | likely-metal |
| Au | 0 | 0.5 | 0.5 | 0.44 | 83 | 1.06 | likely-metal |
| Na | 0 | 0.1 | 0.1 | 0.24 | 130 | 3.96 | likely-metal |
| K | 0 | 0.1 | 0.1 | 0.28 | 70 | 0.49 | likely-metal |
| Mg | 0 | 0.0 | 0.0 | 0.24 | 243 | 0.29 | likely-metal |
| AlB2 | 0 | 2.1 | 2.1 | 0.39 | 578 | 0.07 | likely-metal |
| TiB2 | 0 | 0.0 | 0.0 | 0.16 | 589 | 0.0 | unknown |
| ZrB2 | 0 | 0.2 | 0.2 | 0.22 | 562 | 0.13 | unknown |
| MgO | 0 | 5.5 | 5.6 | 0.64 | 323 | 0.0 | likely-insulator |
| NaCl | 0 | 0.0 | 0.0 | 0.22 | 130 | 0.0 | likely-insulator |
| Mg2IrH6 (prediction) | 160 | 11.0 | 9.8 | 0.80 | 429 | 0.0 | unknown |

```
{
 "model": "ALIGNN2 alex_supercon (Tc, lambda, w_log)",
 "version": "alignn 2026.11.2 / alex_supercon_{Tc,la,wlog}",
 "label": "ML-computed, approximate \u2014 not DFT",
 "trainingOverlap": "unknown (Alexandria supercon dataset not downloaded)",
 "wallS": 91,
 "alignnTcK": {
  "n": 31,
  "spearman": 0.711,
  "scAboveNonSC": 0.936
 },
 "alignnRankK": {
  "n": 31,
  "spearman": 0.756,
  "scAboveNonSC": 0.973
 },
 "alignnLambda": {
  "n": 31,
  "spearman": 0.585,
  "scAboveNonSC": 0.918
 },
 "betenetRankK": {
  "n": 31,
  "spearman": 0.513,
  "scAboveNonSC": 0.923
 },
 "nonzeroOnly_alignnTcK": {
  "n": 20,
  "spearman": 0.334,
  "scAboveNonSC": null
 }
}
```