# The 7 earlier Stage-1 passes and the controls: before vs after the review fixes

ML-computed, approximate — not DFT. Before: Stage 1 MACE-MP-0b3 (fixed 50 meV/atom rule), Stage 2 Orb v3. After: Stage 1 Orb v3 with the calibrated P(stable) and soft-mode following, Stage 2 MACE-MPA-0. E_hull in meV/atom; 'imag' = imaginary phonon branches.

| candidate | before: Stage 1 E / imag -> status | before: Stage 2 (Orb) | after: Stage 1 (Orb) E / imag, P(stable), P(band) | after: status | after: Stage 2 (MACE-MPA-0) |
|---|---|---|---|---|---|
| CaCuO2 | 1.9 / 0 | 8.0 / 0 (ml_verified) | 8.0 / 0, 0.90, 1.00 | ml_stable | 7.4 / 0, P 0.84 -> ml_verified |
| CaFe2As2 | 0.0 / 0 | 0.0 / 0 (ml_verified) | 0.0 / 0, 0.95, 1.00 | ml_stable | 1.0 / 0, P 0.93 -> ml_verified |
| Mg2CoH6 | 0.0 / 0 | 22.4 / 0 (ml_verified) | 2.5 / 0, 0.95, 0.95 | ml_stable | 0.0 / 0, P 0.94 -> ml_verified |
| Ca2IrH6 | 0.0 / 0 | 10.4 / 0 (ml_verified) | 10.4 / 0, 0.92, 0.92 | ml_stable | 0.0 / 0, P 0.94 -> ml_verified |
| Ca2AuH6 | 10.4 / 0 | 207.5 / 2 (disputed) | 152.4 / 2, 0.01, 0.01 | refuted | 151.3 / 3, P 0.01 (information only: Stage 2 would not open) |
| Sr2AuH6 | 43.3 / 0 | 171.7 / 2 (disputed) | 148.1 / 2, 0.01, 0.01 | refuted | 115.3 / 0, P 0.03 (information only: Stage 2 would not open) |
| BaV3Sb5 | 0.0 / 0 | 0.0 / 1 (disputed) | 0.0 / 0, 0.95, 1.00 | ml_stable | 0.0 / 3, P 0.93 -> disputed |
| Mg2IrH6 (control) | 0.0 / 0 | 63.2 / 0 (disputed) | 47.6 / 0, 0.52, 0.52 | ml_stable | 0.0 / 0, P 0.94 -> ml_verified |
| SrB3C3 (control) | 393.6 / 0 | 366.8 / 0 (disputed) | 366.8 / 0, 0.00, 0.00 | refuted | 361.2 / 0, P 0.00 (information only: Stage 2 would not open) |
| H3S (0 GPa, soft-mode test) | 499.8 / 0 | 857.3 / 4 (disputed) | 857.6 / 4, 0.00, 0.00 | refuted | 921.1 / 3, P 0.00 (information only: Stage 2 would not open) |

## Soft modes and hydride thermodynamics (after, Stage 1 = Orb v3)

| candidate | parent imag (lowest THz) | soft-mode result | E_hull static | with ZPE | 300 K, H2 gas 1 atm | 300 K products |
|---|---|---|---|---|---|---|
| CaCuO2 | 0 (-0.0) | - | 8.0 | - | - | - |
| CaFe2As2 | 0 (-0.0) | - | 0.0 | - | - | - |
| Mg2CoH6 | 0 (-0.0) | - | 2.5 | 21.5 | 39.4 | H2 + Mg2CoH5 |
| Ca2IrH6 | 0 (-0.0) | - | 10.4 | 1.7 | 3.1 | Ca2H5Ir + Ca3(H6Ir)2 + CaH2 |
| Ca2AuH6 | 2 (-10.92) | parent Fm-3m: 2 imag. (lowest -10.9 THz); 2 soft-mode attempt(s): no stable lower distortion | 152.4 | 188.4 | 239.1 | CaAu2 + CaH2 + H2 |
| Sr2AuH6 | 2 (-16.225) | parent Fm-3m: 2 imag. (lowest -16.2 THz); 2 soft-mode attempt(s): no stable lower distortion | 148.1 | 157.6 | 211.5 | H2 + SrAu2 + SrH2 |
| BaV3Sb5 | 1 (-0.396) | parent P6/mmm: 1 imag. (lowest -0.4 THz) -> child P1, 1.7 meV/atom lower, 0 imag. | 0.0 | - | - | - |
| Mg2IrH6 (control) | 0 (-0.0) | - | 47.6 | 57.7 | 75.6 | H2 + Mg2H5Ir |
| SrB3C3 (control) | 0 (-0.0) | - | 366.8 | - | - | - |
| H3S (0 GPa, soft-mode test) | 4 (-47.528) | parent Im-3m: 4 imag. (lowest -47.5 THz); 2 soft-mode attempt(s): turns into another structure (P1) | 857.6 | 797.1 | 859.3 | H2 + H2S |
