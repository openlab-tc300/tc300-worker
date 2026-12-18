# Stage 2 benchmark (Orb v3 vs MACE-MP-0b3), ML-computed, approximate — not DFT

## Validation (known answers and controls)

| material | expected | MACE E_hull / imag | Orb E_hull / imag (signed) | Orb supercell | agree? | Orb verdict |
|---|---|---|---|---|---|---|
| MgB2 | stable | 3.5 / 0 | 0.0 / 0 (+0.0) | 4x4x4 | yes | stable |
| MgH2 | stable | 0.0 / 0 | 0.0 / 0 (-0.0) | 5x3x3 | yes | stable |
| H3S (150 GPa geometry) | unstable at 0 GPa | 499.8 / 0 | 857.3 / 4 (+857.3) | 4x4x4 | yes | unstable |
| Mg simple cubic (made up) | unstable | 357.2 / 2 | 429.9 / 2 (+429.9) | 5x5x5 | yes | unstable |
| Mg2IrH6 (control) | not made (Mg2IrH5 is) | 0.0 / 0 | 63.2 / 0 (+63.2) | 2x2x2 | NO | unstable |
| SrB3C3 (control) | made at high pressure, metastable | 393.6 / 0 | 366.8 / 0 (+366.8) | 2x2x2 | yes | unstable |
| Ca2AuH6 (control) | idea (best hydride pass) | 10.4 / 0 | 207.5 / 2 (+207.5) | 3x3x3 | NO | unstable |

## Stage 2 on the Stage-1 passes

| candidate | Stage 1 (MACE) E_hull / imag | MACE re-run | Orb E_hull / imag (signed) | ΔE (Orb−MACE) | Orb hull confidence | status | reason |
|---|---|---|---|---|---|---|---|
| CaCuO2 | 1.9 / 0 | 1.9 / 0 | 8.0 / 0 (+8.0) | +6.1 | high | ml_verified | – |
| CaFe2As2 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 (-0.1) | +0.0 | medium | ml_verified | – |
| Ca2AuH6 | 10.4 / 0 | 10.4 / 0 | 207.5 / 2 (+207.5) | +197.1 | medium | disputed | 2nd model: 208 meV/atom above hull (Stage 1: 10); 2nd model: 2 imaginary phonon branches (Stage 1: 0) |
| Sr2AuH6 | 43.3 / 0 | 43.3 / 0 | 171.7 / 2 (+171.7) | +128.4 | medium | disputed | 2nd model: 172 meV/atom above hull (Stage 1: 43); 2nd model: 2 imaginary phonon branches (Stage 1: 0) |
| Mg2CoH6 | 0.0 / 0 | 0.0 / 0 | 22.4 / 0 (+22.4) | +22.4 | medium | ml_verified | – |
| Ca2IrH6 | 0.0 / 0 | 0.0 / 0 | 10.4 / 0 (+10.4) | +10.4 | medium | ml_verified | – |
| BaV3Sb5 | 0.0 / 0 | 0.0 / 0 | 0.0 / 1 (-32.4) | +0.0 | low | disputed | 2nd model: 1 imaginary phonon branches (Stage 1: 0) |
