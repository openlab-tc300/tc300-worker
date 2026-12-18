# Hydrogen correction: which rule? (ML, not DFT)

MP adds -0.179 eV per H to compounds where H is the anion. For Ir, Pd, Ru and Os, whose electronegativity equals
that of H (2.20), the answer of its rule depends on the order of the elements in the formula; Rh, Pt and Au beat H.
Some phases of one system then get the correction and their neighbours do not.

'Step' rows: known hydrides whose hull distance depends on which of the three corrected rules is used. There the
MP value itself contains the false step, so agreeing with it is not evidence of being right.

| model | rule | n | mean error, no-step rows | right side of 50, no-step rows | mean error, step rows |
|---|---|---|---|---|---|
| orb-v3 | no correction (before) | 65 + 9 | 6.0 | 63 of 65 | 12.5 |
| orb-v3 | MP's rule, ties uncorrected | 65 + 9 | 4.7 | 63 of 65 | 2.9 |
| orb-v3 | MP's rule, ties corrected | 65 + 9 | 4.7 | 63 of 65 | 15.4 |
| orb-v3 | every hydride alike (used) | 65 + 9 | 4.7 | 63 of 65 | 15.4 |
| mace-mpa-0 | no correction (before) | 65 + 9 | 9.5 | 64 of 65 | 12.7 |
| mace-mpa-0 | MP's rule, ties uncorrected | 65 + 9 | 9.2 | 63 of 65 | 5.3 |
| mace-mpa-0 | MP's rule, ties corrected | 65 + 9 | 9.2 | 63 of 65 | 17.4 |
| mace-mpa-0 | every hydride alike (used) | 65 + 9 | 9.2 | 63 of 65 | 15.6 |

Step rows: H4Pd3, HPd, K2H4Pt, K2H6Pt, Mg2H4Ru, Na2H2Pd, Na2H4Pd, NaH2Pd3, Sr2H5Rh.

Example: under MP's rule with ties uncorrected, Ca2IrH6 goes from 10 to 103 meV/atom above the hull only because
Ca3(IrH6)2 is corrected and Ca2IrH6 is not. Treated alike it stays at 10.

The correction was fitted to measured formation enthalpies of simple hydrides; using it for Ir, Pd, Rh, Pt and Au
hydrides is our choice, not MP's. The 300 K and zero-point hulls (thermo.py) leave it out, to avoid counting
vibrations twice.
