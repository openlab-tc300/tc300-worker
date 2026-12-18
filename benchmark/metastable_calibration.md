# Metastable-band calibration (ML-computed, approximate — not DFT)

| control | family | ML E_hull (meV/atom) | ML E_hull, MP-only hull | MP DFT E_hull | imag. modes | how it was made |
|---|---|---|---|---|---|---|
| SrB3C3 | bc-framework | 356.9 | 356.9 | - | 0 | made at ~50 GPa, recovered to ambient: Zhu et al., Sci. Adv. 6, eaay8361 (2020); CIF from tc300-ideas control |
| Fe3C (cementite) | other | 0.0 | 0.0 | 56.1 | 0 | cementite, in every steel |
| Fe5C2 (Hagg carbide) | other | 0.0 | 0.0 | 59.2 | 0 | Hagg carbide, Fischer-Tropsch catalysts |
| Co2C | other | 94.2 | 94.2 | 109.1 | 0 | synthesized (e.g. Co2C nanoparticles), metastable carbide |
| Co3C | other | 82.2 | 82.2 | 131.0 | 2 | synthesized metastable carbide |
| Ni3C | other | 80.7 | 80.7 | 58.9 | 0 | synthesized metastable carbide |
| diamond C | other | 142.4 | 142.4 | 138.3 | 0 | diamond, metastable vs graphite at ambient |
| cubic BN | other | 17.3 | 17.3 | 77.4 | 0 | c-BN, high-pressure synthesis, metastable at ambient |
| Nb3Ge (A15) | other | 47.1 | 47.1 | 53.7 | 0 | A15 Nb3Ge (Tc 23 K), sputtered films, metastable |
| Nb3Si (A15) | other | 104.9 | 104.9 | 111.8 | 0 | A15 Nb3Si, high-pressure / explosive synthesis, metastable |
| Nb3Al (A15) | other | 45.3 | 45.3 | 46.1 | 0 | A15 Nb3Al (Tc 18 K), quenched |
| Ba8Si46 (clathrate I) | other | 0.0 | 0.0 | 86.3 | 0 | high-pressure synthesized clathrate (Tc 8 K) |
| Ge136 (clathrate II) | other | 0.0 | 0.0 | 24.9 | 0 | guest-free Ge clathrate, Guloy et al., Nature 443, 320 (2006) |
| gamma-MgH2 | hydride | 1.4 | 1.4 | 0.7 | 0 | high-pressure / ball-milled orthorhombic MgH2, metastable |
| alpha-AlH3 | hydride | 0.0 | 0.0 | 9.1 | 0 | alane, synthesized, metastable at ambient (slow H2 loss) |
| gamma-AlH3 | hydride | 5.5 | 5.5 | 12.9 | 0 | gamma-alane polymorph, synthesized |
| LiAlH4 | hydride | 0.0 | 0.0 | 13.1 | 0 | lithium alanate, commercial reagent |

Limits applied (meV/atom): {'hydride': 50.0, 'bc-framework': 50.0, 'other': 150.0}
Per family: {"hydride": {"nControls": 4, "nAbove50": 0, "maxMLEHullMeV": 5.5, "candidateLimitMeV": 50.0, "applied": false, "controls": ["gamma-MgH2", "alpha-AlH3", "gamma-AlH3", "LiAlH4"]}, "bc-framework": {"nControls": 1, "nAbove50": 1, "maxMLEHullMeV": 356.9, "candidateLimitMeV": 360.0, "applied": false, "controls": ["SrB3C3"]}, "other": {"nControls": 12, "nAbove50": 5, "maxMLEHullMeV": 142.4, "candidateLimitMeV": 150.0, "applied": true, "controls": ["Fe3C (cementite)", "Fe5C2 (Hagg carbide)", "Co2C", "Co3C", "Ni3C", "diamond C", "cubic BN", "Nb3Ge (A15)", "Nb3Si (A15)", "Nb3Al (A15)", "Ba8Si46 (clathrate I)", "Ge136 (clathrate II)"]}}
ML minus DFT: {'n': 16, 'meanMLminusDFT': -23.0, 'sd': 28.9, 'maxAbs': 86.3}