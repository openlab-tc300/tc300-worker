# Oxide and fluoride hulls with and without MP2020 corrections (ML, not DFT)

Known Materials Project entries (in the models' training data, so optimistic). Right = same side of 50 meV/atom as DFT.

| model | n | right before | right after | wrongly refuted before | wrongly refuted after | wrongly passed before | wrongly passed after | MAE before | MAE after |
|---|---|---|---|---|---|---|---|---|---|
| orb-v3 | 183 | 152 | 170 | 28 | 1 | 3 | 12 | 86 | 12 |
| mace-mpa-0 | 183 | 150 | 169 | 29 | 4 | 4 | 10 | 87 | 20 |
