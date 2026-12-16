# Independent test scenes (Table 5)

12 Sentinel-1 scenes of four reservoirs in the Guadiana River Basin that were not used to train or validate the model.

Each scene has two masks on the same grid (same size, coordinate reference system and georeferencing):

| File | Content |
|---|---|
| `<reservoir>-<dd>-<mm>-<yyyy>_gt.tif` | manually digitised reference mask (1 = water, 0 = non-water) |
| `<reservoir>-<dd>-<mm>-<yyyy>_pred.tif` | mask predicted by the model (1 = water, 0 = non-water) |

| Alange | Orellana | Peñarroya | Vallehermoso |
|---|---|---|---|
| alange-03-01-2024 | orellana-04-10-2022 | penarroya-05-03-2025 | vallehermoso-12-03-2026 |
| alange-06-01-2021 | orellana-07-02-2023 | penarroya-09-01-2023 | vallehermoso-13-11-2018 |
| alange-22-06-2019 | orellana-08-07-2025 | penarroya-20-06-2024 | vallehermoso-25-08-2015 |
