# Phase 0 Feasibility Report (Filtered Dataset)

- **Dataset:** `data/used_cars_filtered.csv` (`62,064` raw -> `61,101` after `963` exact duplicates removed; `6` brands, `70` models)
- **Splits:** Train `42,719` / Validation Set `9,184` / Test Set `9,198` (mapped via `spec_fingerprint`, `0` overlap)
- **Top Benchmark Model:** `XGBoost` (`CV R² 0.9444`, `CV MAE £805.68`, `Val R² 0.9319`, `Val MAE £798.87`, `Val MedAE £569.97`)
- **Decision:** `GO` — Proceed to Task 01 Data Cleaning.
