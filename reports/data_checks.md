# Data checks

- 19,689 rows, 1997–2020; the last year has only 37 rows.
- log(Yield) vs log(Production / Area): correlation **0.995**. Yield is essentially Production / Area, so Production leaks the target.
- Fertilizer / Area: largest spread within any single year = **0.0000**. Every row uses the same national rate for its year, so Fertilizer = Area × rate(year).
- Pesticide / Area: largest spread within any single year = **0.0000**. Same construction.
- So Fertilizer and Pesticide add nothing beyond Area and Crop_Year, and are excluded from the forecast model.
- Annual_Rainfall: at most 1 value per state per year (state-level, not crop-specific).
- 47 of 55 crops have a median yield below 5; Coconut has a median of 8,466. Raw-unit R² is dominated by that gap.
