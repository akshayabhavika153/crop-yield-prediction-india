# Data

This project uses the **Crop Yield in Indian States** dataset from Kaggle (state-level records, 1997 onwards).

1. Download the dataset from Kaggle by searching for "Crop Yield in Indian States". <!-- TODO: paste the exact dataset URL here -->
2. Save it here as `data/yield_prediction.csv` (19,689 rows, 1997–2020).

The CSV is git-ignored, so the dataset is never redistributed from this repo.

Expected columns:

| Column | Meaning |
|---|---|
| Crop | Crop name |
| Crop_Year | Year of cultivation |
| Season | Kharif, Rabi, Autumn, Summer, Winter or Whole Year |
| State | Indian state |
| Area | Cultivated area (hectares) |
| Production | Quantity produced |
| Annual_Rainfall | Annual rainfall for the state (mm) |
| Fertilizer | Fertilizer used (kg) |
| Pesticide | Pesticide used (kg) |
| Yield | Target: production per unit area |
