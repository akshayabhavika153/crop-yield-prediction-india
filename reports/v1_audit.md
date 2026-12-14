# Version 1 audit

Rebuilt the original model on 19,689 rows and scored the same 3,938 test rows under the conditions of the original web app.

| Inputs | R² | MAE |
|---|---:|---:|
| 1. As trained (what v1 could report) | 0.963 | 9.43 |
| 2. Numeric inputs not scaled | 0.621 | 141.22 |
| 3. + one-hot blocks in the app's order | -0.182 | 201.41 |
| 4. + today's rainfall (0 mm) instead of annual | -0.331 | 207.51 |

Rows 2–4 are what the deployed app actually did, cumulatively.
