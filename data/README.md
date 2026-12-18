# Data

Both data sets are public (UCI Machine Learning Repository, CC BY 4.0) and are **not** stored in this repository.
Download them with:

```bash
cd src && ../.venv/bin/python download_data.py
```

| Data set | Source | Saved as | Size | Target |
|---|---|---|---|---|
| Default of credit card clients (Taiwan, 2005) | UCI 350, doi:10.24432/C55S3H | `raw/default of credit card clients.xls` | 30,000 × 23 | default next month (22.12%) |
| Statlog German Credit | UCI 144, doi:10.24432/C5NC77 | `raw/german/german.data` | 1,000 × 20 | bad risk (30%) |

Preprocessing (all inside `src/datasets.py` and `src/common.py`, no manual edits):

- **Taiwan:** undocumented codes of EDUCATION (0, 5, 6; 345 rows) and MARRIAGE (0; 54 rows) are merged into the
  documented "other" category; SEX is recoded to 1 = female. No missing values. An identical CSV copy
  (OpenML 42477) is accepted as `raw/taiwan_uci350.csv` if the Excel file is absent.
- **German:** the 13 qualitative inputs are one-hot encoded with the first level dropped (48 inputs); sex is derived
  from "personal status and sex" (A92 = female). The documented cost matrix (bad accepted = 5, good refused = 1) gives
  the cost ratio k = 5.

Scaling (StandardScaler) is fitted inside each training fold, never on the full data.
