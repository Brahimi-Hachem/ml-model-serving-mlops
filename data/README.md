# Data

Raw data is git-ignored. Do not commit it. This repo reuses the dataset of
`fraud-detection-cost-threshold` (no new data, focus is the engineering).

- Dataset: Credit Card Fraud Detection, Dal Pozzolo, Caelen, Johnson, Bontempi (2015); OpenML id 1597.
  Also on Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Licence: Open Data Commons DbCL 1.0 per a secondary source (Amazon fraud-dataset-benchmark);
  OpenML says "Public"; the Kaggle licence field was not confirmed. See repo 2 README.
- Download: `python data/download_data.py` writes `data/raw/creditcard.csv`
  (284,807 rows, 31 columns) and checks the SHA-256.
- Tests do NOT need this file: they train on a tiny synthetic frame.
