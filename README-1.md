# Beyond Recorded Sales

**Correcting Censored Demand for Machine Learning Forecasting and Stockout Prediction in Fresh Food Retail**

MSc Business Analytics Project (BUSI1783), University of Greenwich
Bramha Tejeswara Achari Yedurooru, 001524714

## The problem
When a fresh product sells out, the till stops recording demand. Forecasts trained on recorded
sales can therefore be too low, which leads to small orders and more stockouts. This project
estimates the hidden demand, tests whether that improves forecasts, predicts next-day stockouts
and explains what drives them.

## Main results
| Question | Result (28 days of cross-validation) |
|---|---|
| H1: machine learning beats simple forecasts | Supported. XGBoost WAPE 31.7% vs 35.4% for a 7-day moving average |
| H2: machine learning predicts stockouts better than logistic regression | Supported. PR-AUC 0.679 vs 0.646 |
| H3: training on corrected demand improves accuracy | **Not supported** on the planned test. WAPE 34.1% vs 31.7% |
| RQ2: main stockout driver | Hours out of stock on the previous day |
| Do national news features help? | No clear benefit in cross-validation |

A supplementary experiment, added after H3 was rejected, used products with known demand. It shows
that scoring only stockout-free days can hide the benefit of correction: over all days, corrected
demand gave the lower error (41.4% vs 46.4%, medium setting). H3 remains not supported.

## Data
| File | Content | Source |
|---|---|---|
| `data/processed/model_base.parquet` | Dataset used for the analysis: 50 stores, 18 cities, 424 products, 97 days, with news features lagged by one day | FreshRetailNet-50K and GDELT |
| `data/processed/gdelt_daily_china_features.csv` | Daily China news features | GDELT 2.0 Global Knowledge Graph |

- **FreshRetailNet-50K** by Dingdong-Inc, https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K,
  licence CC BY 4.0. Changes made: 50 stores sampled, two zero-price products removed, news features added.
- **GDELT Project**, https://www.gdeltproject.org. The features come from a systematic sample of 4 of the
  96 daily files, so they are shares and averages, not article counts.

The raw files (about 2.6 GB) are not stored here. Scripts 01 and 02 download them again.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/main_analysis.ipynb
python -m pytest -q
```
The notebook starts from `model_base.parquet`, so no download is needed.

## Pipeline
| Script | Purpose |
|---|---|
| 01 to 04 | Download and inspect both sources |
| 05 to 08 | Clean and validate all records |
| 09 | Daily China news features in China time |
| 10 | Sample 50 stores, remove giveaway products, join news with a one-day lag |
| 11 | Correct demand hidden by stockouts and validate it |
| 12 | Features that use past information only |
| 13 | Tune, train and test the models (H1, H2, H3) |
| 14 | Supplementary experiment on H3 (needs the full cleaned data) |
| 15 | SHAP drivers, cost of errors, figures |

## Rules against data leakage
1. The correction is learnt from days 1 to 62, before the first test window.
2. Every sales, stockout, weather and news feature stops at the day before the forecast.
3. Models are always trained on earlier days than the days they are tested on.
4. The final 7 days are used once, after all settings were fixed.

## Note on zero discounts
Early reports in `results/` label rows with discount = 0 as "likely missing". Later analysis showed that
almost all of them belong to two products that are priced at zero nearly every day and sell far more than
average. They look like giveaway items and are removed in script 10.
