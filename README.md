# Time Series Forecasting for Retail Sales Demand

## Objective
Predict future sales demand using historical time series data to enable better inventory planning and decision-making.

## Project Structure
```
data/                         # Dataset (synthetic retail sales)
src/                          # Modules: preprocessing, eda, evaluation
reports/                      # HTML report
outputs/forecasts/            # 30-day forecast CSV
run_pipeline.py               # End-to-end pipeline runner
requirements.txt              # Python dependencies
ds_project_requirement.md     # Original PRD
```

## How to Run
```bash
pip install -r requirements.txt
python3 run_pipeline.py
```

## Models
| Model | Type |
|---|---|
| Naive | Baseline |
| Moving Average (7d) | Baseline |
| XGBoost | ML |
| SARIMA(1,1,1)(1,0,1,7) | Statistical (30-day forecast) |

## Tech Stack
Python · pandas · numpy · statsmodels · scikit-learn · xgboost · matplotlib

## Deliverables
- `reports/retail-sales-forecasting-report-v26.07.01.html` — Interactive MuSigma HTML report
- `outputs/forecasts/forecast_30days.csv` — 30-day sales forecast per store/product
