# NQFO 2026 - Implied Volatility Surface Prediction

## Overview

This project predicts missing implied volatilities (IV) for NIFTY50 index options using a 5-layer hybrid pipeline combining financial theory with machine learning. The dataset has 30-45% missing IV values across strikes, maturities, and trading dates.

## Pipeline Architecture
Raw Data -> Put-Call Parity -> Anchor Spread -> SVI Prior -> XGBoost+LGBM Ensemble -> Arbitrage Enforcement -> Submission

| Layer | Description |
|-------|-------------|
| 1. Put-Call Parity | Exact mirror fills using observed counterpart (971 rows) |
| 2. Same-Date Anchor Spread | Distance-weighted interpolation from nearest strikes (k=4) |
| 3. SVI Prior | 5-parameter smile fit in total variance space w = σ²τ |
| 4. ML Ensemble | XGBoost + LightGBM predicting residuals (IV - IV_prior) |
| 5. Arbitrage Enforcement | Calendar spread, butterfly convexity, PCP re-averaging |

## Key Results

| Metric | Value |
|--------|-------|
| CV RMSE | 0.65% |
| Train RMSE | 0.48% |
| Test IV Range | 12.76% - 35.85% |
| Test IV Mean | 20.64% |
| Calendar Fixes | 195 |
| Butterfly Fixes | 11 |
| PCP Fixes | 1,335 |

## Features (54 total)

- k/tau^gamma interactions (gamma = 0.25, 0.33, 0.50)
- Asymmetric skew features (put_skew, call_skew)
- Deep OTM features (moneyness < 0.85 or > 1.15)
- Regime detection (3 regimes via KMeans)
- Term structure slopes and ATM anchors

## Requirements

```bash
pip install -r requirements.txt
```
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
xgboost>=1.5.0
lightgbm>=3.3.0

## Usage
```bash
python solution.py
```
Output: submission.csv with columns row_id, iv_predicted

## Project Structure
```bash
.
├── solution.py          # Main pipeline script
├── train.csv            # Training data (11,640 rows)
├── test.csv             # Test data (1,699 rows to predict)
├── sample_submission.csv
├── submission.csv       # Generated predictions
└── requirements.txt
```


