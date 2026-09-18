# Tesla Stock Direction Predictor

A time-series machine-learning project that turns historical Tesla (TSLA) OHLCV data into a next-trading-day direction classification: **UP** or **DOWN**. The repository combines a reproducible analysis notebook with a small FastAPI service and browser UI, making the modeling work inspectable while also exposing a trained classifier through an interactive demo.

> **Value proposition:** demonstrates leakage-aware feature construction, chronological evaluation, model comparison, artifact serialization, and delivery of a trained classifier behind a simple web interface.

## Overview

The project studies whether price- and volume-derived signals contain enough information to classify whether Tesla's next closing price will be higher than the current close. The notebook downloads TSLA history from Yahoo Finance with `yfinance`, explores the resulting series, creates rolling and lag features, trains three classical classifiers, evaluates them on a time-ordered holdout set, and saves the Logistic Regression model and scaler used by the API.

The repository is best understood as an educational/research prototype rather than a trading system. Its recorded test results are close to chance, and the API returns a directional label only; it does not provide a price target, confidence score, portfolio advice, or transaction-cost-aware backtest.

## Features

- Downloads TSLA daily OHLCV history for **2015-01-01 through 2024-01-01** directly from Yahoo Finance.
- Handles the `yfinance` MultiIndex columns by flattening them to `Close`, `High`, `Low`, `Open`, and `Volume`.
- Builds the binary target from the following trading day's close.
- Engineers 7-day and 30-day moving averages plus one- and two-day close lags.
- Preserves temporal order with an 80/20 chronological train/test split; the notebook does not use a shuffled `train_test_split`.
- Fits `StandardScaler` on training data only, then transforms the test data with that fitted scaler.
- Compares Logistic Regression, Random Forest, and Gradient Boosting classifiers.
- Includes classification reports, confusion matrices, and ROC/AUC analysis in the notebook.
- Serves a browser form and a `POST /predict` endpoint through FastAPI using the committed `model.pkl` and `scaler.pkl` artifacts.

## Tech stack

| Area | Technologies evidenced in the repository |
| --- | --- |
| Data and analysis | Python, pandas, NumPy, Matplotlib, Seaborn, `yfinance` |
| Modeling | scikit-learn: Logistic Regression, Random Forest, Gradient Boosting, StandardScaler |
| Model persistence | joblib (`model.pkl`, `scaler.pkl`) |
| API | FastAPI, Uvicorn |
| Frontend | Static HTML, CSS, and browser JavaScript using `fetch` |

## Repository structure

```text
.
├── stock_price_predictor.ipynb  # Data download, EDA, feature engineering, training, evaluation
├── main.py                      # FastAPI app and /predict endpoint
├── index.html                   # Browser form and result display
├── model.pkl                    # Serialized Logistic Regression model
├── scaler.pkl                   # Serialized StandardScaler
└── README.md
```

## Modeling workflow

```mermaid
flowchart LR
    A[Yahoo Finance\nTSLA OHLCV] --> B[Flatten columns\nand inspect data]
    B --> C[Target: next close\nhigher = 1]
    B --> D[7/30-day MAs\nclose lags 1/2]
    C --> E[Drop invalid rows]
    D --> E
    E --> F[Chronological 80/20 split]
    F --> G[Fit scaler on train\ntransform train/test]
    G --> H[Train LR, RF,\nGradient Boosting]
    H --> I[Reports, confusion matrices,\nROC/AUC]
    H --> J[Save LR + scaler]
    J --> K[FastAPI /predict\nUP or DOWN]
```

The target is created with `Close.shift(-1)` and is `1` when the next close exceeds the current close. Feature construction uses the current and historical observations available to the row; the notebook drops the helper `tomorrow_close` before training. The 30-day rolling window and lag features introduce missing values, which are removed before splitting. The recorded dataset contains **2,264 rows and five raw columns**; the target and engineered columns are then used for modeling after null removal.

## Evaluation and current results

The notebook's recorded evaluation uses **447 test observations** from the chronological holdout. The reported results are:

| Model | Accuracy | F1 (class 1) | ROC-AUC |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.51 | 0.64 | 0.5242 |
| Random Forest | 0.50 | 0.57 | 0.4944 |
| Gradient Boosting | 0.49 | 0.60 | 0.4514 |

Logistic Regression is the strongest of the recorded alternatives by ROC-AUC and accuracy, but its AUC is only marginally above the 0.50 random baseline. Accordingly, the current status is **a working prototype with a near-chance predictive signal**, not evidence of a production-ready trading edge.

One implementation detail is worth noting: the notebook's demonstration function calls the Random Forest object for a one-row prediction, while the serialized `model.pkl` is written from the Logistic Regression object and is what `main.py` loads. The API therefore reflects the saved Logistic Regression artifact, not the notebook demo function.

## Run locally

The repository does not include a `requirements.txt` or other package manifest. Install the packages used by the notebook and service explicitly:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn yfinance fastapi uvicorn aiofiles joblib
```

### Notebook analysis

Open `stock_price_predictor.ipynb` in Jupyter or VS Code and run the cells in order:

```bash
jupyter notebook stock_price_predictor.ipynb
```

The notebook downloads data at runtime, so an internet connection is required. It recreates the analysis and model-training workflow; rerunning it may produce different data-dependent results as the source or library versions change.

### FastAPI demo

From the repository root, start the service so its relative paths can find `model.pkl`, `scaler.pkl`, and `index.html`:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The page accepts nine numeric inputs:

- `close`, `high`, `low`, `open`, and `volume`
- `ma_7` and `ma_30`
- `lag1` and `lag2` (the prior one and two closes)

The UI sends them as query parameters in a `POST` request to `/predict`. The API scales the values, applies the saved model, and returns JSON such as:

```json
{"prediction":"UP"}
```

The frontend is currently hard-coded to call `http://127.0.0.1:8000/predict`; use the local browser and port shown above for the included UI. No deployment configuration is committed.

## Limitations

The feature set is restricted to OHLCV-derived variables and two moving averages/two close lags. The evaluation is a single chronological holdout rather than walk-forward validation across market regimes. The project does not model transaction costs, slippage, position sizing, risk, or returns, and it does not ingest broader market, sector, macroeconomic, news, or sentiment context. The API also requires the caller to supply already-computed rolling averages and lag values; it does not fetch or calculate them automatically.

## Future improvements

- Add reproducible dependency pinning and a small test suite for feature ordering, artifact loading, and the `/predict` contract.
- Replace the single holdout with walk-forward or expanding-window validation and report results by market regime.
- Add technical, market-context, and sentiment features only with leakage-safe timestamp alignment.
- Compare against a documented naive baseline and evaluate trading returns after costs, not only classification metrics.
- Move feature calculation and live-data retrieval into the service so callers cannot accidentally provide inconsistent inputs.
- Add input validation, configurable CORS, structured error responses, and deployment configuration.
- Revisit model selection and calibration only after establishing a robust out-of-sample evaluation protocol.

## Disclaimer

This project is for learning and experimentation. Its outputs are directional classifications from a historical model with near-chance recorded performance and are **not financial advice**.
