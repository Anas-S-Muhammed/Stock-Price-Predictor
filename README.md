# Tesla Stock Direction Predictor
 
A machine learning system that predicts whether Tesla's stock price will close higher or lower the following trading day, built on 9 years of historical OHLCV data using classical classification algorithms and time-series-aware feature engineering.
 
---
 
## Overview
 
Predicting stock price movement is one of the most studied and genuinely difficult problems in applied machine learning. Unlike most classification tasks, financial time series data carries properties that break standard ML assumptions — temporal dependencies, non-stationarity, and the near-impossibility of leakage-free feature construction.
 
This project approaches the problem honestly: no look-ahead bias, no data leakage, no shuffling of time-ordered data. The goal is to build a rigorous pipeline that could serve as a foundation for more sophisticated trading strategies, and to understand where classical ML hits its ceiling on market data.
 
The system achieves an AUC of 0.52 with Logistic Regression — marginally above random, which is a realistic and honest result for this class of problem.
 
---
 
## Dataset
 
- **Source**: Yahoo Finance via the `yfinance` Python library — no manual download required
- **Ticker**: TSLA (Tesla, Inc.)
- **Date range**: January 2015 — January 2024
- **Raw shape**: 2,264 trading days × 5 features
- **Columns**: `Open`, `High`, `Low`, `Close`, `Volume`
- **Final shape after feature engineering and NaN removal**: 2,235 rows × 9 features
 
---
 
## Project Structure
 
```
stock-price-predictor/
│
├── stock_price_predictor.ipynb    # Main notebook
├── main.py                        # FastAPI app
├── index.html                     # Frontend UI
├── model.pkl                      # Saved Logistic Regression model
├── scaler.pkl                     # Saved StandardScaler
└── README.md
```
 
---
 
## Methodology
 
### Phase 1 — Data Loading and Exploration
 
Historical OHLCV data was pulled directly from Yahoo Finance using `yfinance`. The library returns a MultiIndex column structure in recent versions, which was flattened using `droplevel(1)`. The dataset was verified to contain no missing values across all 2,264 trading days.
 
Initial visualizations confirmed the well-known characteristics of TSLA as an asset: relatively flat and low-volatility pricing through 2019, an explosive run to the upside in 2020-2021, and a sharp correction through 2022-2023. Volume behaviour was similarly non-stationary across the period.
 
### Phase 2 — Feature Engineering
 
This phase is the most critical in any time series ML pipeline. All features were constructed to represent information available at the close of day `t`, with the target representing the direction of day `t+1`.
 
**Target variable**: Binary label — `1` if the next day's closing price is higher than today's, `0` otherwise. Created using `shift(-1)` on the Close column, then comparing against the current Close.
 
**Moving averages**:
- 7-day MA — captures short-term momentum
- 30-day MA — captures medium-term trend
 
**Lag features**:
- `Close_Lag1` — previous day's closing price
- `Close_Lag2` — closing price two days prior
 
These give the model a minimal sense of recent price trajectory without introducing future information.
 
After all features were constructed, `dropna()` was applied once to remove the 29 rows invalidated by the 30-day rolling window. The `tomorrow_close` helper column used to construct the target was dropped before training to eliminate any possibility of data leakage.
 
**Class balance**: 1,176 up days (52.5%) vs 1,088 down days (48.7%) — near-perfect balance, making accuracy a valid metric alongside F1.
 
### Phase 3 — Exploratory Data Analysis
 
Four analyses were conducted:
 
**Closing price over time**: Confirmed the non-stationary nature of the series — dramatic price-level changes across the 9-year window.
 
**Volume over time**: Volume surged dramatically during the 2020-2021 bull run, then contracted. This creates a train/test distribution mismatch since high-volume regimes dominate the training set while the test set covers a correction period.
 
**Moving average overlay**: The 7-day and 30-day MAs confirm the momentum characteristics of TSLA — extended trending periods with sharp reversals.
 
**Correlation matrix**: All features showed extremely low correlation with the target (max 0.03). This is consistent with the efficient market hypothesis — if correlations were high, they would already be arbitraged away.
 
### Phase 4 — Data Preparation
 
**Time-series split**: A strict temporal split was enforced — the first 80% of trading days formed the training set, and the remaining 20% formed the test set. `train_test_split` from sklearn was not used, as it shuffles by default, which would constitute look-ahead bias in a time series context.
 
**Feature scaling**: `StandardScaler` was fit exclusively on the training set and used to transform both train and test.
 
### Phase 5 — Model Training
 
Three classifiers were trained:
 
| Model | Description |
|---|---|
| Logistic Regression | Linear decision boundary; strong interpretable baseline |
| Random Forest | Ensemble of decision trees; captures non-linear interactions |
| Gradient Boosting | Sequential ensemble; generally strongest on tabular data |
 
### Phase 6 — Evaluation
 
| Model | Accuracy | F1 (class 1) | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 0.51 | 0.64 | 0.52 |
| Random Forest | 0.51 | 0.57 | 0.52 |
| Gradient Boosting | 0.49 | 0.60 | 0.45 |
 
**Winner: Logistic Regression** — highest AUC and best F1 for the positive class.
 
**On the numbers**: An AUC of 0.52 sits just above random (0.50). This is an honest result. Stock direction prediction using only price-derived features is a well-studied problem with a well-documented ceiling.
 
### Phase 7 — Inference Demo
 
```python
def predict_tomorrow():
    last_row = data.drop('target', axis=1).iloc[-1]
    last_row = last_row.values.reshape(1, -1)
    last_row_scaled = scaler.transform(last_row)
    prediction = LR.predict(last_row_scaled)
    if prediction[0] == 1:
        print('UP tomorrow')
    else:
        print('DOWN tomorrow')
 
predict_tomorrow()
```
 
---
 
## Results Summary
 
- Best model: **Logistic Regression**
- AUC-ROC: **0.52**
- Accuracy: **0.51**
- Conclusion: marginally above random, consistent with the difficulty of the problem
 
---
 
## Key Learnings
 
- Time series data requires fundamentally different handling than tabular data — temporal ordering must be preserved at every step.
- Feature engineering is the bottleneck, not model selection. The ceiling here is set by the information content of the features.
- A model that performs near random is not necessarily a broken model — it may be an honest model on a genuinely difficult problem.
- Volume was the single most predictive feature — consistent with academic literature suggesting volume carries directional signal.
 
---
 
## Limitations
 
- Feature set is limited to price and volume derivatives only
- Non-stationarity: TSLA's statistical properties changed dramatically across 2015–2024
- No awareness of broader market context — S&P 500, sector performance, or correlated assets
- No transaction costs modelled — bid/ask spread and slippage would erode any edge in live trading
 
---
 
## Future Work
 
- Incorporate RSI, MACD, Bollinger Bands, and other standard technical indicators
- Add sentiment layer — news scores or social media signal
- Replace single train/test split with walk-forward validation across different market regimes
- Compare against LSTM or Transformer model for sequence modelling
- Deploy as a FastAPI endpoint that pulls live data at market close and returns a next-day forecast
 
---
 
## Dependencies
 
```
pandas
numpy
matplotlib
seaborn
scikit-learn
yfinance
fastapi
uvicorn
aiofiles
joblib
```
 
---
 
## How to Run
 
**Notebook:**
1. Clone the repository
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn yfinance`
3. Open `stock_price_predictor.ipynb` in Jupyter or VS Code
4. Run all cells in order — data is pulled live from Yahoo Finance, no CSV download needed
 
**API + UI:**
1. Install API dependencies: `pip install fastapi uvicorn aiofiles joblib`
2. Run the server: `python -m uvicorn main:app --host 0.0.0.0 --port 8000`
3. Open `http://127.0.0.1:8000` in your browser
4. Enter today's TSLA market data and hit Run Prediction
