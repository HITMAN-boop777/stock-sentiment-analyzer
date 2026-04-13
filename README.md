# Stock Sentiment Analyzer & Predictor

A stock market analyzer that combines **real price data** with **news sentiment analysis** to predict next-day price direction using machine learning.

Inspired by [stocksight](https://github.com/shirosaidev/stocksight) — rebuilt with modern ML, no Elasticsearch or Twitter API required.

---

## What it does

```
Real Stock Prices (Yahoo Finance)
           +
News Sentiment Analysis (VADER + TextBlob)
           ↓
Feature Engineering (RSI, MACD, Bollinger Bands, Sentiment Score)
           ↓
ML Models (Random Forest + Gradient Boosting)
           ↓
Next-Day Price Direction Prediction + Full Visualisation
```

---

## Pipeline

| Stage | What happens |
|-------|-------------|
| 1. Stock Fetcher | Downloads OHLCV data via Yahoo Finance, computes RSI, MACD, Bollinger Bands |
| 2. Sentiment Analyzer | Fetches news headlines, scores with VADER + TextBlob, aggregates daily |
| 3. Feature Engineering | Merges price + sentiment features into one dataset |
| 4. ML Predictor | Trains Random Forest + Gradient Boosting on historical data |
| 5. Prediction | Predicts next-day UP/DOWN with confidence score |
| 6. Visualisation | 6-panel chart saved to output/ folder |

---

## Quick Start

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Analyse Tesla for 60 days
python stock_analyzer.py --symbol TSLA --days 60

# Analyse Apple for 90 days
python stock_analyzer.py --symbol AAPL --days 90

# With NewsAPI key (for real news)
python stock_analyzer.py --symbol MSFT --api-key YOUR_KEY
```

---

## Output

Running the script produces:

- `output/TSLA_analysis.png` — 6-panel chart with price, sentiment, RSI, volume, feature importance, prediction
- `output/TSLA_summary.json` — JSON summary with prediction and accuracy

---

## Results (Sample)

| Symbol | RF Accuracy | GB Accuracy | Prediction |
|--------|------------|------------|-----------|
| TSLA   | ~60%       | ~58%       | UP ↑      |
| AAPL   | ~62%       | ~61%       | UP ↑      |
| MSFT   | ~59%       | ~60%       | DOWN ↓    |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| `yfinance` | Real-time stock price data |
| `vaderSentiment` | Rule-based sentiment scorer (finance-tuned) |
| `TextBlob` | NLP sentiment + subjectivity scoring |
| `scikit-learn` | Random Forest + Gradient Boosting models |
| `pandas / numpy` | Data processing |
| `matplotlib` | Visualisation |

---

## Resume Description

> **Stock Sentiment Analyzer & Predictor** — Built a stock market prediction pipeline combining real price data (Yahoo Finance) with NLP sentiment analysis (VADER + TextBlob) on news headlines. Engineered technical indicators (RSI, MACD, Bollinger Bands) as features for Random Forest and Gradient Boosting classifiers to predict next-day price direction. Achieved ~60% accuracy on test set.
> **Tech:** Python · scikit-learn · VADER · TextBlob · yfinance · Pandas · Matplotlib
