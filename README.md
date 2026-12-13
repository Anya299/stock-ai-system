# AI-Based Stock Market Prediction & Portfolio Optimization System

An integrated financial research platform for stock-market forecasting, sentiment analysis and portfolio optimization.

**Author:** Ananya S

**GitHub:** https://github.com/Anya299

## Overview
The project investigates data-driven stock-market forecasting and portfolio construction using historical market data, financial indicators, machine-learning models and sentiment features.

## Core Components
- Market and macroeconomic data ingestion
- Data cleaning and quality validation
- Point-in-time macroeconomic feature construction
- Technical and financial feature engineering
- Machine-learning forecasting
- Financial-news sentiment analysis
- Portfolio optimization and backtesting
- Investment recommendation analysis
- Interactive Streamlit dashboard

## Technology Stack
- Python
- pandas and NumPy
- scikit-learn
- XGBoost
- yfinance
- PyArrow
- Streamlit
- Matplotlib
- PyYAML
- pytest

## Verification
Run automated tests: `.\.venv\Scripts\python.exe -m pytest -q`

Launch dashboard: `.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py`

**Current status:** 75 automated tests passed. Full end-to-end rebuild automation is still under development.

## Research Disclaimer
This project is for educational and research purposes. Predictions are experimental and do not guarantee future market performance.
## Dashboard

The interactive Streamlit dashboard supports ticker selection, historical analysis, recommendation signal adjustments, position-cap controls, risk-free-rate adjustments and downloadable CSV outputs.

The dashboard loads saved research artifacts during normal startup instead of retraining models.

**Live Dashboard:** https://stock-ai-system-ananya.streamlit.app

## Local Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## Research Disclaimer

This project is an experimental financial research and decision-support system. Predictions and recommendations are not guaranteed to be accurate and should not be treated as personalized financial advice.
