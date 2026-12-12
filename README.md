# StockAI — Quant Research Dashboard

An AI-assisted stock research and portfolio analytics prototype built with Python, Streamlit, Pandas and Plotly.

## Dashboard
- Overview
- Price & Forecast
- Model Lab
- Portfolio
- Risk
- Sentiment
- Recommendations

## Run locally
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py

## Methodology
The dashboard loads saved research artifacts. It does not train models on startup.

Historical snapshot: 4 December 2026.

## Limitations
- One-trading-day forecast horizon.
- Historical data snapshot, not live market data.
- No broker integration or live trading.
- Sentiment coverage is limited.

## Disclaimer
For educational and research purposes only. Not investment advice. Past performance does not guarantee future results.
