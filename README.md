# \# AI-Based Stock Market Prediction \& Portfolio Optimization System

# 

# An integrated financial research platform combining machine learning, neural-network experimentation, financial-news sentiment analysis, portfolio optimization and interactive analytics.

# 

# \*\*Author:\*\* Ananya S  

# \*\*GitHub:\*\* \[Anya299](https://github.com/Anya299)  

# \*\*Repository:\*\* \[stock-ai-system](https://github.com/Anya299/stock-ai-system)  

# \*\*Live Dashboard:\*\* \[Open Streamlit App](https://stock-ai-system-ananya.streamlit.app)

# 

# \---

# 

# \## Overview

# 

# The AI-Based Stock Market Prediction \& Portfolio Optimization System is an end-to-end financial research project designed to investigate short-horizon stock-return prediction and portfolio performance.

# 

# It combines historical market data, engineered financial indicators, classical machine-learning models, a feed-forward neural network, news sentiment features and Modern Portfolio Theory-based optimization.

# 

# The project also provides an interactive Streamlit dashboard for exploring predictions, model performance, portfolio analytics, risk indicators and recommendations.

# 

# This is an experimental research and decision-support system, not a guaranteed-profit trading platform.

# 

# \## Key Features

# 

# \- Historical financial-data ingestion and preprocessing.

# \- Financial feature engineering.

# \- Next-observed-session stock log-return prediction.

# \- Classical machine-learning experiments.

# \- Feed-forward neural-network training and multi-seed ensembling.

# \- Financial-news sentiment analysis using VADER.

# \- Maximum-Sharpe portfolio optimization.

# \- Equal-weight and benchmark portfolio comparisons.

# \- Historical backtesting and risk analysis.

# \- Efficient frontier and portfolio visualizations.

# \- Interactive Streamlit dashboard.

# \- Downloadable recommendation and rebalancing outputs.

# \- Automated tests for major processing and modelling components.

# 

# \## Technology Stack

# 

# | Area | Technologies |

# |---|---|

# | Programming | Python |

# | Data Processing | Pandas, NumPy |

# | Machine Learning | Scikit-learn, XGBoost |

# | Deep Learning | Feed-forward MLP |

# | Sentiment Analysis | VADER |

# | Visualization | Plotly, Matplotlib |

# | Dashboard | Streamlit |

# | Data Storage | CSV, Parquet |

# | Testing | Pytest |

# | Configuration | YAML |

# | Version Control | Git and GitHub |

# 

# \## System Architecture

# 

# ```text

# &#x20;            MARKET DATA + FINANCIAL NEWS

# &#x20;                         |

# &#x20;                   DATA INGESTION

# &#x20;                         |

# &#x20;                   DATA CLEANING

# &#x20;                         |

# &#x20;                 FEATURE ENGINEERING

# &#x20;                         |

# &#x20;         +---------------+---------------+

# &#x20;         |               |               |

# &#x20;     CLASSICAL ML    NEURAL NETWORK   SENTIMENT

# &#x20;         |               |               |

# &#x20;         +---------------+---------------+

# &#x20;                         |

# &#x20;                  MODEL EVALUATION

# &#x20;                         |

# &#x20;                PORTFOLIO OPTIMIZATION

# &#x20;                         |

# &#x20;                 BACKTESTING \& RISK

# &#x20;                         |

# &#x20;                RECOMMENDATION ENGINE

# &#x20;                         |

# &#x20;                  STREAMLIT DASHBOARD

# ```

# 

# \## Experimental Results

# 

# \### Classical Machine Learning

# 

# The Random Forest model was selected using chronological validation.

# 

# | Metric | Random Forest | Zero-Return Baseline |

# |---|---:|---:|

# | MAE | 0.014835 | 0.014937 |

# | RMSE | 0.021816 | 0.022037 |

# | R² | 0.017860 | -0.002074 |

# | Directional Accuracy | 52.996% | Not evaluated |

# 

# The Random Forest showed modest improvement over the zero-return baseline.

# 

# A Diebold–Mariano test did not establish statistically significant superiority at the conventional 5% level.

# 

# \### Neural-Network Experiment

# 

# A feed-forward MLP and five-seed ensemble were evaluated.

# 

# The ensemble improved over a single MLP run but did not outperform the Random Forest or zero-return baseline in the common held-out test comparison.

# 

# LSTM, GRU, BiLSTM and Transformer models were not completed in the final evaluated workflow.

# 

# \### Sentiment Analysis

# 

# VADER was used to generate ticker-level sentiment indicators.

# 

# The preliminary sentiment experiment recorded:

# 

# \- 72 test rows.

# \- 6 test sessions.

# \- Approximately 0.305% MAE improvement.

# \- Approximately 1.39 percentage-point directional-accuracy improvement.

# 

# The sample is too small to establish robust predictive benefits from sentiment.

# 

# \### Portfolio Optimization

# 

# | Metric | Optimized Portfolio | Equal Weight | S\&P 500 |

# |---|---:|---:|---:|

# | Cumulative Return | 43.19% | 39.23% | 19.28% |

# | CAGR | 22.27% | 20.36% | 10.38% |

# | Annualized Volatility | 16.92% | 19.86% | 17.55% |

# | Sharpe Ratio | 1.036 | 0.830 | 0.422 |

# | Maximum Drawdown | -18.36% | -19.89% | -17.14% |

# 

# These are historical backtest results and do not represent live investment performance.

# 

# \## Interactive Dashboard

# 

# The deployed Streamlit application provides seven main sections:

# 

# 1\. Overview

# 2\. Price \& Prediction

# 3\. Model Comparison

# 4\. Portfolio Analytics

# 5\. Risk

# 6\. Sentiment

# 7\. Recommendations

# 

# Additional functionality includes ticker selection, historical analysis controls, what-if signal weights, position-cap controls, a risk-free-rate slider and downloadable CSV outputs.

# 

# The dashboard loads saved research artifacts instead of retraining models during normal startup.

# 

# \*\*Live application:\*\* https://stock-ai-system-ananya.streamlit.app

# 

# \## Project Structure

# 

# ```text

# stock-ai-system/

# │

# ├── config.yaml

# ├── requirements.txt

# ├── requirements-lock.txt

# ├── README.md

# │

# ├── data/

# │   ├── raw/

# │   ├── processed/

# │   └── quarantine/

# │

# ├── src/

# │   ├── ingest.py

# │   ├── clean.py

# │   ├── features.py

# │   ├── models\_ml.py

# │   ├── models\_neural.py

# │   ├── sentiment.py

# │   ├── portfolio.py

# │   ├── recommend.py

# │   ├── finmath.py

# │   ├── ml\_walk\_forward.py

# │   └── ml\_statistical\_tests.py

# │

# ├── dashboard/

# │   └── app.py

# │

# ├── models/

# │

# ├── notebooks/

# │

# ├── reports/

# │   ├── ml/

# │   ├── neural/

# │   ├── sentiment/

# │   ├── portfolio/

# │   ├── recommendations/

# │   └── final\_research\_report.md

# │

# └── tests/

# ```

# 

# \## Local Setup

# 

# \### 1. Clone the repository

# 

# ```bash

# git clone https://github.com/Anya299/stock-ai-system.git

# cd stock-ai-system

# ```

# 

# \### 2. Create a virtual environment

# 

# ```bash

# python -m venv .venv

# ```

# 

# \### 3. Activate the environment

# 

# \*\*Windows PowerShell:\*\*

# 

# ```powershell

# .\\.venv\\Scripts\\Activate.ps1

# ```

# 

# \### 4. Install dependencies

# 

# ```bash

# python -m pip install -r requirements.txt

# ```

# 

# \### 5. Launch the dashboard

# 

# ```bash

# streamlit run dashboard/app.py

# ```

# 

# The commands above describe the intended local setup. A fresh-clone installation and full reproduction of every research experiment must be verified separately.

# 

# \## Testing

# 

# Run the automated test suite:

# 

# ```bash

# python -m pytest -q

# ```

# 

# Latest recorded local result:

# 

# ```text

# 75 passed, 2 warnings

# ```

# 

# The two warnings originated from a third-party VADER dependency.

# 

# \## Research Limitations

# 

# \- Predictive improvement over the zero-return baseline is modest.

# \- Statistical superiority was not established by the static Diebold–Mariano test.

# \- The MLP ensemble did not outperform the classical baseline.

# \- Sentiment evaluation used a limited test sample.

# \- FinBERT was not evaluated.

# \- LSTM, GRU, BiLSTM and Transformer experiments were not completed.

# \- Feature importance does not establish causality.

# \- Historical portfolio results do not guarantee future performance.

# \- Transaction costs, turnover, taxes and liquidity require further evaluation.

# 

# \## Future Work

# 

# \- Evaluate FinBERT for financial-news sentiment.

# \- Experiment with LSTM and GRU architectures.

# \- Investigate Transformer-based forecasting.

# \- Extend walk-forward testing across additional periods.

# \- Incorporate transaction costs and slippage.

# \- Improve portfolio constraints and risk monitoring.

# \- Add SHAP-based explainability.

# \- Strengthen automated CI and clean-environment reproducibility.

# 

# \## Responsible Use

# 

# This project is intended for educational, research and analytical purposes.

# 

# Predictions, recommendations and historical backtest results should not be interpreted as personalized financial advice or guarantees of future returns. Investment decisions involve risk and require independent evaluation.

# 

# \## Author

# 

# \*\*Ananya S\*\*

# 

# Artificial Intelligence \& Data Science Engineering Student

# 

# Interested in AI engineering, financial machine learning, intelligent systems and applied research.

# 

# \---

# 

# \*Built as an engineering research project integrating machine learning, financial analytics and interactive software development.\*

