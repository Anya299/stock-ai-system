\# AI-Based Stock Market Prediction and Portfolio Optimization System



\*\*Final Research Report\*\*  

\*\*Author:\*\* Ananya S  

\*\*Repository:\*\* Anya299/stock-ai-system  

\*\*Deployment:\*\* https://stock-ai-system-ananya.streamlit.app  

\*\*Technology:\*\* Python, Machine Learning, Deep Learning, NLP, Portfolio Optimization and Streamlit



\---



\## Abstract



This project presents an integrated system for stock-market analysis, short-horizon return prediction, sentiment analysis, portfolio optimization and interactive investment decision support.



The system combines historical financial data, engineered market features, classical machine-learning models, a feed-forward neural network, financial-news sentiment indicators and Modern Portfolio Theory-based portfolio construction.



A Random Forest model was selected using chronological validation. On the static held-out test set, it achieved a mean absolute error (MAE) of 0.01483 and directional accuracy of approximately 53%. Its performance was marginally better than the zero-return baseline, although statistical testing did not establish significant superiority.



A five-seed neural-network experiment showed that the ensemble improved on a single neural-network run but did not outperform the Random Forest baseline on the common test sample. Sentiment-enhanced experiments showed a small preliminary improvement, but the evaluation covered only 72 rows across six sessions.



The portfolio module implemented maximum-Sharpe optimization and historical backtesting. The saved optimized portfolio produced a cumulative return of approximately 43.19% and a Sharpe ratio of 1.04 over the evaluated period.



The final system integrates these research components into a Streamlit dashboard with interactive analysis, portfolio-risk views, model comparisons, sentiment indicators, recommendation outputs and downloadable reports.



\*\*Keywords:\*\* Stock Market Prediction, Random Forest, Neural Networks, Sentiment Analysis, Portfolio Optimization, Modern Portfolio Theory, Financial Machine Learning.



\---



\## 1. Introduction



Financial markets are influenced by historical price movements, market volatility, economic conditions, corporate announcements and investor sentiment. Analysing these factors together can support more informed investment research.



The objective of this project is to develop an integrated research and decision-support system that combines predictive modelling with portfolio analytics.



The project is not intended to guarantee returns or replace professional investment judgement. Its purpose is to evaluate modelling approaches, demonstrate a reproducible analytical workflow and present historical research outputs through an accessible dashboard.



\### 1.1 Problem Statement



Investors and researchers often use separate tools for price analysis, return prediction, news sentiment and portfolio construction. This fragmentation makes it difficult to compare model outputs and evaluate portfolio-level implications in one environment.



The project addresses this problem by integrating:



\- Historical market-data ingestion and preprocessing.

\- Financial feature engineering.

\- Short-horizon return prediction.

\- Classical machine-learning evaluation.

\- Neural-network experimentation.

\- Financial-news sentiment analysis.

\- Portfolio optimization and historical backtesting.

\- Interactive visualization and recommendation outputs.



\### 1.2 Objectives



1\. Build a structured financial-data processing pipeline.

2\. Generate market indicators and predictive features.

3\. Evaluate machine-learning models using chronological data splits.

4\. Experiment with a feed-forward neural network and multiple random seeds.

5\. Incorporate financial-news sentiment indicators.

6\. Construct and evaluate optimized and equal-weight portfolios.

7\. Develop an interactive Streamlit dashboard.

8\. Document experimental results, limitations and reproducibility requirements.



\---



\## 2. System Architecture



The system follows a modular architecture that separates data processing, modelling, portfolio construction and presentation.



\### 2.1 Architecture Overview



```text

&#x20;             FINANCIAL DATA SOURCES

&#x20;                      |

&#x20;         +------------+------------+

&#x20;         |                         |

&#x20;    Market Prices              Financial News

&#x20;         |                         |

&#x20;         +------------+------------+

&#x20;                      |

&#x20;              DATA INGESTION

&#x20;                      |

&#x20;             DATA CLEANING

&#x20;                      |

&#x20;            FEATURE ENGINEERING

&#x20;                      |

&#x20;         +------------+------------+

&#x20;         |            |            |

&#x20;     Market ML     Neural ML    Sentiment

&#x20;         |            |            |

&#x20;         +------------+------------+

&#x20;                      |

&#x20;             MODEL EVALUATION

&#x20;                      |

&#x20;            PORTFOLIO OPTIMIZATION

&#x20;                      |

&#x20;            BACKTESTING \& RISK

&#x20;                      |

&#x20;            RECOMMENDATION OUTPUTS

&#x20;                      |

&#x20;             STREAMLIT DASHBOARD

&#x20;                      |

&#x20;         Interactive Analysis and Reports

```



\### 2.2 Main Components



| Component | Responsibility |

|---|---|

| Data ingestion | Collect historical market and financial-news data |

| Data cleaning | Handle missing values, duplicates and invalid observations |

| Feature engineering | Construct technical and statistical features |

| Classical ML | Train and evaluate conventional prediction models |

| Neural network | Evaluate feed-forward neural-network performance |

| Sentiment analysis | Convert news text into sentiment indicators |

| Portfolio optimization | Generate optimized portfolio weights |

| Backtesting | Evaluate historical portfolio performance |

| Recommendation engine | Produce model-driven analytical outputs |

| Dashboard | Present results through interactive visualizations |



The implementation uses modular Python source files and stores generated datasets, models and reports separately.



\---



\## 3. Data Collection and Preprocessing



\### 3.1 Data Collection



The project uses historical financial-market observations for a twelve-stock universe:



AAPL, AMZN, CAT, GOOGL, JNJ, JPM, META, MSFT, NVDA, TSLA, WMT and XOM.



Historical market data is processed into a structured panel suitable for time-series modelling.



Financial-news records are separately processed for sentiment analysis and mapped to relevant ticker symbols where possible.



\### 3.2 Data Quality



The data-quality report records the following results:



\- Duplicate identifiers removed: 0.

\- Missing ticker values in news records: 100.

\- Missing price values in the accepted cleaned price panel: 0.

\- Duplicate output rows in the accepted price panel: 0.

\- Invalid OHLC rows in the accepted panel: 0.

\- Unresolved long price gaps: 0.

\- Expected calendar coverage: PASS.



Missing ticker values in market-wide news records are not automatically treated as missing stock prices.



These results establish that the reported price-panel cleaning checks passed. They do not independently establish complete macroeconomic release-date verification or full corporate-earnings event coverage.



\### 3.3 Chronological Splitting



The classical machine-learning experiment used chronological training, validation and test partitions:



| Partition | Observations |

|---|---:|

| Training | 23,496 |

| Validation | 5,028 |

| Test | 5,040 |

| Total | 33,564 |



The feature-panel report separately records 33,588 observations before the final modelling partition. Differences in row counts reflect modelling eligibility and label construction.



The final reported modelling period extends from 16 October 2015 to 3 December 2026.



Chronological splitting is used to reduce the risk of future information entering model training. Training labels crossing the validation boundary were purged in the reported classical ML workflow.



\---



\## 4. Feature Engineering and Prediction Target



The feature-engineering stage transforms raw financial observations into model-ready inputs.



The system uses market-derived information such as historical returns, price movements, volatility-related indicators and other engineered financial features.



The classical ML feature panel contains 26 features.



\### 4.1 Prediction Objective



The principal classical ML task is next-observed-session stock log-return prediction.



The model output is a predicted return, not a guaranteed future stock price.



A return-prediction task is particularly challenging because financial returns are noisy, frequently close to zero and affected by changing market regimes.



\### 4.2 Feature Integrity



Feature construction and chronological evaluation are important to prevent information leakage.



A valid evaluation requires that:



\- Future observations are not used to construct historical features.

\- Training and validation periods remain chronologically separated.

\- Labels crossing split boundaries are handled appropriately.

\- Test observations are not used for model selection.

\- Portfolio assumptions are distinguished from observed historical outcomes.



\---



\## 5. Classical Machine-Learning Experiments



\### 5.1 Models Considered



The classical modelling workflow implemented:



\- Linear Regression.

\- Ridge Regression.

\- Lasso Regression.

\- Random Forest.

\- Support Vector Regression.

\- XGBoost.



Random Forest was selected using validation MAE.



SVR and XGBoost were deferred from the final held-out comparison because of execution-time constraints. Their implementation should not be interpreted as a completed final test evaluation.



\### 5.2 Held-Out Test Results



| Model | MAE | RMSE | R² | Directional Accuracy |

|---|---:|---:|---:|---:|

| Random Forest | 0.014835 | 0.021816 | 0.017860 | 52.996% |

| Zero-Return Baseline | 0.014937 | 0.022037 | -0.002074 | Not evaluated |



The Random Forest achieved a slightly lower MAE and RMSE than the zero-return baseline.



Its R² was positive but small, indicating limited explanatory power.



The directional accuracy was approximately 53%, which is only a modest improvement over chance-level directional classification.



MAPE is not a suitable primary metric for returns that can be close to zero. The reported MAPE should therefore be interpreted cautiously.



\### 5.3 Walk-Forward Evaluation



An expanding-window walk-forward experiment was conducted across seven quarterly evaluation periods.



| Metric | Random Forest | Zero-Return Baseline |

|---|---:|---:|

| MAE | 0.014789 | 0.014937 |

| RMSE | 0.021751 | 0.022037 |

| R² | 0.023744 | -0.002074 |

| Directional Accuracy | 53.15% | — |



The walk-forward Random Forest showed an MAE improvement of approximately 0.99% over the baseline.



This is a secondary robustness analysis on the same historical test period, not an independent external test dataset.



\### 5.4 Statistical Significance



A Diebold–Mariano comparison was conducted on the static Random Forest predictions.



| Statistic | Result |

|---|---:|

| Evaluation dates | 420 |

| HAC lag | 5 |

| Test statistic | 1.239816 |

| Two-sided p-value | 0.215737 |

| One-sided p-value | 0.107869 |



The two-sided p-value exceeds the conventional 0.05 threshold. Therefore, the experiment does not establish statistically significant predictive superiority over the baseline.



\### 5.5 Feature Importance



Permutation importance was calculated using validation data, negative MAE scoring and three repeats.



The results provide a global view of how feature permutation affects model performance.



Correlated features may share or mask importance. Feature importance should not be interpreted as proof of causation.



\---



\## 6. Neural-Network Experiment



\### 6.1 Model



A feed-forward multilayer perceptron (MLP) was implemented to evaluate whether a neural-network approach could improve short-horizon return prediction.



The workflow included:



\- Sequence-window preparation.

\- Neural-network training using Adam.

\- Validation-based early stopping.

\- Restoration of the best validation checkpoint.

\- Multiple random-seed experiments.

\- Five-seed prediction ensembling.

\- Common held-out test comparison.



\### 6.2 Training Behaviour



The best training MAE was approximately 0.01336.



The final training MAE was approximately 0.01116, while the final validation MAE was approximately 0.01669.



Validation performance deteriorated after the second epoch, and early stopping restored the best validation checkpoint.



This behaviour indicates that overfitting was a relevant concern.



\### 6.3 Common Test Comparison



The following comparison uses 4,332 common test observations.



| Model | MAE | RMSE | R² | Directional Accuracy |

|---|---:|---:|---:|---:|

| Random Forest | 0.014565 | 0.021032 | 0.001705 | 52.15% |

| Feed-Forward MLP | 0.016254 | 0.022796 | -0.172747 | 51.11% |

| Five-Seed MLP Ensemble | 0.015080 | 0.021648 | -0.057582 | 50.46% |

| Zero-Return Baseline | 0.014568 | 0.021061 | -0.001021 | 47.76% |



The five-seed ensemble improved on the single MLP in MAE and RMSE, but it did not outperform the Random Forest or zero-return baseline in MAE.



The neural-network experiment therefore demonstrates an implemented deep-learning workflow, but not a superior predictive model.



\### 6.4 Scope and Limitations



The completed neural experiment is an MLP.



LSTM, GRU, BiLSTM and Transformer architectures were not completed in the final evaluated workflow. They should not be represented as implemented final models.



\---



\## 7. Financial-News Sentiment Analysis



\### 7.1 Objective



The sentiment module explores whether financial-news sentiment indicators provide additional information beyond market-derived features.



The implementation uses VADER-based sentiment scoring.



FinBERT was not run because the required model libraries and weights were unavailable in the execution environment.



\### 7.2 News Processing



The sentiment workflow recorded:



| Processing Stage | Records |

|---|---:|

| News rows after deduplication | 2,540 |

| Successfully mapped records | 1,831 |

| Unmapped records | 709 |



The system generated ticker-level sentiment indicators, including:



\- Daily sentiment.

\- Three-day sentiment momentum.

\- News-volume spike.

\- News count.

\- Positive-news share.

\- Negative-news share.



The market-mood summary contained one session, so it should not be treated as a robust market-wide time series.



\### 7.3 Timestamp Mapping



The implemented timestamp rule maps news published before 16:00 Eastern Time to the same trading session.



News published at or after 16:00 Eastern Time is mapped to the next available session. Weekend and holiday records are mapped to the next available trading session.



\### 7.4 Preliminary Sentiment Experiment



| Metric | Without Sentiment | With Sentiment |

|---|---:|---:|

| MAE | 0.017318 | 0.017265 |

| Directional Accuracy | 44.44% | 45.83% |



The experiment recorded:



\- 72 test rows.

\- 6 test sessions.

\- MAE improvement of approximately 0.305%.

\- Directional-accuracy increase of approximately 1.39 percentage points.



These results are preliminary because the evaluation sample is small. They do not establish that sentiment consistently improves predictions across the full stock universe or across different market regimes.



\---



\## 8. Portfolio Optimization and Backtesting



\### 8.1 Objective



The portfolio module applies Modern Portfolio Theory concepts to construct and evaluate portfolios.



The system compares an optimized portfolio against an equal-weight portfolio and an S\&P 500 buy-and-hold benchmark.



The optimization workflow uses historical return and risk estimates to derive portfolio weights.



\### 8.2 Historical Performance



The saved portfolio metrics report 450 observations.



| Metric | Optimized Portfolio | Equal Weight | S\&P 500 |

|---|---:|---:|---:|

| Cumulative Return | 43.19% | 39.23% | 19.28% |

| CAGR | 22.27% | 20.36% | 10.38% |

| Annualized Volatility | 16.92% | 19.86% | 17.55% |

| Sharpe Ratio | 1.036 | 0.830 | 0.422 |

| Sortino Ratio | 1.606 | 1.247 | 0.610 |

| Beta | 0.695 | 1.069 | 1.000 |

| Maximum Drawdown | -18.36% | -19.89% | -17.14% |



\### 8.3 Interpretation



The saved optimized portfolio achieved higher historical cumulative return and Sharpe ratio than the equal-weight and S\&P 500 portfolios.



It also showed lower annualized volatility than the equal-weight portfolio.



However, its maximum drawdown was larger than that of the S\&P 500 benchmark. Higher historical return does not imply lower risk under every measure.



These are historical backtest results. They do not represent live investment performance or a guarantee of future returns.



Transaction costs, turnover, liquidity, taxes and the sensitivity of optimization to estimation periods remain important considerations when interpreting the results.



\### 8.4 Risk and Robustness



The project includes additional portfolio-analysis outputs such as:



\- Efficient frontier.

\- Equity curve.

\- Portfolio comparison.

\- Advanced strategy comparison.

\- Lookback robustness.

\- Monte Carlo portfolio simulations.

\- Regime performance.

\- Sector exposure.



These outputs support deeper examination of portfolio behaviour beyond a single return figure.



\---



\## 9. Recommendation Engine



The recommendation component generates analytical outputs based on the system's available prediction and portfolio information.



The project stores recommendation and rebalancing outputs as CSV artifacts.



These outputs are intended for research and decision support. They should not be treated as personalized financial advice or guaranteed BUY, HOLD or SELL instructions.



A production investment system would require additional controls, including live-data validation, execution-cost modelling, liquidity checks, portfolio suitability constraints and human approval.



\---



\## 10. Interactive Dashboard and Deployment



\### 10.1 Dashboard



The Streamlit application presents the system's research outputs through seven major panels:



1\. Overview.

2\. Price and Prediction.

3\. Model Comparison.

4\. Portfolio Analytics.

5\. Risk.

6\. Sentiment.

7\. Recommendations.



\### 10.2 Interactive Features



The deployed dashboard includes:



\- Ticker selection.

\- Historical analysis controls.

\- One-day prediction display.

\- Model-comparison visualizations.

\- Portfolio analytics and risk indicators.

\- Sentiment summaries.

\- Recommendation tables.

\- What-if signal-weight controls.

\- Position-cap controls.

\- Risk-free-rate control.

\- CSV downloads for recommendation and rebalancing outputs.



The dashboard loads saved research artifacts and does not retrain the models during normal application startup.



\### 10.3 Explainability



The dashboard presents Random Forest feature importance and permutation-importance results.



These are global feature-importance methods. They do not establish causal relationships or provide individual-prediction explanations such as SHAP values.



The feed-forward MLP does not contain attention layers; therefore, attention maps are not part of this implementation.



\### 10.4 Deployment



The application is deployed through Streamlit Community Cloud.



\*\*Live application:\*\*  

https://stock-ai-system-ananya.streamlit.app



The deployment provides an accessible interface for reviewing the saved research results.



\---



\## 11. Testing and Software Quality



The project includes automated tests for data cleaning, edge cases, feature engineering, financial mathematics, quality reporting, sentiment processing and validation.



The local test suite completed with:



\*\*75 passed, 2 warnings in 16.03 seconds.\*\*



The two warnings originated from a third-party VADER dependency using a deprecated Python file-opening interface.



The local dependency environment also passed:



\- `pip check`: No broken requirements found.

\- Lockfile comparison: 89 entries, no duplicate normalized package names and no detected version mismatches against the installed environment.



These checks establish local test and dependency consistency. They do not by themselves prove a fresh-clone installation or a clean-machine reproduction.



\---



\## 12. Limitations



The project has several important limitations.



1\. \*\*Limited predictive improvement:\*\* Random Forest improvements over the zero-return baseline are small.

2\. \*\*Statistical uncertainty:\*\* The static Diebold–Mariano test did not establish significant superiority.

3\. \*\*Neural-network performance:\*\* The MLP and five-seed ensemble did not outperform the Random Forest and zero-return baseline on the common test set.

4\. \*\*Incomplete architecture comparison:\*\* LSTM, GRU, BiLSTM and Transformer experiments were not completed.

5\. \*\*Sentiment sample size:\*\* The sentiment impact experiment covered only 72 rows across six sessions.

6\. \*\*Sentiment model:\*\* VADER was used; FinBERT was not evaluated.

7\. \*\*Feature importance:\*\* Global feature importance is not causal explanation.

8\. \*\*Backtest assumptions:\*\* Historical portfolio metrics may be sensitive to estimation windows, transaction costs, turnover and market regimes.

9\. \*\*Live prediction uncertainty:\*\* Historical performance does not guarantee future predictive accuracy or investment returns.

10\. \*\*Reproducibility:\*\* A fresh-clone test and automated CI workflow remain separate release-readiness tasks until completed.



\---



\## 13. Future Work



Future development can focus on:



\- FinBERT-based financial-news sentiment evaluation.

\- LSTM and GRU time-series architectures.

\- Transformer-based financial forecasting.

\- Larger and more diverse market universes.

\- More extensive walk-forward and regime-based evaluation.

\- Transaction-cost and slippage-aware backtesting.

\- Portfolio constraints based on liquidity and sector exposure.

\- SHAP-based local and global explainability.

\- Improved data-source monitoring and automated quality checks.

\- Automated CI and clean-environment reproducibility.

\- Paper-trading evaluation before any live deployment.



\---



\## 14. Conclusion



The project successfully integrates financial-data processing, machine-learning experiments, neural-network evaluation, news sentiment analysis, portfolio optimization and an interactive dashboard into a single research system.



The Random Forest model demonstrated modest improvement over a zero-return baseline, while statistical testing did not establish significant superiority. The MLP ensemble improved over a single MLP run but did not outperform the classical baseline on the common test sample. Sentiment analysis produced a small preliminary improvement on a limited evaluation sample.



The portfolio experiment showed stronger historical cumulative return and Sharpe ratio for the optimized portfolio compared with the selected benchmarks, while also highlighting the importance of drawdown and other risk measures.



The main contribution is the integration of multiple financial-analysis components into a modular and interactive research platform, together with explicit evaluation of model performance and limitations.



The results demonstrate a complete engineering implementation and provide a foundation for further research into reliable financial machine learning and portfolio decision support.



\---



\## Appendix A: Principal Research Artifacts



| Research Area | Principal Artifact |

|---|---|

| Data quality | `reports/data\_quality\_20261205T145030Z.md` |

| Classical ML results | `reports/ml/test\_leaderboard.csv` |

| Classical ML report | `reports/ml/phase6\_final\_report.md` |

| Walk-forward evaluation | `reports/ml/walk\_forward\_summary.json` |

| Statistical comparison | `reports/ml/diebold\_mariano\_results.json` |

| Neural-network comparison | `reports/neural/final\_common\_test\_comparison.csv` |

| Neural-network report | `reports/neural/phase7\_final\_report.md` |

| Sentiment evaluation | `reports/sentiment/sentiment\_impact\_table.csv` |

| Sentiment summary | `reports/sentiment/phase8\_sentiment\_summary.json` |

| Portfolio metrics | `reports/portfolio/portfolio\_metrics.csv` |

| Efficient frontier | `reports/portfolio/efficient\_frontier.png` |

| Equity curve | `reports/portfolio/equity\_curve.png` |

| Recommendations | `reports/recommendations/latest\_recommendations.csv` |



\## Appendix B: Reproducibility Notes



The project uses a local Python virtual environment and a dependency lockfile.



The local automated test suite passed with 75 tests. Dependency consistency was checked against the installed environment.



A clean-machine installation and fresh-clone execution should be completed before claiming full independent reproducibility.



\## Appendix C: Research Integrity



All reported results are historical experimental outputs from the project artifacts.



Implemented, evaluated and planned components are distinguished throughout this report. Models that were not evaluated in the final comparison are not presented as validated results.



No claim is made that the system guarantees profits, predicts markets with certainty or replaces professional investment judgement.

