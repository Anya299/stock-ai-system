from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SNAPSHOT = ROOT / "data" / "processed" / "20261205T145030Z"

st.set_page_config(
    page_title="StockAI | Quant Research",
    page_icon="◈",
    layout="wide",
)

st.markdown("""
<style>
.stApp {background:#0b0e13;color:#e8edf5}
[data-testid="stSidebar"] {background:#10151d}
[data-testid="stMetric"] {
    background:#121923;border:1px solid #273242;
    padding:15px;border-radius:12px
}
h1,h2,h3 {color:#f3f6fb}
.notice {
    background:#171e28;border:1px solid #344154;
    border-left:3px solid #c5a66d;padding:13px;
    border-radius:8px;color:#d0d8e2
}
</style>
""", unsafe_allow_html=True)

CHART_STYLE = dict(
    paper_bgcolor="#111720",
    plot_bgcolor="#111720",
    font=dict(color="#dce4ee"),
    margin=dict(l=20, r=20, t=45, b=20),
    height=370,
)

def chart(fig, height=370):
    style = CHART_STYLE.copy()
    style["height"] = height
    fig.update_layout(**style)
    return fig

@st.cache_data
def csv_file(name):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

@st.cache_data
def parquet_file(path):
    p = ROOT / path
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()

@st.cache_data
def json_file(path):
    p = ROOT / path
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def pct(x):
    try:
        return f"{float(x):.2%}"
    except (ValueError, TypeError):
        return "—"

def metric_value(x, digits=3):
    try:
        return f"{float(x):.{digits}f}"
    except (ValueError, TypeError):
        return "—"

# Load saved artifacts. No model training occurs in this app.
ml = json_file("reports/ml/ml_run_summary.json")
phase9 = json_file("reports/portfolio/phase9_summary.json")
phase10 = json_file("reports/recommendations/phase10_summary.json")
mlp = json_file("reports/neural/mlp_summary.json")

prices = parquet_file(
    "data/processed/20261205T145030Z/clean_prices.parquet"
)
predictions = parquet_file(
    "reports/ml/walk_forward_predictions.parquet"
)
sentiment = parquet_file(
    "data/processed/20261205T145030Z/sentiment/daily_ticker_sentiment.parquet"
)

validation = csv_file("ml/validation_leaderboard.csv")
test = csv_file("ml/test_leaderboard.csv")
walk_leaderboard = csv_file("ml/walk_forward_leaderboard.csv")
importance = csv_file("ml/randomforest_feature_importance.csv")
permutation = csv_file("ml/permutation_importance.csv")

frontier = csv_file("portfolio/efficient_frontier.csv")
equity = csv_file("portfolio/equity_curve.csv")
daily_returns = csv_file("portfolio/backtest_daily_returns.csv")
portfolio_metrics = csv_file("portfolio/portfolio_metrics.csv")
weights = csv_file("portfolio/optimized_weights.csv")

recommendations = csv_file("recommendations/latest_recommendations.csv")
rebalancing = csv_file("recommendations/rebalancing_plan.csv")
recommendation_backtest = csv_file("recommendations/test_daily_backtest.csv")

# Normalize dates.
for df, cols in [
    (prices, ["Date"]),
    (predictions, ["Date", "target_date"]),
    (sentiment, ["session_date"]),
    (equity, ["Date"]),
    (daily_returns, ["Date"]),
    (recommendations, ["Date", "target_date"]),
    (recommendation_backtest, ["target_date"]),
]:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

st.sidebar.title("◈ StockAI")
st.sidebar.caption("Quantitative Research Dashboard")

tickers = (
    sorted(prices["Ticker"].dropna().unique())
    if not prices.empty else ["AAPL"]
)
ticker = st.sidebar.selectbox("Select equity", tickers)

window = st.sidebar.selectbox(
    "Historical window",
    ["3 months", "1 year", "3 years", "5 years", "All history"],
    index=2,
)
days = {
    "3 months": 92,
    "1 year": 365,
    "3 years": 1095,
    "5 years": 1825,
    "All history": 100000,
}[window]

risk_free_rate_pct = st.sidebar.slider(
    "Annual risk-free rate",
    min_value=0.0,
    max_value=10.0,
    value=4.0,
    step=0.25,
    format="%.2f%%",
)
risk_free_rate = risk_free_rate_pct / 100.0

st.sidebar.markdown("---")
st.sidebar.caption("Saved data snapshot: 04 Dec 2026")
st.sidebar.caption("Forecast horizon: one trading day")

st.markdown("### STOCKAI / QUANTITATIVE RESEARCH")
st.title("Market Intelligence Dashboard")

st.markdown("""
<div class="notice">
<b>Educational research prototype — not investment advice.</b>
Forecasts, sentiment scores, portfolio weights and historical simulations
do not guarantee future performance. This dashboard does not provide
personalized investment advice or execute trades.
</div>
""", unsafe_allow_html=True)

tabs = st.tabs([
    "Overview",
    "Price & Forecast",
    "Model Lab",
    "Portfolio",
    "Risk",
    "Sentiment",
    "Recommendations",
])

# =========================================================
# 1. OVERVIEW
# =========================================================
with tabs[0]:
    st.header("Market overview")

    test_metrics = ml.get("test_metrics", {})
    optimized = portfolio_metrics[
        portfolio_metrics["strategy"] == "optimized_maximum_sharpe"
    ] if not portfolio_metrics.empty else pd.DataFrame()

    cols = st.columns(4)
    cols[0].metric("Equities", len(tickers))
    cols[1].metric("Selected model", ml.get("selected_model", "—"))
    cols[2].metric(
        "Test directional accuracy",
        pct(test_metrics.get("Directional_accuracy"))
    )
    cols[3].metric(
        "Portfolio Sharpe",
        metric_value(
            optimized.iloc[0]["sharpe_ratio"], 2
        ) if not optimized.empty else "—"
    )

    left, right = st.columns([1.5, 1])

    with left:
        st.subheader("Out-of-sample portfolio growth")
        if not equity.empty:
            fig = go.Figure()
            for col, label in [
                ("maximum_sharpe", "Optimized"),
                ("equal_weight", "Equal weight"),
                ("sp500_buy_hold", "S&P 500"),
            ]:
                if col in equity:
                    fig.add_trace(go.Scatter(
                        x=equity["Date"],
                        y=equity[col],
                        name=label,
                        mode="lines",
                    ))
            st.plotly_chart(chart(fig), width="stretch")
        else:
            st.warning("Portfolio equity data unavailable.")

    with right:
        st.subheader("Latest signal distribution")
        if not recommendations.empty:
            counts = (
                recommendations["signal"]
                .value_counts()
                .reindex(["BUY", "HOLD", "SELL"], fill_value=0)
                .rename_axis("Signal")
                .reset_index(name="Count")
            )
            fig = px.pie(
                counts, names="Signal", values="Count", hole=0.65
            )
            st.plotly_chart(chart(fig), width="stretch")
            st.caption(
                "Recommendation target: "
                + str(recommendations["target_date"].max())
            )
        else:
            st.info("Recommendation data unavailable.")

    st.subheader("Dataset summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training observations", f"{ml.get('train_rows', 0):,}")
    c2.metric("Validation observations", f"{ml.get('validation_rows', 0):,}")
    c3.metric("Test observations", f"{ml.get('test_rows', 0):,}")

# =========================================================
# 2. PRICE & FORECAST
# =========================================================
with tabs[1]:
    st.header(f"{ticker} — price and prediction")

    if prices.empty:
        st.warning("Historical prices unavailable.")
    else:
        p = prices[prices["Ticker"] == ticker].copy()
        p = p.sort_values("Date")
        p = p[p["Date"] >= p["Date"].max() - pd.Timedelta(days=days)]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=p["Date"],
            y=p["Adj Close"],
            mode="lines",
            name="Adjusted close",
            line=dict(width=2),
        ))
        fig.update_yaxes(title="Adjusted price")
        st.plotly_chart(chart(fig, 420), width="stretch")

    if not predictions.empty:
        pred = predictions[
            predictions["Ticker"] == ticker
        ].copy()

        prediction_col = (
            "walk_forward_prediction"
            if "walk_forward_prediction" in pred.columns
            else "prediction"
        )

        pred = pred.dropna(subset=[prediction_col])

        if not pred.empty:
            st.subheader("Walk-forward return predictions")

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=pred["Date"],
                y=pred[prediction_col] * 100,
                name="Predicted return",
                mode="lines",
            ))
            fig.add_trace(go.Scatter(
                x=pred["Date"],
                y=pred["target"] * 100,
                name="Realized return",
                mode="lines",
                opacity=0.55,
            ))
            fig.add_hline(y=0, line_dash="dash")
            fig.update_yaxes(title="Next-day log return (%)")
            st.plotly_chart(chart(fig), width="stretch")

    st.info(
        "The model predicts next-session log returns, not direct price targets. "
        "A calibrated confidence interval was not saved, so no confidence band "
        "is fabricated."
    )

# =========================================================
# 3. MODEL LAB
# =========================================================
with tabs[2]:
    st.header("Model comparison")

    st.subheader("Validation leaderboard")
    if not validation.empty:
        st.dataframe(validation, width="stretch", hide_index=True)

        fig = px.bar(
            validation,
            x="Model",
            y=["MAE", "RMSE"],
            barmode="group",
        )
        st.plotly_chart(chart(fig), width="stretch")
    else:
        st.warning("Validation leaderboard unavailable.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Final test leaderboard")
        if not test.empty:
            st.dataframe(test, width="stretch", hide_index=True)

    with c2:
        st.subheader("Walk-forward leaderboard")
        if not walk_leaderboard.empty:
            st.dataframe(
                walk_leaderboard,
                width="stretch",
                hide_index=True,
            )

    st.subheader("Separate MLP experiment")
    if mlp:
        m = mlp.get("test_metrics", {})
        c1, c2, c3 = st.columns(3)
        c1.metric("MLP test MAE", metric_value(m.get("MAE"), 5))
        c2.metric("MLP test RMSE", metric_value(m.get("RMSE"), 5))
        c3.metric("MLP observations", f"{m.get('Observations', 0):,}")
        st.caption(
            "This is a separate scikit-learn MLPRegressor experiment, "
            "not an LSTM, GRU or Transformer. Its evaluation sample differs "
            "from the primary Random Forest evaluation."
        )

    st.subheader("Random Forest explainability")
    c1, c2 = st.columns(2)

    with c1:
        if not importance.empty:
            imp = importance.copy()
            imp["feature"] = imp["feature"].str.replace(
                r"^(numeric__|categorical__)", "", regex=True
            )
            imp = imp.sort_values("importance").tail(15)
            fig = px.bar(
                imp,
                x="importance",
                y="feature",
                orientation="h",
                title="Saved feature importance",
            )
            st.plotly_chart(chart(fig, 450), width="stretch")

    with c2:
        if not permutation.empty:
            perm = permutation.sort_values(
                "importance_mean"
            ).tail(15)
            fig = go.Figure(go.Bar(
                x=perm["importance_mean"],
                y=perm["feature"],
                orientation="h",
                error_x=dict(
                    type="data",
                    array=perm["importance_std"],
                ),
            ))
            fig.update_layout(title="Permutation importance")
            st.plotly_chart(chart(fig, 450), width="stretch")

    st.caption(
        "SHAP is not installed. Saved feature importance and permutation "
        "importance are used instead. No attention weights are claimed."
    )

    st.subheader("Model explainability")

    explain_left, explain_right = st.columns(2)

    with explain_left:
        st.markdown("**Random Forest feature importance**")
        if not importance.empty and {"feature", "importance"}.issubset(importance.columns):
            fi = importance.sort_values("importance", ascending=True).tail(15)
            fig = px.bar(
                fi,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 15 model features",
            )
            st.plotly_chart(chart(fig), width="stretch")
        else:
            st.info("Random Forest feature-importance data is unavailable.")

    with explain_right:
        st.markdown("**Permutation importance**")
        if not permutation.empty and {
            "feature", "importance_mean"
        }.issubset(permutation.columns):
            pi = permutation.sort_values(
                "importance_mean", ascending=True
            ).tail(15)
            fig = px.bar(
                pi,
                x="importance_mean",
                y="feature",
                orientation="h",
                error_x="importance_std" if "importance_std" in pi.columns else None,
                title="Top 15 permutation features",
            )
            st.plotly_chart(chart(fig), width="stretch")
        else:
            st.info("Permutation-importance data is unavailable.")

    st.caption(
        "Random Forest importance describes model-level feature contribution. "
        "Permutation importance measures how model performance changes when "
        "a feature is shuffled. These are not causal explanations. SHAP values "
        "and attention maps are not generated by this project; the current "
        "Random Forest and MLP experiments do not use an attention layer."
    )

# =========================================================
# 4. PORTFOLIO
# =========================================================
with tabs[3]:
    st.header("Portfolio analytics")

    if not portfolio_metrics.empty:
        r = portfolio_metrics[
            portfolio_metrics["strategy"] == "optimized_maximum_sharpe"
        ]
        if not r.empty:
            r = r.iloc[0]
            c = st.columns(5)
            c[0].metric("Cumulative return", pct(r["cumulative_return"]))
            c[1].metric("CAGR", pct(r["CAGR"]))
            c[2].metric("Volatility", pct(r["annualized_volatility"]))
            c[3].metric("Sharpe", metric_value(r["sharpe_ratio"], 2))
            c[4].metric("Max drawdown", pct(r["maximum_drawdown"]))

    left, right = st.columns(2)

    with left:
        st.subheader("Efficient frontier")
        if not frontier.empty:
            fig = px.scatter(
                frontier,
                x="annualized_volatility",
                y="expected_annual_return",
                color="sharpe_ratio",
                color_continuous_scale="Viridis",
            )
            st.plotly_chart(chart(fig), width="stretch")

    with right:
        st.subheader("Maximum-Sharpe allocation")
        if not weights.empty:
            w = weights[
                weights["maximum_sharpe_weight"] > 0.00001
            ]
            fig = px.pie(
                w,
                names="Ticker",
                values="maximum_sharpe_weight",
                hole=0.45,
            )
            st.plotly_chart(chart(fig), width="stretch")

    st.subheader("Strategy comparison")
    if not portfolio_metrics.empty:
        st.dataframe(
            portfolio_metrics,
            width="stretch",
            hide_index=True,
        )

    st.caption(
        "Saved optimization assumptions: long-only portfolio, Ledoit-Wolf "
        "covariance, 30% maximum asset weight, monthly rebalancing and "
        "4% annual risk-free rate."
    )

    st.subheader("What-if position cap")

    if not weights.empty:
        scenario = weights[
            ["Ticker", "maximum_sharpe_weight"]
        ].copy()

        asset_count = len(scenario)
        minimum_feasible_cap = 1.0 / asset_count
        maximum_cap = max(0.50, minimum_feasible_cap)
        default_cap = min(max(0.30, minimum_feasible_cap), maximum_cap)

        cap = st.slider(
            "Illustrative maximum position weight",
            min_value=float(minimum_feasible_cap),
            max_value=float(maximum_cap),
            value=float(default_cap),
            step=0.01,
            format="%.2f",
        )

        base = (
            pd.to_numeric(
                scenario["maximum_sharpe_weight"], errors="coerce"
            ).fillna(0).clip(lower=0).to_numpy(dtype=float)
        )
        if base.sum() <= 0:
            base = np.full(asset_count, 1.0 / asset_count)
        else:
            base = base / base.sum()

        allocated = np.zeros(asset_count)
        active = np.ones(asset_count, dtype=bool)
        remaining = 1.0

        for _ in range(asset_count):
            active_indices = np.flatnonzero(active)
            if len(active_indices) == 0:
                break

            active_base = base[active_indices]
            if active_base.sum() <= 0:
                proposed = np.full(len(active_indices), remaining / len(active_indices))
            else:
                proposed = remaining * active_base / active_base.sum()

            exceeds_cap = proposed > cap + 1e-12
            if not exceeds_cap.any():
                allocated[active_indices] = proposed
                break

            capped_indices = active_indices[exceeds_cap]
            allocated[capped_indices] = cap
            remaining -= cap * len(capped_indices)
            active[capped_indices] = False

        scenario["what_if_weight"] = allocated

        st.dataframe(
            scenario.sort_values(
                "what_if_weight", ascending=False
            ),
            width="stretch",
            hide_index=True,
        )

        st.caption(
            f"Illustrative capped allocation: total weight "
            f"{scenario['what_if_weight'].sum():.4f}; maximum position "
            f"{scenario['what_if_weight'].max():.2%}. "
            "The optimizer and backtest are not rerun."
        )

# =========================================================
# 5. RISK
# =========================================================
with tabs[4]:
    st.header("Risk analytics")

    if not daily_returns.empty:
        returns = pd.to_numeric(
            daily_returns["maximum_sharpe"], errors="coerce"
        ).dropna()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Historical daily VaR 95%", pct(returns.quantile(0.05)))
        c2.metric("Historical daily VaR 99%", pct(returns.quantile(0.01)))
        c3.metric("Worst observed day", pct(returns.min()))

        return_volatility = returns.std(ddof=1)
        if pd.notna(return_volatility) and return_volatility > 0:
            excess_returns = returns - risk_free_rate / 252
            adjusted_sharpe = (
                excess_returns.mean() / return_volatility * np.sqrt(252)
            )
            c4.metric("Sharpe at selected risk-free rate", f"{adjusted_sharpe:.3f}")
        else:
            c4.metric("Sharpe at selected risk-free rate", "N/A")

        st.caption(
            f"Risk-free rate: {risk_free_rate_pct:.2f}% annually. "
            "Sharpe is recalculated from saved daily portfolio returns; "
            "the optimizer and backtest are not rerun."
        )

        st.caption(
            "Historical empirical daily return quantiles. These are "
            "descriptive estimates, not forward-looking risk forecasts."
        )

    if not equity.empty:
        eq = equity[["Date", "maximum_sharpe"]].dropna().copy()
        eq["peak"] = eq["maximum_sharpe"].cummax()
        eq["drawdown"] = eq["maximum_sharpe"] / eq["peak"] - 1

        fig = px.area(
            eq, x="Date", y="drawdown",
            title="Portfolio drawdown",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(chart(fig), width="stretch")

    if not daily_returns.empty:
        rr = daily_returns[["Date", "maximum_sharpe"]].copy()
        rr["rolling_volatility"] = (
            rr["maximum_sharpe"].rolling(21).std() * np.sqrt(252)
        )

        fig = px.line(
            rr,
            x="Date",
            y="rolling_volatility",
            title="21-session rolling annualized volatility",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(chart(fig), width="stretch")

    if not prices.empty:
        pivot = prices.pivot_table(
            index="Date",
            columns="Ticker",
            values="Adj Close",
            aggfunc="last",
        )
        corr = pivot.pct_change().corr(min_periods=60)
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Daily-return correlation matrix",
        )
        st.plotly_chart(chart(fig, 500), width="stretch")

# =========================================================
# 6. SENTIMENT
# =========================================================
with tabs[5]:
    st.header("News sentiment monitor")

    if sentiment.empty:
        st.warning("Sentiment data unavailable.")
    else:
        latest_date = sentiment["session_date"].max()
        latest = sentiment[
            sentiment["session_date"] == latest_date
        ]

        c1, c2, c3 = st.columns(3)
        c1.metric("Latest session", str(latest_date.date()))
        c2.metric(
            "Mean observed sentiment",
            metric_value(latest["daily_sentiment"].mean()),
        )
        c3.metric(
            "Ticker-session observations",
            len(sentiment),
        )

        fig = px.line(
            sentiment.sort_values("session_date"),
            x="session_date",
            y="daily_sentiment",
            color="ticker",
            markers=True,
            hover_data=["news_count"],
            title="Observed ticker sentiment timeline",
        )
        fig.add_hline(y=0, line_dash="dash")
        st.plotly_chart(chart(fig), width="stretch")

        st.dataframe(
            latest.sort_values(
                "daily_sentiment", ascending=False
            ),
            width="stretch",
            hide_index=True,
        )

        st.warning(
            "Sentiment coverage is sparse: 75 ticker-session observations "
            "from 09 Nov to 03 Dec 2026. Validation sentiment coverage was "
            "zero, so the Phase 10 sentiment weight was fixed at zero. "
            "Displayed sentiment did not contribute to saved composite scores."
        )

# =========================================================
# 7. RECOMMENDATIONS
# =========================================================
with tabs[6]:
    st.header("Recommendations and rebalancing")

    if phase10:
        w = phase10.get("weights", {})
        c = st.columns(4)
        c[0].metric("Forecast weight", pct(w.get("forecast", 0)))
        c[1].metric("Sentiment weight", pct(w.get("sentiment", 0)))
        c[2].metric("Risk weight", pct(w.get("risk", 0)))
        c[3].metric(
            "No-trade threshold",
            metric_value(phase10.get("no_trade_band"), 2),
        )

    if not recommendations.empty:
        st.subheader("Latest ticker signals")
        signals = st.multiselect(
            "Show signals",
            ["BUY", "HOLD", "SELL"],
            default=["BUY", "HOLD", "SELL"],
        )

        shown = recommendations[
            recommendations["signal"].isin(signals)
        ]

        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "Download recommendations CSV",
            recommendations.to_csv(index=False).encode("utf-8"),
            "latest_recommendations.csv",
            "text/csv",
        )

    if not rebalancing.empty:
        st.subheader("Illustrative rebalancing plan")
        st.warning(
            "The saved plan assumes equal-weight starting holdings because "
            "actual portfolio holdings were not provided. It is illustrative."
        )

        st.dataframe(
            rebalancing,
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "Download rebalancing CSV",
            rebalancing.to_csv(index=False).encode("utf-8"),
            "rebalancing_plan.csv",
            "text/csv",
        )

    st.subheader("Signal-weight what-if")

    forecast_weight = st.slider(
        "Forecast weight", 0.0, 1.0, 0.80, 0.05
    )
    sentiment_weight = st.slider(
        "Sentiment weight",
        0.0,
        1.0 - forecast_weight,
        0.0,
        0.05,
    )
    risk_weight = 1.0 - forecast_weight - sentiment_weight

    st.write(f"Residual risk weight: {risk_weight:.0%}")

    if not recommendations.empty:
        scenario = recommendations.copy()
        scenario["what_if_score"] = (
            forecast_weight * scenario["forecast_score"]
            + sentiment_weight * scenario["sentiment_score"].fillna(0)
            - risk_weight * scenario["risk_score"]
        )

        threshold = phase10.get("no_trade_band", 0.56)
        scenario["what_if_signal"] = np.select(
            [
                scenario["what_if_score"] >= threshold,
                scenario["what_if_score"] <= -threshold,
            ],
            ["BUY", "SELL"],
            default="HOLD",
        )

        st.dataframe(
            scenario[
                ["Ticker", "what_if_score", "what_if_signal"]
            ].sort_values("what_if_score", ascending=False),
            width="stretch",
            hide_index=True,
        )

        st.caption(
            "Scenario scores are illustrative. They do not rerun validation "
            "or the recommendation backtest."
        )

    if not recommendation_backtest.empty:
        st.subheader("Saved recommendation strategy backtest")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recommendation_backtest["target_date"],
            y=recommendation_backtest["strategy_equity"],
            name="Signal strategy",
        ))
        fig.add_trace(go.Scatter(
            x=recommendation_backtest["target_date"],
            y=recommendation_backtest["buy_hold_equity"],
            name="Buy and hold",
        ))
        st.plotly_chart(chart(fig), width="stretch")

        st.caption(
            "Historical simulation using frozen validation-selected "
            "parameters. These test-period results were inspected during "
            "development and are not described as a blind holdout."
        )

st.markdown("---")
st.caption(
    "StockAI Research Prototype | Streamlit + Plotly + scikit-learn. "
    "Historical data snapshot through 04 Dec 2026. No live trading, "
    "broker integration or personalized investment advice."
)
