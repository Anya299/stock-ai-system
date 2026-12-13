from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/ml/randomforest_validation_fitted.joblib"
PANEL_PATH = ROOT / "data/processed/20261205T145030Z/sentiment/feature_panel_with_sentiment.parquet"
WALK_PATH = ROOT / "reports/ml/walk_forward_predictions.parquet"
WEIGHTS_PATH = ROOT / "reports/portfolio/optimized_weights.csv"
OUT = ROOT / "reports/recommendations"

CONFIG_PATH = ROOT / "config.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
REC_CONFIG = CONFIG.get("recommendation", {})

NO_TRADE_BAND = float(REC_CONFIG.get("no_trade_band_min", 0.10))
DRIFT_BAND = float(REC_CONFIG.get("drift_band", 0.05))
INITIAL_CAPITAL = float(REC_CONFIG.get("initial_capital", 100000))
GRID_STEP = 0.05

MIN_SIGNAL_COVERAGE = float(REC_CONFIG.get("min_signal_coverage", 0.20))
MAX_SIGNAL_COVERAGE = float(REC_CONFIG.get("max_signal_coverage", 0.70))
BAND_MIN = float(REC_CONFIG.get("no_trade_band_min", 0.10))
BAND_MAX = float(REC_CONFIG.get("no_trade_band_max", 0.95))
BAND_STEP = float(REC_CONFIG.get("no_trade_band_step", 0.01))


def load_inputs():
    for p in [MODEL_PATH, PANEL_PATH, WALK_PATH, WEIGHTS_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Required artifact not found: {p}")

    model = joblib.load(MODEL_PATH)
    panel = pd.read_parquet(PANEL_PATH)
    walk = pd.read_parquet(WALK_PATH)
    weights = pd.read_csv(WEIGHTS_PATH)

    panel["Date"] = pd.to_datetime(panel["Date"])
    panel["target_date"] = pd.to_datetime(panel["target_date"])
    walk["Date"] = pd.to_datetime(walk["Date"])
    walk["target_date"] = pd.to_datetime(walk["target_date"])

    return model, panel, walk, weights


def chronological_validation(panel):
    dates = np.array(sorted(panel["Date"].dropna().unique()))
    train_end = int(len(dates) * 0.70)
    val_end = int(len(dates) * 0.85)

    val_start = pd.Timestamp(dates[train_end])
    test_start = pd.Timestamp(dates[val_end])

    val = panel.loc[
        (panel["Date"] >= val_start)
        & (panel["Date"] < test_start)
        & (panel["target_date"] < test_start)
    ].copy()

    return val, val_start, test_start


def make_validation_predictions(model, validation):
    features = list(model.feature_names_in_)
    missing = [c for c in features if c not in validation.columns]
    if missing:
        raise ValueError(f"Validation panel missing model features: {missing}")

    frame = validation.copy()
    frame["forecast"] = model.predict(frame[features])
    return frame


def make_test_predictions(walk, panel):
    # Use the existing walk-forward forecast, not the validation-fitted model.
    required = ["Date", "target_date", "Ticker", "target", "walk_forward_prediction"]
    missing = [c for c in required if c not in walk.columns]
    if missing:
        raise ValueError(f"Walk-forward predictions missing columns: {missing}")

    test = walk[required].copy()
    test = test.rename(columns={"walk_forward_prediction": "forecast"})

    extra = [
        "Date", "Ticker", "rolling_volatility_21", "vix_level",
        "daily_sentiment", "news_count", "Adj Close"
    ]
    available = [c for c in extra if c in panel.columns]
    context = panel[available].drop_duplicates(["Date", "Ticker"])

    test = test.merge(context, on=["Date", "Ticker"], how="left")
    return test


def fit_normalizers(validation):
    forecast_scale = float(validation["forecast"].abs().quantile(0.90))
    if not np.isfinite(forecast_scale) or forecast_scale <= 1e-12:
        forecast_scale = 0.01

    vol = pd.to_numeric(validation["rolling_volatility_21"], errors="coerce")
    vix = pd.to_numeric(validation["vix_level"], errors="coerce")

    vol_q = np.nanquantile(vol, [0.05, 0.95])
    vix_q = np.nanquantile(vix, [0.05, 0.95])

    def safe_bounds(q):
        lo, hi = float(q[0]), float(q[1])
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        return [lo, hi]

    return {
        "forecast_scale": forecast_scale,
        "volatility_bounds": safe_bounds(vol_q),
        "vix_bounds": safe_bounds(vix_q),
    }


def apply_scores(frame, normalizers):
    result = frame.copy()

    scale = normalizers["forecast_scale"]
    result["forecast_score"] = np.tanh(
        pd.to_numeric(result["forecast"], errors="coerce").fillna(0) / scale
    )

    vlo, vhi = normalizers["volatility_bounds"]
    x = pd.to_numeric(result["rolling_volatility_21"], errors="coerce")
    vol_score = ((x - vlo) / (vhi - vlo)).clip(0, 1).fillna(0.5)

    qlo, qhi = normalizers["vix_bounds"]
    v = pd.to_numeric(result["vix_level"], errors="coerce")
    vix_score = ((v - qlo) / (qhi - qlo)).clip(0, 1).fillna(0.5)

    result["risk_score"] = (0.70 * vol_score + 0.30 * vix_score).clip(0, 1)

    sentiment = pd.to_numeric(
        result.get("daily_sentiment", pd.Series(np.nan, index=result.index)),
        errors="coerce"
    )
    news_count = pd.to_numeric(
        result.get("news_count", pd.Series(0, index=result.index)),
        errors="coerce"
    ).fillna(0)

    result["sentiment_available"] = sentiment.notna() & (news_count > 0)
    result["sentiment_score"] = sentiment.clip(-1, 1)
    result.loc[~result["sentiment_available"], "sentiment_score"] = np.nan

    return result


def assign_signals(frame, wf, ws, wr, band=NO_TRADE_BAND):
    result = frame.copy()

    # Missing sentiment contributes zero. Its availability remains explicit.
    sentiment_component = result["sentiment_score"].fillna(0)
    result["forecast_contribution"] = wf * result["forecast_score"]
    result["sentiment_contribution"] = ws * sentiment_component
    result["risk_contribution"] = -wr * result["risk_score"]

    result["composite_score"] = (
        result["forecast_contribution"]
        + result["sentiment_contribution"]
        + result["risk_contribution"]
    )

    result["signal"] = np.select(
        [
            result["composite_score"] > band,
            result["composite_score"] < -band
        ],
        ["BUY", "SELL"],
        default="HOLD"
    )
    return result


def evaluate(frame):
    scored = frame.dropna(subset=["target"]).copy()
    active = scored[scored["signal"].isin(["BUY", "SELL"])].copy()

    if len(active):
        active["correct"] = np.where(
            active["signal"].eq("BUY"),
            active["target"] > 0,
            active["target"] < 0
        )
        hit_rate = float(active["correct"].mean())
    else:
        hit_rate = np.nan

    buy_hold_hit = float((scored["target"] > 0).mean()) if len(scored) else np.nan

    # Long-only interpretation: BUY holds the asset; HOLD/SELL holds cash.
    scored["strategy_return"] = np.where(
        scored["signal"].eq("BUY"), scored["target"], 0.0
    )

    daily = scored.groupby("target_date").agg(
        strategy_return=("strategy_return", "mean"),
        buy_hold_return=("target", "mean"),
        buy_signals=("signal", lambda x: int((x == "BUY").sum())),
        sell_signals=("signal", lambda x: int((x == "SELL").sum())),
        hold_signals=("signal", lambda x: int((x == "HOLD").sum())),
    ).reset_index()

    daily["strategy_equity"] = np.exp(daily["strategy_return"].cumsum())
    daily["buy_hold_equity"] = np.exp(daily["buy_hold_return"].cumsum())

    return {
        "rows": int(len(scored)),
        "active_signals": int(len(active)),
        "signal_coverage": float(len(active) / len(scored)) if len(scored) else 0,
        "signal_hit_rate": hit_rate,
        "buy_and_hold_directional_hit_rate": buy_hold_hit,
        "strategy_cumulative_return": float(daily["strategy_equity"].iloc[-1] - 1) if len(daily) else np.nan,
        "buy_and_hold_cumulative_return": float(daily["buy_hold_equity"].iloc[-1] - 1) if len(daily) else np.nan,
        "daily": daily,
    }


def tune_validation(validation):
    """Vectorized validation-only tuning; sentiment excluded."""
    if float(validation["sentiment_available"].mean()) > 0:
        raise RuntimeError("Unexpected sentiment coverage in validation.")

    data = validation.dropna(
        subset=["target", "forecast_score", "risk_score", "target_date"]
    )

    forecast = data["forecast_score"].to_numpy(dtype=float)
    risk = data["risk_score"].to_numpy(dtype=float)
    target = data["target"].to_numpy(dtype=float)

    date_codes, unique_dates = pd.factorize(data["target_date"], sort=True)
    date_counts = np.bincount(date_codes)
    n_dates = len(unique_dates)
    n_rows = len(data)

    bands = np.round(
        np.arange(BAND_MIN, BAND_MAX + BAND_STEP / 2, BAND_STEP), 4
    )
    candidates = []

    for wf in np.round(np.arange(0, 1.0001, GRID_STEP), 2):
        wr = round(1.0 - wf, 2)
        composite = wf * forecast - wr * risk

        buy = composite[None, :] > bands[:, None]
        sell = composite[None, :] < -bands[:, None]
        active = buy | sell

        active_counts = active.sum(axis=1)
        coverage = active_counts / n_rows

        correct = (buy & (target[None, :] > 0)) | (
            sell & (target[None, :] < 0)
        )
        hit_rates = np.divide(
            correct.sum(axis=1),
            active_counts,
            out=np.full(len(bands), np.nan),
            where=active_counts > 0
        )

        valid = (
            (coverage >= MIN_SIGNAL_COVERAGE)
            & (coverage <= MAX_SIGNAL_COVERAGE)
            & np.isfinite(hit_rates)
        )

        if not valid.any():
            continue

        offsets = np.arange(len(bands))[:, None] * n_dates
        indices = (offsets + date_codes[None, :]).ravel()

        daily_sums = np.bincount(
            indices,
            weights=np.where(buy, target[None, :], 0.0).ravel(),
            minlength=len(bands) * n_dates
        ).reshape(len(bands), n_dates)

        daily_returns = daily_sums / date_counts[None, :]
        strategy_returns = np.exp(daily_returns.sum(axis=1)) - 1.0

        for i in np.flatnonzero(valid):
            candidates.append({
                "forecast_weight": float(wf),
                "sentiment_weight": 0.0,
                "risk_weight": float(wr),
                "no_trade_band": float(bands[i]),
                "validation_hit_rate": float(hit_rates[i]),
                "validation_coverage": float(coverage[i]),
                "validation_active_signals": int(active_counts[i]),
                "validation_strategy_return": float(strategy_returns[i])
            })

    if not candidates:
        raise RuntimeError(
            "No candidate meets validation coverage constraints."
        )

    table = pd.DataFrame(candidates).sort_values(
        ["validation_hit_rate", "validation_strategy_return",
         "validation_coverage"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return table.iloc[0].to_dict(), table

def build_rebalance_plan(latest, weights):
    target = weights[["Ticker", "maximum_sharpe_weight"]].copy()
    target["target_weight"] = pd.to_numeric(
        target["maximum_sharpe_weight"], errors="coerce"
    ).fillna(0)
    target = target[["Ticker", "target_weight"]]

    tickers = sorted(target["Ticker"].unique())
    target_total = target["target_weight"].sum()
    if target_total <= 0:
        raise ValueError("Phase 9 target weights sum to zero.")
    target["target_weight"] /= target_total

    # Illustrative starting portfolio: equal weight, because actual holdings
    # have not been supplied by the user.
    current = pd.DataFrame({
        "Ticker": tickers,
        "current_weight": 1.0 / len(tickers)
    })

    prices = latest[["Ticker", "Adj Close"]].copy() if "Adj Close" in latest else pd.DataFrame()
    plan = current.merge(target, on="Ticker", how="outer").fillna(0)
    if not prices.empty:
        plan = plan.merge(prices.drop_duplicates("Ticker"), on="Ticker", how="left")
    else:
        plan["Adj Close"] = np.nan

    plan["weight_drift"] = plan["current_weight"] - plan["target_weight"]
    plan["drift_abs"] = plan["weight_drift"].abs()
    plan["target_value"] = plan["target_weight"] * INITIAL_CAPITAL
    plan["current_value"] = plan["current_weight"] * INITIAL_CAPITAL
    plan["trade_value"] = plan["target_value"] - plan["current_value"]
    plan["action"] = np.select(
        [
            plan["weight_drift"] < -DRIFT_BAND,
            plan["weight_drift"] > DRIFT_BAND
        ],
        ["BUY / INCREASE", "SELL / REDUCE"],
        default="NO TRADE"
    )
    plan["trade_value"] = np.where(
        plan["action"] == "NO TRADE",
        0.0,
        plan["trade_value"]
    )
    plan["drift_band_exceeded"] = plan["drift_abs"] > DRIFT_BAND
    plan["estimated_target_shares"] = np.where(
        plan["Adj Close"] > 0,
        plan["target_value"] / plan["Adj Close"],
        np.nan
    )
    return plan.sort_values("drift_abs", ascending=False)


def make_reason(row):
    forecast_pct = float(row["forecast"]) * 100

    if row["sentiment_available"]:
        sentiment_text = (
            f"observed sentiment {row['sentiment_score']:+.2f}; "
            "excluded from composite (validation coverage was zero)"
        )
    else:
        sentiment_text = "sentiment unavailable; excluded from composite"

    risk_label = (
        "high volatility" if row["risk_score"] >= 0.70
        else "moderate volatility" if row["risk_score"] >= 0.40
        else "lower volatility"
    )

    return (
        f"{row['signal']}: forecast {forecast_pct:+.2f}%, "
        f"{sentiment_text}, {risk_label}; "
        f"composite {row['composite_score']:+.3f}"
    )

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, panel, walk, weights = load_inputs()

    validation, val_start, test_start = chronological_validation(panel)
    validation = make_validation_predictions(model, validation)

    if validation.empty:
        raise RuntimeError("Validation set is empty.")

    normalizers = fit_normalizers(validation)
    validation = apply_scores(validation, normalizers)

    best, tuning_table = tune_validation(validation)
    wf = best["forecast_weight"]
    ws = best["sentiment_weight"]
    wr = best["risk_weight"]

    band = float(best['no_trade_band'])
    validation_scored = assign_signals(validation, wf, ws, wr, band=band)
    validation_metrics = evaluate(validation_scored)

    # Apply the already-frozen validation normalizers and weights to test.
    test = make_test_predictions(walk, panel)
    test = test.loc[test["Date"] >= test_start].copy()
    test = apply_scores(test, normalizers)
    test_scored = assign_signals(test, wf, ws, wr, band=band)
    test_metrics = evaluate(test_scored)

    # Latest available recommendation snapshot.
    latest_date = test_scored["Date"].max()
    latest = test_scored.loc[test_scored["Date"] == latest_date].copy()
    latest["reason"] = latest.apply(make_reason, axis=1)

    recommendation_cols = [
        "Date", "target_date", "Ticker", "forecast",
        "forecast_score", "sentiment_score", "sentiment_available",
        "risk_score", "forecast_contribution", "sentiment_contribution",
        "risk_contribution", "composite_score", "signal", "reason"
    ]
    recommendations = latest[
        [c for c in recommendation_cols if c in latest.columns]
    ].sort_values("composite_score", ascending=False)

    rebalance = build_rebalance_plan(latest, weights)

    # Save validation tuning and test results separately.
    tuning_table.to_csv(OUT / "validation_weight_search.csv", index=False)
    recommendations.to_csv(OUT / "latest_recommendations.csv", index=False)
    rebalance.to_csv(OUT / "rebalancing_plan.csv", index=False)
    validation_metrics["daily"].to_csv(OUT / "validation_daily_backtest.csv", index=False)
    test_metrics["daily"].to_csv(OUT / "test_daily_backtest.csv", index=False)

    validation_summary = {
        k: v for k, v in validation_metrics.items() if k != "daily"
    }
    test_summary = {
        k: v for k, v in test_metrics.items() if k != "daily"
    }

    summary = {
        "method": "Forecast/risk weights and no-trade threshold selected using validation data only; then applied to walk-forward test predictions.",
        "validation_start": str(val_start.date()),
        "validation_end": str((test_start - pd.Timedelta(days=1)).date()),
        "test_start": str(test_scored["Date"].min().date()),
        "test_end": str(test_scored["Date"].max().date()),
        "sentiment_validation_coverage": float(validation["sentiment_available"].mean()),
        "sentiment_weight_note": "Sentiment weight fixed at zero because validation contains no observed news sentiment; sentiment is displayed when available but was not tuned.",
        "weights": {
            "forecast": wf,
            "sentiment": ws,
            "risk": wr
        },
        "no_trade_band": band,
        "validation_tuning_constraints": {
            "minimum_signal_coverage": MIN_SIGNAL_COVERAGE,
            "maximum_signal_coverage": MAX_SIGNAL_COVERAGE,
            "threshold_search_min": BAND_MIN,
            "threshold_search_max": BAND_MAX,
            "threshold_search_step": BAND_STEP
        },
        "drift_band": DRIFT_BAND,
        "normalizers_fitted_on_validation_only": normalizers,
        "validation_metrics": validation_summary,
        "test_metrics": test_summary,
        "test_forecast_source": "walk_forward_prediction",
        "portfolio_starting_holdings_assumption": "Illustrative equal-weight portfolio; actual holdings were not provided.",
        "portfolio_target_source": "Phase 9 maximum_sharpe_weight",
        "initial_capital_assumption": INITIAL_CAPITAL,
        "disclaimer": "Educational research prototype only. Not investment advice. Predictions and backtests do not guarantee future results."
    }

    (OUT / "phase10_summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8"
    )

    print("\n========== PHASE 10: RECOMMENDATION ENGINE ==========")
    print("Validation:", val_start.date(), "to", (test_start - pd.Timedelta(days=1)).date())
    print("Test:", test_scored["Date"].min().date(), "to", test_scored["Date"].max().date())
    print("Validation sentiment coverage:", f"{summary['sentiment_validation_coverage']:.2%}")
    print("\nFrozen weights:", summary["weights"])

    print("\nValidation metrics:")
    for k, v in validation_summary.items():
        print(f"  {k}: {v}")

    print("\nUntouched test metrics:")
    for k, v in test_summary.items():
        print(f"  {k}: {v}")

    print("\nLatest recommendations:", latest_date.date())
    print(recommendations.to_string(index=False))

    print("\nRebalancing plan (5 percentage-point drift band):")
    print(rebalance[
        ["Ticker", "current_weight", "target_weight", "weight_drift",
         "trade_value", "action"]
    ].to_string(index=False))

    print("\nSaved outputs to:", OUT)
    print("\nEDUCATIONAL DISCLAIMER: This is a research prototype, not investment advice.")


if __name__ == "__main__":
    main()
