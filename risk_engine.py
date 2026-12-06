import numpy as np
import pandas as pd


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_metrics(
    weights: np.ndarray,
    returns: pd.DataFrame,
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
) -> dict:
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)

    mean_daily = returns.mean().to_numpy()
    cov_daily = returns.cov().to_numpy()

    port_daily_ret = float(np.dot(w, mean_daily))
    port_daily_vol = float(np.sqrt(np.dot(w.T, np.dot(cov_daily, w))))

    ann_return = port_daily_ret * trading_days
    ann_vol = port_daily_vol * np.sqrt(trading_days)
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    daily_series = returns.dot(w)
    var_95 = float(np.percentile(daily_series, 5))
    tail_losses = daily_series[daily_series <= var_95]
    cvar_95 = float(tail_losses.mean()) if len(tail_losses) > 0 else var_95

    return {
        "weights": w,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "daily_series": daily_series,
    }


def grid_search_max_sharpe(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.02,
    step: float = 0.05,
) -> tuple[np.ndarray, dict]:
    n_assets = returns.shape[1]
    grid_vals = np.arange(0.0, 1.0 + step / 2, step)
    best_weights = None
    best_metrics = None
    best_sharpe = -np.inf

    if n_assets == 2:
        for w1 in grid_vals:
            w2 = 1.0 - w1
            if w2 < -1e-9:
                continue
            m = portfolio_metrics([w1, max(0.0, w2)], returns, risk_free_rate)
            if m["sharpe"] > best_sharpe:
                best_sharpe = m["sharpe"]
                best_weights = m["weights"]
                best_metrics = m
    elif n_assets == 3:
        for w1 in grid_vals:
            for w2 in grid_vals:
                w3 = 1.0 - w1 - w2
                if w3 < -1e-9:
                    continue
                m = portfolio_metrics([w1, w2, max(0.0, w3)], returns, risk_free_rate)
                if m["sharpe"] > best_sharpe:
                    best_sharpe = m["sharpe"]
                    best_weights = m["weights"]
                    best_metrics = m
    else:
        equal_w = np.ones(n_assets) / n_assets
        best_weights = equal_w
        best_metrics = portfolio_metrics(equal_w, returns, risk_free_rate)

    return best_weights, best_metrics