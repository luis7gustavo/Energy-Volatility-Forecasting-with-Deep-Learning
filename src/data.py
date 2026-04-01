"""
data.py
-------
Data collection, regime splitting, and feature preparation for
the energy-volatility forecasting project.

Regimes
    - Pre-pandemic  : 2017-01-01 → 2019-12-31
    - Post-pandemic : 2021-01-01 → 2023-12-31
    - 2020 is deliberately excluded (structural break / non-representative)
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


# ── Constants ──────────────────────────────────────────────────────────────────

TICKERS: dict[str, str] = {
    "PBR":  "Petrobras",
    "XOM":  "ExxonMobil",
    "CVX":  "Chevron",
    "SHEL": "Shell",
    "TTE":  "TotalEnergies",
}

TARGET = "PBR"          # Primary forecasting target
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15      # TEST_RATIO = 1 - TRAIN_RATIO - VAL_RATIO = 0.15


# ── Download ────────────────────────────────────────────────────────────────────

def download_prices(
    tickers: dict[str, str] = TICKERS,
    start: str = "2017-01-01",
    end: str = "2023-12-31",
) -> pd.DataFrame:
    """
    Download adjusted closing prices for all tickers from Yahoo Finance.

    Returns
    -------
    pd.DataFrame  (DatetimeIndex, columns = ticker symbols)
    """
    raw = yf.download(
        list(tickers.keys()),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )["Close"]

    # Drop any day with at least one missing value
    raw = raw.dropna()
    raw.index = pd.to_datetime(raw.index)
    return raw[list(tickers.keys())]


# ── Regime splitting ────────────────────────────────────────────────────────────

def split_regimes(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Slice the full price history into pre- and post-pandemic regimes.

    Parameters
    ----------
    prices : pd.DataFrame   Full price history (at least 2017–2023)

    Returns
    -------
    pre, post : pd.DataFrame
    """
    pre  = prices.loc["2017-01-01":"2019-12-31"].copy()
    post = prices.loc["2021-01-01":"2023-12-31"].copy()
    return pre, post


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log-returns (drop first NaN row)."""
    return np.log(prices / prices.shift(1)).dropna()


def annualized_volatility(log_returns: pd.DataFrame) -> pd.Series:
    """Annualised volatility (%) for each ticker."""
    return log_returns.std() * np.sqrt(252) * 100


# ── Sequence creation ───────────────────────────────────────────────────────────

def create_sequences(
    data: np.ndarray,
    window: int,
    target_col: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding-window sequence builder.

    Parameters
    ----------
    data       : 2-D array (time_steps, n_features)
    window     : look-back window in trading days
    target_col : column index of the forecast target (default 0 → PBR)

    Returns
    -------
    X : (n_samples, window, n_features)   float32
    y : (n_samples, 1)                    float32
    """
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window : i, :])
        y.append(data[i, target_col])
    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32).reshape(-1, 1),
    )


# ── Full preparation pipeline ───────────────────────────────────────────────────

def prepare_data(
    df: pd.DataFrame,
    window: int,
    target_ticker: str = TARGET,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> tuple:
    """
    Scale, split, and sequence a price DataFrame.

    Layout
    ------
    - Target ticker is placed first (column 0) so create_sequences picks it up.
    - Scaler is fit ONLY on the training split (no look-ahead).

    Returns
    -------
    X_tr, y_tr, X_va, y_va, X_te, y_te : np.ndarray (float32)
    scaler : fitted MinMaxScaler
    """
    cols = [target_ticker] + [c for c in df.columns if c != target_ticker]
    data = df[cols].values.astype(np.float32)

    n    = len(data)
    n_tr = int(n * train_ratio)
    n_va = int(n * (train_ratio + val_ratio))

    scaler = MinMaxScaler((0, 1))
    tr_scaled = scaler.fit_transform(data[:n_tr])
    va_scaled = scaler.transform(data[n_tr:n_va])
    te_scaled = scaler.transform(data[n_va:])

    X_tr, y_tr = create_sequences(tr_scaled, window)
    X_va, y_va = create_sequences(va_scaled, window)
    X_te, y_te = create_sequences(te_scaled, window)

    return X_tr, y_tr, X_va, y_va, X_te, y_te, scaler


# ── Naive baseline (random walk) ────────────────────────────────────────────────

def compute_naive_baseline(
    df: pd.DataFrame,
    window: int,
    target_ticker: str = TARGET,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Compute the lag-1 (random walk) naive baseline for the test set.

    Theoretical justification
    -------------------------
    Under the Efficient Market Hypothesis, the best forecast for tomorrow's
    price is today's price: P_{t+1} = P_t + ε_t (ε white noise).
    Any model that cannot beat this baseline has no practical value.

    Returns
    -------
    rmse_base, mae_base : float
    y_true, y_base      : np.ndarray  (aligned to the model's test sequences)
    """
    serie = df[target_ticker].values.astype(np.float32)
    n     = len(serie)
    n_va  = int(n * (train_ratio + val_ratio))

    y_true_full = serie[n_va:]
    y_base_full = serie[n_va - 1 : -1]

    # Align with create_sequences output size (drops `window` steps from front)
    y_true = y_true_full[window:]
    y_base = y_base_full[window:]

    rmse_b = float(np.sqrt(np.mean((y_true - y_base) ** 2)))
    mae_b  = float(np.mean(np.abs(y_true - y_base)))
    return rmse_b, mae_b, y_true, y_base


# ── Inverse-transform helper ────────────────────────────────────────────────────

def inverse_target(
    arr: np.ndarray,
    scaler: MinMaxScaler,
    n_features: int,
) -> np.ndarray:
    """
    Inverse-transform the scaled target column back to original price space.

    Only the first column (target) is reconstructed; remaining features are
    filled with zeros before calling inverse_transform.
    """
    dummy = np.zeros((len(arr), n_features))
    dummy[:, 0] = arr.flatten()
    return scaler.inverse_transform(dummy)[:, 0]
