"""
evaluate.py
-----------
Model evaluation: inference, metric computation, and result aggregation.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler

from .models import EnergyRNN, DEVICE
from .data   import inverse_target


# ── Inference ───────────────────────────────────────────────────────────────────

def predict(
    model:      EnergyRNN,
    X_te:       np.ndarray | torch.Tensor,
    y_te:       np.ndarray | torch.Tensor,
    scaler:     MinMaxScaler,
    n_features: int,
    device:     torch.device = DEVICE,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Run model inference on the test set and return metrics + predictions
    in the *original price space*.

    Parameters
    ----------
    model      : trained EnergyRNN
    X_te       : test features tensor / array  (n_samples, window, n_features)
    y_te       : test targets tensor / array   (n_samples, 1)
    scaler     : fitted MinMaxScaler (from prepare_data)
    n_features : number of input features (needed for inverse_transform)

    Returns
    -------
    rmse, mae : float
    y_true, y_pred : np.ndarray  (original price scale)
    """
    def _t(a):
        if isinstance(a, np.ndarray):
            return torch.tensor(a, dtype=torch.float32).to(device)
        return a.to(device)

    model.eval()
    with torch.no_grad():
        y_hat_scaled = model(_t(X_te)).cpu().numpy()

    y_te_np = y_te.cpu().numpy() if isinstance(y_te, torch.Tensor) else y_te

    y_true = inverse_target(y_te_np,       scaler, n_features)
    y_pred = inverse_target(y_hat_scaled,  scaler, n_features)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    return rmse, mae, y_true, y_pred


# ── Metrics ─────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute RMSE, MAE, and directional accuracy.

    Directional accuracy (hit-rate) measures how often the model correctly
    predicts the sign of the next-day price move — a metric of practical
    relevance for trading signals.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))

    # Directional accuracy
    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    dir_acc  = float((true_dir == pred_dir).mean() * 100)

    return {"rmse": rmse, "mae": mae, "dir_acc": dir_acc}


def compute_gain_over_baseline(
    rmse_model:    float,
    rmse_baseline: float,
) -> float:
    """
    Percentage RMSE gain over the naive baseline.
    Positive → model is better; negative → baseline wins.
    """
    return (rmse_baseline - rmse_model) / rmse_baseline * 100


# ── Signal-to-Noise Ratio ───────────────────────────────────────────────────────

def snr_estimate(serie: pd.Series) -> float:
    """
    Approximate Signal-to-Noise Ratio using a MA(5) decomposition.

    SNR = Var(MA(5) of returns) / Var(residual of returns)

    High SNR → short-term trend is strong relative to noise.
    Low  SNR → price is essentially random; DL unlikely to help.
    """
    ret   = serie.pct_change().dropna()
    ma5   = ret.rolling(5).mean().dropna()
    resid = ret.iloc[4:] - ma5
    return float(ma5.var() / (resid.var() + 1e-12))


# ── Results DataFrame ───────────────────────────────────────────────────────────

def build_results_dataframe(all_results: list[dict]) -> pd.DataFrame:
    """
    Flatten the list of experiment dicts into a tidy DataFrame.
    Arrays (y_true, y_pred, y_pred_base, hist) are excluded.
    """
    exclude = {"y_true", "y_pred", "y_pred_base", "hist"}
    return pd.DataFrame(
        [{k: v for k, v in r.items() if k not in exclude} for r in all_results]
    )


# ── Hypothesis validation ───────────────────────────────────────────────────────

def validate_hypotheses(df_res: pd.DataFrame) -> dict:
    """
    Formally test the four project hypotheses against the results grid.

    H1 : Higher volatility → higher model error
    H2 : DL beats baseline more often in stable (pre) regimes
    H3 : In high volatility the naive baseline is hard to beat
    H4 : LSTM vs GRU gap shrinks when noise dominates

    Returns a dict with bool verdicts and supporting statistics.
    """
    pre  = df_res[df_res["period"] == "pre"]
    post = df_res[df_res["period"] == "post"]

    beat_rate_pre  = float(pre["beats_baseline"].mean() * 100)
    beat_rate_post = float(post["beats_baseline"].mean() * 100)

    h1_ok = post["rmse_model"].mean() > pre["rmse_model"].mean()
    h2_ok = beat_rate_pre > beat_rate_post
    h3_ok = beat_rate_post < 60          # majority fail to beat in high-vol

    # H4: gap between LSTM and GRU narrows in post-pandemic regime
    def arch_diff(sub: pd.DataFrame) -> float:
        lstm_rmse = sub[sub["arch"] == "LSTM"]["rmse_model"].mean()
        gru_rmse  = sub[sub["arch"] == "GRU"]["rmse_model"].mean()
        return abs(lstm_rmse - gru_rmse)

    diff_pre  = arch_diff(pre)
    diff_post = arch_diff(post)
    h4_ok     = diff_post < diff_pre

    return {
        "H1": {"confirmed": h1_ok,
               "evidence": f"RMSE post={post['rmse_model'].mean():.4f} vs pre={pre['rmse_model'].mean():.4f}"},
        "H2": {"confirmed": h2_ok,
               "evidence": f"Beat-rate pre={beat_rate_pre:.0f}% vs post={beat_rate_post:.0f}%"},
        "H3": {"confirmed": h3_ok,
               "evidence": f"{100-beat_rate_post:.0f}% of post-pandemic models LOSE to baseline"},
        "H4": {"confirmed": h4_ok,
               "evidence": f"LSTM-GRU gap pre={diff_pre:.4f} → post={diff_post:.4f}"},
        "beat_rate_pre":  beat_rate_pre,
        "beat_rate_post": beat_rate_post,
        "diff_pre":       diff_pre,
        "diff_post":      diff_post,
    }
