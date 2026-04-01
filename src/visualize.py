"""
visualize.py
------------
Portfolio-quality visualisations for the energy-volatility project.

Each function is self-contained: pass raw data, receive a matplotlib Figure.
All plots follow the project's colour palette and are suitable for a README,
Streamlit app, or academic presentation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats


# ── Colour palette ──────────────────────────────────────────────────────────────

C = {
    "lstm":  "#0077BB",
    "gru":   "#EE7733",
    "pre":   "#009988",
    "post":  "#CC3311",
    "base":  "#888888",
    "beat":  "#2ECC71",
    "lose":  "#E74C3C",
    "real":  "#111111",
    "grid":  "#EEEEEE",
    "mse":   "#5555AA",
    "mae":   "#44BB99",
    "huber": "#BBAA33",
}

plt.rcParams.update(
    {
        "font.family":          "DejaVu Sans",
        "font.size":            11,
        "axes.titlesize":       13,
        "axes.titleweight":     "bold",
        "figure.facecolor":     "white",
        "axes.facecolor":       "#FAFAFA",
        "axes.grid":            True,
        "grid.color":           C["grid"],
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "legend.framealpha":    0.9,
    }
)


# ── 1. Prediction vs Real ───────────────────────────────────────────────────────

def plot_predictions(
    y_true:  np.ndarray,
    y_lstm:  np.ndarray,
    y_gru:   np.ndarray,
    y_base:  np.ndarray | None = None,
    title:   str = "Prediction vs Reality — PBR (Petrobras)",
    n_show:  int = 200,
) -> plt.Figure:
    """
    Overlay plot: real price, LSTM forecast, GRU forecast, and optional baseline.

    Shows the last *n_show* test-set observations to keep the chart readable.
    """
    n     = min(n_show, len(y_true))
    x     = range(n)
    yt    = y_true[-n:]
    yl    = y_lstm[-n:]
    yg    = y_gru[-n:]
    yb    = y_base[-n:] if y_base is not None else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    # Top panel: price series
    ax1.plot(x, yt, color=C["real"],  lw=2.2, label="Real price",   zorder=5)
    ax1.plot(x, yl, color=C["lstm"],  lw=1.8, ls="--", label="LSTM forecast", alpha=0.9)
    ax1.plot(x, yg, color=C["gru"],   lw=1.8, ls="-.", label="GRU forecast",  alpha=0.9)
    if yb is not None:
        ax1.plot(x, yb, color=C["base"], lw=1.4, ls=":", alpha=0.7, label="Naive baseline (lag-1)")
    ax1.fill_between(x, yl, yt, alpha=0.07, color=C["lstm"])
    ax1.fill_between(x, yg, yt, alpha=0.07, color=C["gru"])
    ax1.set_ylabel("Price (USD)", fontsize=11)
    ax1.legend(fontsize=10, loc="upper left")

    # Bottom panel: absolute errors
    lstm_err = np.abs(yl - yt)
    gru_err  = np.abs(yg - yt)
    ax2.plot(x, lstm_err, color=C["lstm"], lw=1.5, label="LSTM |error|")
    ax2.plot(x, gru_err,  color=C["gru"],  lw=1.5, label="GRU  |error|")
    ax2.set_xlabel("Test-set trading day", fontsize=11)
    ax2.set_ylabel("|Error| (USD)", fontsize=11)
    ax2.legend(fontsize=9)

    fig.tight_layout()
    return fig


# ── 2. RMSE / MAE bar comparison ────────────────────────────────────────────────

def plot_metric_comparison(
    metrics: dict,
    title:   str = "Error Comparison — LSTM vs GRU vs Baseline",
) -> plt.Figure:
    """
    Grouped bar chart comparing RMSE and MAE for LSTM, GRU, and baseline.

    Parameters
    ----------
    metrics : {
        "lstm_rmse": float, "gru_rmse": float, "base_rmse": float,
        "lstm_mae":  float, "gru_mae":  float, "base_mae":  float,
    }
    """
    labels = ["LSTM", "GRU", "Baseline"]
    rmse   = [metrics["lstm_rmse"], metrics["gru_rmse"], metrics.get("base_rmse", np.nan)]
    mae    = [metrics["lstm_mae"],  metrics["gru_mae"],  metrics.get("base_mae",  np.nan)]
    colors = [C["lstm"], C["gru"], C["base"]]

    x  = np.arange(len(labels))
    w  = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, vals, metric_name in [(ax1, rmse, "RMSE (USD)"), (ax2, mae, "MAE (USD)")]:
        bars = ax.bar(x, vals, width=w * 2, color=colors, alpha=0.85, edgecolor="white", lw=1.2)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val * 1.01,
                    f"{val:.4f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel(metric_name, fontsize=11)
        ax.set_title(metric_name)
        ax.set_ylim(0, max(v for v in vals if not np.isnan(v)) * 1.25)

    fig.tight_layout()
    return fig


# ── 3. Regime comparison ─────────────────────────────────────────────────────────

def plot_regime_comparison(
    regime_data: dict,
    beat_rates:  dict | None = None,
    title:       str = "Pre vs Post-Pandemic — Model Performance by Regime",
) -> plt.Figure:
    """
    Compare LSTM and GRU RMSE across pre- and post-pandemic regimes,
    with an optional stacked bar showing beat-baseline frequencies.

    Parameters
    ----------
    regime_data : {
        "LSTM": {"pre": float, "post": float},
        "GRU":  {"pre": float, "post": float},
        "Baseline": {"pre": float, "post": float},   # optional
    }
    beat_rates : {"pre": float (%), "post": float (%)}   # optional
    """
    n_cols = 3 if beat_rates else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # -- Panel 1: RMSE pre-pandemic --
    ax = axes[0]
    for model, color in [("LSTM", C["lstm"]), ("GRU", C["gru"])]:
        val = regime_data[model]["pre"]
        bar = ax.bar(model, val, color=color, alpha=0.85, edgecolor="white", lw=1.2, width=0.5)
        ax.text(bar[0].get_x() + bar[0].get_width() / 2, val * 1.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)
    if "Baseline" in regime_data:
        bval = regime_data["Baseline"]["pre"]
        ax.axhline(bval, color=C["base"], lw=2, ls="--", label=f"Baseline RMSE = {bval:.4f}")
        ax.legend(fontsize=9)
    ax.set_title("Pre-Pandemic RMSE\n(2017–2019  |  low volatility)", color=C["pre"])
    ax.set_ylabel("RMSE (USD)")

    # -- Panel 2: RMSE post-pandemic --
    ax = axes[1]
    for model, color in [("LSTM", C["lstm"]), ("GRU", C["gru"])]:
        val = regime_data[model]["post"]
        bar = ax.bar(model, val, color=color, alpha=0.85, edgecolor="white", lw=1.2, width=0.5)
        ax.text(bar[0].get_x() + bar[0].get_width() / 2, val * 1.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)
    if "Baseline" in regime_data:
        bval = regime_data["Baseline"]["post"]
        ax.axhline(bval, color=C["base"], lw=2, ls="--", label=f"Baseline RMSE = {bval:.4f}")
        ax.legend(fontsize=9)
    ax.set_title("Post-Pandemic RMSE\n(2021–2023  |  high volatility)", color=C["post"])
    ax.set_ylabel("RMSE (USD)")

    # -- Panel 3: Beat-baseline rate --
    if beat_rates and n_cols == 3:
        ax = axes[2]
        cats  = ["Pre-Pandemic\n(low vol)", "Post-Pandemic\n(high vol)"]
        beats = [beat_rates["pre"], beat_rates["post"]]
        loses = [100 - b for b in beats]
        x_b   = np.arange(2)
        ax.bar(x_b, beats, color=C["beat"], alpha=0.88, label="Beats baseline", edgecolor="white")
        ax.bar(x_b, loses, bottom=beats,  color=C["lose"], alpha=0.75,
               label="Loses to baseline", edgecolor="white")
        for xi, (br, lr) in enumerate(zip(beats, loses)):
            ax.text(xi, br / 2,        f"{br:.0f}%", ha="center", fontsize=13, fontweight="bold", color="white")
            ax.text(xi, br + lr / 2,   f"{lr:.0f}%", ha="center", fontsize=13, fontweight="bold", color="white")
        ax.set_xticks(x_b)
        ax.set_xticklabels(cats, fontsize=11)
        ax.set_ylabel("% of all experiments")
        ax.set_title("Win Rate against\nNaive Baseline")
        ax.legend(fontsize=9)

    fig.tight_layout()
    return fig


# ── 4. Error distribution ────────────────────────────────────────────────────────

def plot_error_distribution(
    y_true:  np.ndarray,
    y_lstm:  np.ndarray,
    y_gru:   np.ndarray,
    y_base:  np.ndarray | None = None,
    title:   str = "Error Distribution — LSTM vs GRU",
) -> plt.Figure:
    """
    Overlapping KDE histograms of prediction errors for LSTM and GRU,
    with optional baseline comparison.
    """
    lstm_err = y_true - y_lstm
    gru_err  = y_true - y_gru

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # -- Panel 1: Histogram overlay --
    ax = axes[0]
    ax.hist(lstm_err, bins=40, color=C["lstm"], alpha=0.55, density=True,
            edgecolor="white", label="LSTM errors")
    ax.hist(gru_err,  bins=40, color=C["gru"],  alpha=0.55, density=True,
            edgecolor="white", label="GRU errors")
    if y_base is not None:
        base_err = y_true - y_base
        ax.hist(base_err, bins=40, color=C["base"], alpha=0.35, density=True,
                edgecolor="white", label="Baseline errors")

    for err, color in [(lstm_err, C["lstm"]), (gru_err, C["gru"])]:
        mu, std = err.mean(), err.std()
        xg = np.linspace(err.min(), err.max(), 200)
        ax.plot(xg, stats.norm.pdf(xg, mu, std), color=color, lw=2)

    ax.axvline(0, color="black", lw=1.5, ls="--", label="Zero error")
    ax.set_xlabel("Prediction error (USD)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Error Density — Histogram + KDE")
    ax.legend(fontsize=9)

    # -- Panel 2: Q-Q plots --
    ax = axes[1]
    for err, color, lbl in [
        (lstm_err, C["lstm"], "LSTM"),
        (gru_err,  C["gru"],  "GRU"),
    ]:
        (osm, osr), (slope, intercept, _) = stats.probplot(err)
        ax.scatter(osm, osr, color=color, s=12, alpha=0.5, label=lbl)
        ax.plot(osm, slope * np.array(osm) + intercept, color=color, lw=1.5)
    ax.set_xlabel("Theoretical quantiles", fontsize=11)
    ax.set_ylabel("Sample quantiles", fontsize=11)
    ax.set_title("Q-Q Plot — Normality Check\n(heavy tails → fat-tailed errors)")
    ax.legend(fontsize=9)

    fig.tight_layout()
    return fig


# ── 5. Training history ──────────────────────────────────────────────────────────

def plot_training_history(
    hist_lstm: dict,
    hist_gru:  dict,
    title:     str = "Training History — Loss Convergence",
) -> plt.Figure:
    """Plot train/val loss curves for LSTM and GRU side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, hist, model, color in [
        (ax1, hist_lstm, "LSTM", C["lstm"]),
        (ax2, hist_gru,  "GRU",  C["gru"]),
    ]:
        ax.plot(hist["train"], color=color, lw=2, label="Train loss")
        ax.plot(hist["val"],   color=color, lw=2, ls="--", alpha=0.7, label="Val loss")
        ax.set_title(f"{model} — Loss Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=9)

    fig.tight_layout()
    return fig


# ── 6. Vol × gain scatter ────────────────────────────────────────────────────────

def plot_vol_gain(
    df_res: pd.DataFrame,
    title:  str = "Volatility vs Gain over Baseline",
) -> plt.Figure:
    """
    Scatter plot: x = annualised volatility, y = % gain over baseline.
    Colour encodes regime (pre / post).
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for period, color, marker in [("pre", C["pre"], "o"), ("post", C["post"], "s")]:
        sub = df_res[df_res["period"] == period]
        ax.scatter(
            sub["vol_regime"], sub["gain_pct"],
            color=color, marker=marker, s=80, alpha=0.75,
            edgecolors="white", lw=1.2,
            label=f'{"Pre" if period == "pre" else "Post"}-Pandemic',
        )

    # Trend line
    z  = np.polyfit(df_res["vol_regime"], df_res["gain_pct"], 1)
    xs = np.linspace(df_res["vol_regime"].min() * 0.95,
                     df_res["vol_regime"].max() * 1.05, 100)
    ax.plot(xs, np.poly1d(z)(xs), "k--", lw=2, label="Linear trend")
    ax.axhline(0, color="black", ls="-", lw=1.2)
    ax.set_xlabel("Annualised Volatility (%)", fontsize=11)
    ax.set_ylabel("% Gain over Naive Baseline", fontsize=11)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig
