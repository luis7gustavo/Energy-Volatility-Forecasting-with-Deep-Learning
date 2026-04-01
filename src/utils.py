"""
utils.py
--------
Reproducibility seeds, serialisation helpers, and miscellaneous utilities.
"""

import os
import pickle
import random
import numpy as np
import torch


# ── Reproducibility ─────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN ops (may slow GPU training slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Serialisation ───────────────────────────────────────────────────────────────

def save_predictions(payload: dict, path: str = "data/predictions.pkl") -> None:
    """
    Persist the prediction payload to a pickle file.

    Expected payload structure
    --------------------------
    {
        "y_true"  : np.ndarray,
        "y_lstm"  : np.ndarray,
        "y_gru"   : np.ndarray,
        "y_base"  : np.ndarray,
        "metrics" : {
            "lstm_rmse": float, "gru_rmse": float, "base_rmse": float,
            "lstm_mae":  float, "gru_mae":  float, "base_mae":  float,
        },
        "regime"  : {
            "LSTM":     {"pre": float, "post": float},
            "GRU":      {"pre": float, "post": float},
            "Baseline": {"pre": float, "post": float},
        },
        "beat_rates" : {"pre": float, "post": float},
        "gain_means" : {"pre": float, "post": float},
        "hypotheses" : dict,  # from evaluate.validate_hypotheses()
    }
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    print(f"[utils] Predictions saved → {path}")


def load_predictions(path: str = "data/predictions.pkl") -> dict:
    """Load and return the prediction payload from a pickle file."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ── Logging helpers ─────────────────────────────────────────────────────────────

def print_section(title: str, width: int = 70) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_experiment_row(
    idx:         int,
    total:       int,
    run_name:    str,
    rmse_model:  float,
    rmse_base:   float,
    gain_pct:    float,
) -> None:
    """Print a single experiment result row to stdout."""
    flag = "BEAT" if gain_pct > 0 else "LOSE"
    print(
        f"  [{idx:2d}/{total}] {run_name:<40} "
        f"Model={rmse_model:.4f}  Base={rmse_base:.4f}  "
        f"Gain={gain_pct:+.1f}%  [{flag}]"
    )
