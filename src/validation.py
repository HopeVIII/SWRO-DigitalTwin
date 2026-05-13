"""
Validation — standard error metrics for predicted vs measured outputs.
"""
import numpy as np


def MAE(y_true, y_pred):
    """Mean Absolute Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def RMSE(y_true, y_pred):
    """Root Mean Squared Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def MAPE(y_true, y_pred):
    """Mean Absolute Percentage Error (%)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not mask.any():
        return float('nan')
    return float(100.0 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def R2(y_true, y_pred):
    """Coefficient of determination R²."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return float('nan')
    return float(1.0 - ss_res / ss_tot)


def compute_metrics(measured, predicted, label=''):
    """Return a dict of standard error metrics."""
    return {
        'variable': label,
        'MAE': MAE(measured, predicted),
        'RMSE': RMSE(measured, predicted),
        'MAPE_pct': MAPE(measured, predicted),
        'R2': R2(measured, predicted),
    }
