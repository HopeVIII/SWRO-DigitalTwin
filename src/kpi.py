"""
KPI module — computes Recovery, Salt Rejection, and Specific Energy
Consumption for measurement and prediction data.
"""
import numpy as np
import pandas as pd


def recovery_ratio(Q_perm, Q_feed):
    """Recovery ratio Y = Qp / Qf  (fraction, 0–1)."""
    return np.asarray(Q_perm) / np.asarray(Q_feed)


def salt_rejection(C_perm, C_feed):
    """Salt rejection SR = 1 − Cp / Cf  (fraction, 0–1)."""
    return 1.0 - np.asarray(C_perm) / np.asarray(C_feed)


def specific_energy_consumption(Power_kW, Q_perm_m3h):
    """SEC (kWh/m³) = Power / Permeate flow."""
    Qp = np.asarray(Q_perm_m3h, dtype=float)
    P = np.asarray(Power_kW, dtype=float)
    out = np.where(Qp > 0, P / Qp, np.nan)
    return out


def compute_all_kpis(df, q_col='Q_perm_m3h', c_col='C_perm_ppm',
                     power_col='Power_kW',
                     y_label='Y_pct', sr_label='SR_pct',
                     sec_label='SEC_kWh_m3'):
    """
    Append Y_pct, SR_pct, SEC_kWh_m3 columns to a DataFrame.

    Works for measured columns (default) or for prediction columns by
    overriding `q_col` and `c_col` (e.g. q_col='pred_Qp').
    """
    out = df.copy()
    out[y_label] = recovery_ratio(out[q_col], out['Q_feed_m3h']) * 100.0
    out[sr_label] = salt_rejection(out[c_col], out['C_feed_ppm']) * 100.0
    out[sec_label] = specific_energy_consumption(out[power_col], out[q_col])
    return out
