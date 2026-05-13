"""
Fouling indicator — monitors normalised water flux trend across runs.

Concept
-------
At constant operating conditions (P, T, C_feed), the normalised flux
    Ĵ = Qp / (ΔP_net × TCF)
should stay constant for a clean membrane. A persistent decline in Ĵ
indicates fouling/scaling and triggers a chemical-cleaning (CIP)
recommendation.
"""
import numpy as np
import pandas as pd

from src.ro_model import osmotic_pressure, temperature_correction_factor


def normalized_flux(df):
    """
    Compute a normalised flux indicator for each row.

    Returns a copy of the DataFrame with an added 'Jw_normalized' column.
    """
    out = df.copy()
    pi_f = osmotic_pressure(df['C_feed_ppm'], df['T_C'])
    tcf = temperature_correction_factor(df['T_C'])
    delta_p_net = df['P_feed_bar'] - pi_f
    # Use Qp directly to make this independent of the calibrated A
    out['Jw_normalized'] = df['Q_perm_m3h'] / (delta_p_net * tcf)
    return out


def fouling_status(df_normalized, threshold_pct=10.0):
    """
    Compare current normalised flux to baseline (first run).

    Adds 'decline_pct' and 'status' columns.
    Status thresholds:
        decline < threshold/2  → OK
        decline < threshold    → WARNING
        decline ≥ threshold    → CIP_REQUIRED
    """
    out = df_normalized.copy()
    baseline = df_normalized['Jw_normalized'].iloc[0]
    out['decline_pct'] = (1.0 - df_normalized['Jw_normalized'] / baseline) * 100.0

    def _status(d):
        if d < threshold_pct / 2:
            return 'OK'
        if d < threshold_pct:
            return 'WARNING'
        return 'CIP_REQUIRED'

    out['status'] = out['decline_pct'].apply(_status)
    return out
