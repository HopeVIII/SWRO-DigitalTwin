"""
RO Model — Solution-Diffusion equations for SWRO performance prediction.

Implements steady-state prediction of:
    - water flux        Jw
    - permeate flow     Qp
    - permeate TDS      Cp

given feed conditions (P, Q, T, C_feed) and membrane parameters (A, B, area).

References
----------
- Lonsdale, H. K. (1965). Transport properties of cellulose acetate
  osmotic membranes. J. Appl. Polym. Sci.
- DuPont (2023). FilmTec Reverse Osmosis Membranes Technical Manual.
"""
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Auxiliary physical correlations
# -----------------------------------------------------------------------------
def osmotic_pressure(TDS_ppm, T_C):
    """
    Osmotic pressure of a saline solution (bar).

    Empirical seawater correlation:
        π_25 ≈ 0.7 × TDS (g/L)
    scaled linearly with absolute temperature.
    """
    TDS_gL = np.asarray(TDS_ppm) / 1000.0
    pi_25 = 0.7 * TDS_gL                       # bar at 25 °C
    return pi_25 * (np.asarray(T_C) + 273.15) / 298.15


def temperature_correction_factor(T_C):
    """
    Temperature Correction Factor (TCF) for membrane permeability.

        TCF = exp[2640 × (1/298.15 − 1/(T+273.15))]

    Source: FilmTec Technical Manual, Section 3.13.
    """
    T_K = np.asarray(T_C) + 273.15
    return np.exp(2640.0 * (1.0 / 298.15 - 1.0 / T_K))


# -----------------------------------------------------------------------------
# Steady-state prediction
# -----------------------------------------------------------------------------
def predict_steady_state(P_feed, Q_feed, T, C_feed,
                         A, B, A_membrane, n_iter=3):
    """
    Predict steady-state RO performance for a single operating point.

    Parameters
    ----------
    P_feed : float        Feed pressure (bar)
    Q_feed : float        Feed flow rate (m³/h)   [not used in flux calc;
                          kept for interface uniformity]
    T : float             Feed temperature (°C)
    C_feed : float        Feed TDS (ppm)
    A : float             Water permeability coefficient (L/m²·h·bar)
    B : float             Salt permeability coefficient (L/m²·h)
    A_membrane : float    Total active membrane area (m²)
    n_iter : int          Inner iterations to converge Cp ↔ π_p coupling

    Returns
    -------
    dict with keys: Jw, Qp, Cp, pi_feed, pi_perm, TCF
    """
    pi_f = osmotic_pressure(C_feed, T)
    tcf = temperature_correction_factor(T)

    # Initial guess (ignore permeate osmotic pressure)
    Cp = 0.0
    pi_p = 0.0

    Jw, Qp = 0.0, 0.0
    for _ in range(n_iter):
        delta_pi = pi_f - pi_p
        Jw = A * (P_feed - delta_pi) * tcf                     # L/(m²·h)
        if Jw <= 0:
            # Operating below osmotic threshold → no permeation
            return {'Jw': 0.0, 'Qp': 0.0, 'Cp': float(C_feed),
                    'pi_feed': float(pi_f), 'pi_perm': 0.0,
                    'TCF': float(tcf)}
        Qp = Jw * A_membrane / 1000.0                          # m³/h
        Cp = B * C_feed / (Jw + B)                             # ppm
        pi_p = osmotic_pressure(Cp, T)

    return {
        'Jw': float(Jw),
        'Qp': float(Qp),
        'Cp': float(Cp),
        'pi_feed': float(pi_f),
        'pi_perm': float(pi_p),
        'TCF': float(tcf),
    }


def predict_batch(df, A, B, A_membrane):
    """
    Apply `predict_steady_state` row-by-row over a DataFrame.

    Required columns: P_feed_bar, Q_feed_m3h, T_C, C_feed_ppm
    """
    preds = []
    for _, row in df.iterrows():
        p = predict_steady_state(
            P_feed=row['P_feed_bar'],
            Q_feed=row['Q_feed_m3h'],
            T=row['T_C'],
            C_feed=row['C_feed_ppm'],
            A=A, B=B, A_membrane=A_membrane,
        )
        preds.append(p)
    return pd.DataFrame(preds)
