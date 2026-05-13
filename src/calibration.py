"""
Calibration — extracts the membrane permeability coefficients A and B
from a set of measured runs using non-linear least squares.

Both Qp and Cp residuals are minimised simultaneously, each
normalised by its typical scale so the two channels weigh equally.
"""
import numpy as np
from scipy.optimize import least_squares

from src.ro_model import predict_steady_state


def _residuals(params, df, A_membrane):
    A, B = params
    res = []
    for _, row in df.iterrows():
        pred = predict_steady_state(
            P_feed=row['P_feed_bar'],
            Q_feed=row['Q_feed_m3h'],
            T=row['T_C'],
            C_feed=row['C_feed_ppm'],
            A=A, B=B, A_membrane=A_membrane,
        )
        # Normalised residuals (scale of Qp ≈ 0.1 m³/h, Cp ≈ 100 ppm)
        res.append((pred['Qp'] - row['Q_perm_m3h']) / 0.1)
        res.append((pred['Cp'] - row['C_perm_ppm']) / 100.0)
    return np.array(res)


def calibrate(df_train, A_membrane, A_init=1.0, B_init=0.2):
    """
    Fit membrane parameters A, B to training data.

    Parameters
    ----------
    df_train   : DataFrame with columns
                 P_feed_bar, Q_feed_m3h, T_C, C_feed_ppm,
                 Q_perm_m3h, C_perm_ppm
    A_membrane : float, total membrane area (m²)
    A_init,
    B_init     : initial guesses

    Returns
    -------
    dict with keys: A, B, success, cost, n_iter, message
    """
    result = least_squares(
        _residuals,
        x0=[A_init, B_init],
        args=(df_train, A_membrane),
        bounds=([0.01, 0.001], [10.0, 5.0]),
        method='trf',
    )
    return {
        'A': float(result.x[0]),
        'B': float(result.x[1]),
        'success': bool(result.success),
        'cost': float(result.cost),
        'n_iter': int(result.nfev),
        'message': str(result.message),
    }
