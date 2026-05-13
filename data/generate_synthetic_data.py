"""
Generate a synthetic experimental dataset for development and testing.

Realistic parameters chosen to mimic a single 4040 SWRO element
on the Rabigh pilot plant. Replace this CSV with real measurements
once the experimental runs at the plant are performed.
"""
import numpy as np
import pandas as pd
import sys
import os

# Make src importable when run from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ro_model import predict_steady_state


# "Ground-truth" parameters used to synthesise data
A_TRUE = 1.20         # L/(m²·h·bar)
B_TRUE = 0.15         # L/(m²·h)
A_MEMBRANE = 7.4      # m² (typical SW30-4040 element)
ETA_PUMP = 0.75       # pump efficiency

# Operating points: (P_bar, Q_feed_m3h, T_C, C_feed_ppm)
RUNS = [
    (45, 1.0, 25, 35000),
    (50, 1.0, 25, 35000),
    (55, 1.0, 25, 35000),
    (60, 1.0, 25, 35000),
    (65, 1.0, 25, 35000),
    (50, 1.0, 22, 35000),
    (50, 1.0, 28, 35000),
    (50, 1.0, 30, 35000),
    (55, 0.8, 25, 35000),
    (55, 1.2, 25, 35000),
    (55, 1.0, 25, 32000),
    (55, 1.0, 25, 38000),
    (50, 0.9, 24, 36000),
    (58, 1.1, 26, 34000),
    (52, 1.0, 27, 35000),
]


def main():
    np.random.seed(42)
    rows = []
    for i, (P, Q, T, Cf) in enumerate(RUNS, start=1):
        pred = predict_steady_state(P, Q, T, Cf, A_TRUE, B_TRUE, A_MEMBRANE)

        Qp = pred['Qp']
        Cp = pred['Cp']

        # Hydraulic pump power (kW)
        Power = Q * P * 1e5 / 3600.0 / ETA_PUMP / 1000.0

        # Realistic measurement noise
        Qp_meas = Qp * (1 + np.random.normal(0, 0.025))
        Cp_meas = Cp * (1 + np.random.normal(0, 0.05))
        Pw_meas = Power * (1 + np.random.normal(0, 0.02))

        rows.append({
            'Run': i,
            'P_feed_bar': P,
            'Q_feed_m3h': Q,
            'T_C': T,
            'C_feed_ppm': Cf,
            'Q_perm_m3h': round(Qp_meas, 4),
            'C_perm_ppm': round(Cp_meas, 1),
            'Power_kW': round(Pw_meas, 3),
        })

    df = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), 'experimental_runs.csv')
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} runs → {out_path}")
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
