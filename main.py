"""
SWRO Digital Twin — Phase 1 main pipeline.

Run from the project root:

    python main.py

It will:
    1. Load experimental data from data/experimental_runs.csv
    2. Split into calibration (70 %) and validation (30 %) sets
    3. Fit membrane parameters A and B by least-squares
    4. Predict the validation set
    5. Compute error metrics and KPIs
    6. Save plots to results/figures/
    7. Save metrics tables to results/tables/
"""
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Make src importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ro_model import predict_batch
from src.kpi import compute_all_kpis
from src.calibration import calibrate
from src.validation import compute_metrics


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_FILE = Path('data') / 'experimental_runs.csv'
RESULTS_DIR = Path('results')
FIG_DIR = RESULTS_DIR / 'figures'
TABLE_DIR = RESULTS_DIR / 'tables'
for d in (FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)

A_MEMBRANE = 7.4              # m²
CALIB_FRACTION = 0.7          # 70 % of runs for calibration


# -----------------------------------------------------------------------------
def main():
    print("=" * 64)
    print("  SWRO DIGITAL TWIN  —  PHASE 1 (Simulation Only)")
    print("=" * 64)

    # 1. Load
    print("\n[1/6] Loading experimental data ...")
    df = pd.read_csv(DATA_FILE)
    print(f"      {len(df)} runs loaded from {DATA_FILE}")

    # 2. Split
    print(f"\n[2/6] Splitting into {int(CALIB_FRACTION*100)} % calibration / "
          f"{int((1-CALIB_FRACTION)*100)} % validation ...")
    n_train = int(round(len(df) * CALIB_FRACTION))
    df_train = df.iloc[:n_train].reset_index(drop=True)
    df_test = df.iloc[n_train:].reset_index(drop=True)
    print(f"      calibration runs: {len(df_train)}")
    print(f"      validation runs : {len(df_test)}")

    # 3. Calibrate
    print("\n[3/6] Calibrating membrane parameters A and B ...")
    res = calibrate(df_train, A_MEMBRANE)
    A, B = res['A'], res['B']
    print(f"      A = {A:.4f} L/(m²·h·bar)")
    print(f"      B = {B:.4f} L/(m²·h)")
    print(f"      converged = {res['success']}  |  cost = {res['cost']:.3e}  "
          f"|  iter = {res['n_iter']}")

    # 4. Predict
    print("\n[4/6] Predicting validation set ...")
    pred = predict_batch(df_test, A, B, A_MEMBRANE)
    df_test = df_test.copy()
    df_test['pred_Qp'] = pred['Qp'].values
    df_test['pred_Cp'] = pred['Cp'].values

    # 5. Metrics + KPIs
    print("\n[5/6] Computing validation metrics and KPIs ...")
    m_Qp = compute_metrics(df_test['Q_perm_m3h'], df_test['pred_Qp'], 'Q_perm (m³/h)')
    m_Cp = compute_metrics(df_test['C_perm_ppm'], df_test['pred_Cp'], 'C_perm (ppm)')
    metrics_df = pd.DataFrame([m_Qp, m_Cp])
    print("\n      Validation metrics:")
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(TABLE_DIR / 'validation_metrics.csv', index=False)

    df_kpi = compute_all_kpis(df)
    df_kpi.to_csv(TABLE_DIR / 'kpis.csv', index=False)
    print("\n      KPI summary (mean ± std):")
    for col, label in (('Y_pct', 'Recovery Y     '),
                       ('SR_pct', 'Salt Rejection '),
                       ('SEC_kWh_m3', 'SEC kWh/m³     ')):
        v = df_kpi[col]
        print(f"      {label}: {v.mean():7.2f}  ± {v.std():.2f}")

    # 6. Plots
    print("\n[6/6] Generating plots ...")
    _plot_parity(df_test['Q_perm_m3h'], df_test['pred_Qp'],
                 'Permeate flow', 'Q_p (m³/h)',
                 FIG_DIR / 'parity_Qp.png')
    _plot_parity(df_test['C_perm_ppm'], df_test['pred_Cp'],
                 'Permeate concentration', 'C_p (ppm)',
                 FIG_DIR / 'parity_Cp.png')
    _plot_perf_map(df_kpi, FIG_DIR / 'performance_map.png')

    print(f"\n  Plots saved to {FIG_DIR}/")
    print(f"  Tables saved to {TABLE_DIR}/")
    print("\n" + "=" * 64)
    print("  Pipeline finished successfully.")
    print("=" * 64)


def _plot_parity(measured, predicted, title, unit_label, out_path):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(measured, predicted, s=70, alpha=0.75, edgecolor='k')
    lo = min(measured.min(), predicted.min()) * 0.95
    hi = max(measured.max(), predicted.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], 'k--', label='y = x')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f'Measured {unit_label}')
    ax.set_ylabel(f'Predicted {unit_label}')
    ax.set_title(f'{title}: Predicted vs Measured')
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_perf_map(df_kpi, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(df_kpi['Y_pct'], df_kpi['SEC_kWh_m3'],
                    c=df_kpi['P_feed_bar'], cmap='viridis',
                    s=90, edgecolor='k')
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Feed pressure (bar)')
    ax.set_xlabel('Recovery Y (%)')
    ax.set_ylabel('SEC (kWh/m³)')
    ax.set_title('Performance map: SEC vs Recovery')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


if __name__ == '__main__':
    main()
