# SWRO Digital Twin — Phase 1

A Python-based digital twin for the pilot Seawater Reverse Osmosis (SWRO)
plant at the Water Research Center, Rabigh. **Phase 1** implements an
**offline simulation only** — the program reads experimental measurements
from a CSV file, calibrates membrane parameters, predicts performance, and
visualises KPIs in a Streamlit dashboard.

A future Phase 2 will extend the framework to real-time data acquisition
through PLC / SCADA / OPC-UA.

---

## 1. Project structure

```
SWRO_DigitalTwin/
├── data/
│   ├── experimental_runs.csv          # measured runs (sample / real)
│   └── generate_synthetic_data.py     # produces synthetic test data
│
├── src/
│   ├── ro_model.py                    # Solution-Diffusion equations
│   ├── kpi.py                         # Y, SR, SEC calculations
│   ├── calibration.py                 # least-squares fit for A and B
│   ├── validation.py                  # MAE, RMSE, MAPE, R²
│   └── fouling_indicator.py           # normalised flux trend
│
├── results/
│   ├── figures/                       # parity plots, performance maps
│   └── tables/                        # validation_metrics.csv, kpis.csv
│
├── main.py                            # CLI pipeline (load → calibrate → validate → plot)
├── app.py                             # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 2. Installation

Open the project folder in VS Code and from the integrated terminal:

```bash
# (optional but recommended) create a virtual environment
python -m venv .venv
# activate it
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

---

## 3. How to run

### Option A — Full pipeline (command line)

```bash
python main.py
```

This will:
1. load `data/experimental_runs.csv`,
2. split it 70 % / 30 % (calibration / validation),
3. fit the membrane parameters **A** and **B**,
4. predict the validation set,
5. compute KPIs and error metrics,
6. save plots to `results/figures/` and tables to `results/tables/`.

### Option B — Interactive dashboard

```bash
streamlit run app.py
```

Streamlit will open a browser tab (usually
`http://localhost:8501`) with five views:

| Tab               | What it shows                                                   |
| ----------------- | --------------------------------------------------------------- |
| Overview          | Raw data table, dataset stats, average KPIs                     |
| Calibration       | Fit A and B; display optimiser diagnostics                      |
| Validation        | MAE / RMSE / R² + parity plots for Q_p and C_p                  |
| Performance Maps  | Custom operating-point predictor + performance maps             |
| Fouling           | Normalised flux trend with OK / WARNING / CIP_REQUIRED status   |

---

## 4. Replacing the sample data

The included CSV is **synthetic** — generated from the model with realistic
noise. Once you collect real measurements from the Rabigh plant, replace
`data/experimental_runs.csv` (or upload your file via the dashboard).
Keep the same column names:

```
Run, P_feed_bar, Q_feed_m3h, T_C, C_feed_ppm,
Q_perm_m3h, C_perm_ppm, Power_kW
```

To regenerate the synthetic data at any time:

```bash
python data/generate_synthetic_data.py
```

---

## 5. Theory used in the program

**Water flux (Solution-Diffusion):**
$$J_w = A \, (\Delta P - \Delta \pi) \cdot \mathrm{TCF}$$

**Salt flux:**
$$J_s = B \, (C_f - C_p)$$

**Permeate concentration (steady state):**
$$C_p = \frac{B \, C_f}{J_w + B}$$

**Temperature Correction Factor (FilmTec):**
$$\mathrm{TCF} = \exp\!\left[2640 \left(\tfrac{1}{298.15} - \tfrac{1}{T+273.15}\right)\right]$$

**Osmotic pressure (seawater empirical):**
$$\pi \approx 0.7 \cdot \mathrm{TDS}_{(g/L)} \cdot \tfrac{T+273.15}{298.15}\ \text{[bar]}$$

**KPIs:**
- Recovery $Y = Q_p / Q_f$
- Salt rejection $SR = 1 - C_p / C_f$
- Specific Energy Consumption $SEC = P_{\text{pump}} / Q_p$

---

## 6. Limitations of Phase 1

- Offline simulation only — no live data link with the plant.
- Steady-state model only (no dynamic behaviour).
- Membrane parameters assumed time-invariant (fouling tracked indirectly).
- Element-level model (no multi-stage cascade or recovery devices).

These limitations define the scope of Phase 2.
