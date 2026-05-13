"""
SWRO Digital Twin — Phase 1 Streamlit dashboard.

Run from the project root:

    streamlit run app.py
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Make src importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ro_model import predict_steady_state, predict_batch
from src.kpi import compute_all_kpis
from src.calibration import calibrate
from src.validation import compute_metrics
from src.fouling_indicator import normalized_flux, fouling_status


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title='SWRO Digital Twin',
    page_icon='💧',
    layout='wide',
)

st.title('💧 SWRO Digital Twin — Phase 1')
st.caption('Pilot SWRO plant performance simulation and analysis · '
           'Water Research Center, Rabigh')

# -----------------------------------------------------------------------------
# Sidebar — configuration
# -----------------------------------------------------------------------------
st.sidebar.header('Configuration')

A_membrane = st.sidebar.number_input(
    'Membrane active area Aₘ (m²)',
    min_value=0.1, value=7.4, step=0.1,
    help='Total active membrane surface area of the RO element(s).',
)

eta_pump = st.sidebar.number_input(
    'Pump efficiency η',
    min_value=0.30, max_value=0.95, value=0.75, step=0.05,
)

calib_fraction = st.sidebar.slider(
    'Calibration fraction',
    min_value=0.5, max_value=0.9, value=0.7, step=0.05,
    help=('Fraction of experimental runs used to FIT the model (training set). '
          'The remaining runs are kept aside to VALIDATE the model on data it '
          'has never seen. A 70 / 30 split is a standard choice in '
          'engineering data analysis.'),
)

st.sidebar.markdown('---')
st.sidebar.subheader('Experimental data')

data_source = st.sidebar.radio(
    'Data source',
    ['Default file (data/experimental_runs.csv)', 'Upload CSV'],
)

if data_source == 'Upload CSV':
    uploaded = st.sidebar.file_uploader('Upload a CSV file', type='csv')
    if uploaded is None:
        st.info('Upload a CSV with columns: Run, P_feed_bar, Q_feed_m3h, '
                'T_C, C_feed_ppm, Q_perm_m3h, C_perm_ppm, Power_kW.')
        st.stop()
    df = pd.read_csv(uploaded)
else:
    default_path = os.path.join('data', 'experimental_runs.csv')
    if not os.path.exists(default_path):
        st.error(f'Default data file not found at {default_path}. '
                 'Run `python data/generate_synthetic_data.py` first, or '
                 'upload your own CSV.')
        st.stop()
    df = pd.read_csv(default_path)


# -----------------------------------------------------------------------------
# Sidebar — project team
# -----------------------------------------------------------------------------
st.sidebar.markdown('---')
st.sidebar.subheader('Project team')
st.sidebar.markdown(
    """
**Students**

- Abdulrahman Ahmed Al-Sharif&nbsp;—&nbsp;`2142272`
- Mohannad Ali Al-Saidi&nbsp;—&nbsp;`2236005`
- Anas Fahd Al-Hazmi&nbsp;—&nbsp;`2237929`
- Ali Saeed Al-Zahrani&nbsp;—&nbsp;`2240672`

**Supervisor**

Prof.&nbsp;Mohammed Anwar
"""
)


# -----------------------------------------------------------------------------
# Helper — store calibration in session_state so it survives reruns
# -----------------------------------------------------------------------------
def _need_calibration():
    return ('A' not in st.session_state) or ('B' not in st.session_state)


# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab_overview, tab_calib, tab_valid, tab_perf, tab_foul = st.tabs([
    '📊 Overview', '🔧 Calibration', '✅ Validation',
    '🗺️ Performance Maps', '⚠️ Fouling',
])


# === Tab 1 — Overview =========================================================
with tab_overview:
    st.subheader('Experimental dataset')
    st.dataframe(df, use_container_width=True, hide_index=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Runs', len(df))
    col2.metric('P_feed (bar)',
                f"{df['P_feed_bar'].min():.0f} – {df['P_feed_bar'].max():.0f}")
    col3.metric('T (°C)',
                f"{df['T_C'].min():.0f} – {df['T_C'].max():.0f}")
    col4.metric('C_feed (ppm)',
                f"{int(df['C_feed_ppm'].min())} – {int(df['C_feed_ppm'].max())}")

    st.markdown('---')
    st.subheader('Measured KPI summary')
    df_kpi_all = compute_all_kpis(df)

    c1, c2, c3 = st.columns(3)
    c1.metric('Average Recovery Y', f"{df_kpi_all['Y_pct'].mean():.1f} %")
    c2.metric('Average Salt Rejection', f"{df_kpi_all['SR_pct'].mean():.2f} %")
    c3.metric('Average SEC', f"{df_kpi_all['SEC_kWh_m3'].mean():.2f} kWh/m³")

    fig = px.scatter(
        df_kpi_all,
        x='P_feed_bar',
        y='Y_pct',
        color='SEC_kWh_m3',
        color_continuous_scale='RdYlGn_r',   # green = low SEC (good), red = high (bad)
        range_color=[df_kpi_all['SEC_kWh_m3'].min(),
                     df_kpi_all['SEC_kWh_m3'].max()],
        hover_data={
            'Run': True,
            'T_C': ':.1f',
            'C_feed_ppm': True,
            'Q_feed_m3h': ':.2f',
            'SR_pct': ':.2f',
            'SEC_kWh_m3': ':.2f',
            'P_feed_bar': False,
            'Y_pct': ':.2f',
        },
        labels={
            'P_feed_bar': 'Feed pressure (bar)',
            'Y_pct': 'Recovery Y (%)',
            'SEC_kWh_m3': 'SEC (kWh/m³)',
            'T_C': 'T (°C)',
            'C_feed_ppm': 'C_feed (ppm)',
            'Q_feed_m3h': 'Q_feed (m³/h)',
            'SR_pct': 'Salt rejection (%)',
            'Run': 'Run #',
        },
        title='Recovery vs Feed Pressure (colour = energy cost)',
    )
    fig.update_traces(marker=dict(size=18, line=dict(width=1.2, color='white')))
    fig.update_layout(
        height=480,
        coloraxis_colorbar=dict(
            title='SEC<br>(kWh/m³)',
            thickness=14,
        ),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        '🟢 Green dots = low energy consumption (efficient).&nbsp;&nbsp;'
        '🔴 Red dots = high energy consumption (costly).&nbsp;&nbsp;'
        'Hover over any point to see all measurements for that run.'
    )


# === Tab 2 — Calibration ======================================================
with tab_calib:
    st.subheader('Membrane parameter calibration')

    n_train = int(round(len(df) * calib_fraction))
    df_train = df.iloc[:n_train].reset_index(drop=True)
    df_test = df.iloc[n_train:].reset_index(drop=True)

    st.markdown(
        f"Using **{len(df_train)} runs** for calibration and "
        f"**{len(df_test)} runs** for validation. "
        f"Adjust the slider in the sidebar to change the split."
    )

    if st.button('Run calibration', type='primary'):
        with st.spinner('Optimising A and B by non-linear least squares ...'):
            result = calibrate(df_train, A_membrane)
        st.session_state['A'] = result['A']
        st.session_state['B'] = result['B']
        st.session_state['calib_result'] = result
        st.session_state['df_train'] = df_train
        st.session_state['df_test'] = df_test
        st.success('Calibration complete ✓')

    if not _need_calibration():
        c1, c2 = st.columns(2)
        c1.metric('Water permeability A',
                  f"{st.session_state['A']:.4f} L/(m²·h·bar)")
        c2.metric('Salt permeability B',
                  f"{st.session_state['B']:.4f} L/(m²·h)")

        with st.expander('Optimiser details'):
            r = st.session_state['calib_result']
            st.write(f"- Converged: `{r['success']}`")
            st.write(f"- Final cost: `{r['cost']:.4e}`")
            st.write(f"- Function evaluations: `{r['n_iter']}`")
            st.write(f"- Status message: _{r['message']}_")


# === Tab 3 — Validation =======================================================
with tab_valid:
    st.subheader('Model validation')

    if _need_calibration():
        st.warning('Run calibration first in the **Calibration** tab.')
    else:
        A = st.session_state['A']
        B = st.session_state['B']
        df_test = st.session_state['df_test']

        preds = predict_batch(df_test, A, B, A_membrane)
        df_test = df_test.copy()
        df_test['pred_Qp'] = preds['Qp'].values
        df_test['pred_Cp'] = preds['Cp'].values

        m_Qp = compute_metrics(df_test['Q_perm_m3h'], df_test['pred_Qp'],
                               'Q_perm (m³/h)')
        m_Cp = compute_metrics(df_test['C_perm_ppm'], df_test['pred_Cp'],
                               'C_perm (ppm)')

        st.markdown('**Error metrics on validation set**')
        st.dataframe(pd.DataFrame([m_Qp, m_Cp]),
                     use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_test['Q_perm_m3h'], y=df_test['pred_Qp'],
                mode='markers', marker=dict(size=14),
                name='Validation runs',
            ))
            lo = min(df_test['Q_perm_m3h'].min(), df_test['pred_Qp'].min()) * 0.95
            hi = max(df_test['Q_perm_m3h'].max(), df_test['pred_Qp'].max()) * 1.05
            fig.add_trace(go.Scatter(
                x=[lo, hi], y=[lo, hi], mode='lines',
                line=dict(dash='dash', color='black'), name='y = x',
            ))
            fig.update_layout(
                title='Q_p: Predicted vs Measured',
                xaxis_title='Measured Q_p (m³/h)',
                yaxis_title='Predicted Q_p (m³/h)',
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_test['C_perm_ppm'], y=df_test['pred_Cp'],
                mode='markers',
                marker=dict(size=14, color='orange'),
                name='Validation runs',
            ))
            lo = min(df_test['C_perm_ppm'].min(), df_test['pred_Cp'].min()) * 0.9
            hi = max(df_test['C_perm_ppm'].max(), df_test['pred_Cp'].max()) * 1.1
            fig.add_trace(go.Scatter(
                x=[lo, hi], y=[lo, hi], mode='lines',
                line=dict(dash='dash', color='black'), name='y = x',
            ))
            fig.update_layout(
                title='C_p: Predicted vs Measured',
                xaxis_title='Measured C_p (ppm)',
                yaxis_title='Predicted C_p (ppm)',
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

        with st.expander('Show validation-set predictions table'):
            st.dataframe(df_test, use_container_width=True, hide_index=True)


# === Tab 4 — Performance Maps =================================================
with tab_perf:
    st.subheader('Performance prediction')

    if _need_calibration():
        st.warning('Run calibration first in the **Calibration** tab.')
    else:
        A = st.session_state['A']
        B = st.session_state['B']

        st.markdown('#### Custom operating point predictor')

        c1, c2, c3, c4 = st.columns(4)
        P_in = c1.number_input('P_feed (bar)', 30.0, 80.0, 55.0, 1.0)
        Q_in = c2.number_input('Q_feed (m³/h)', 0.1, 5.0, 1.0, 0.1)
        T_in = c3.number_input('T (°C)', 15.0, 40.0, 25.0, 0.5)
        C_in = c4.number_input('C_feed (ppm)', 1000, 50000, 35000, 500)

        pred = predict_steady_state(P_in, Q_in, T_in, C_in,
                                    A, B, A_membrane)
        Y = pred['Qp'] / Q_in * 100.0 if Q_in > 0 else 0.0
        Power = Q_in * P_in * 1e5 / 3600.0 / eta_pump / 1000.0
        SEC = Power / pred['Qp'] if pred['Qp'] > 0 else float('nan')

        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Predicted Q_p', f"{pred['Qp']:.3f} m³/h")
        m2.metric('Predicted C_p', f"{pred['Cp']:.0f} ppm")
        m3.metric('Recovery Y', f"{Y:.1f} %")
        m4.metric('SEC', f"{SEC:.2f} kWh/m³")

        if pred['Cp'] <= 500:
            st.success(f"✓ Permeate meets drinking-water standard "
                       f"({pred['Cp']:.0f} ppm < 500 ppm).")
        else:
            st.error(f"✗ Permeate exceeds drinking-water standard "
                     f"({pred['Cp']:.0f} ppm > 500 ppm).")

        st.markdown('---')
        st.markdown('#### Measured performance maps')

        df_kpi = compute_all_kpis(df)
        col1, col2 = st.columns(2)

        with col1:
            fig = px.scatter(
                df_kpi, x='P_feed_bar', y='Q_perm_m3h',
                color='T_C', size='Q_feed_m3h',
                labels={'P_feed_bar': 'Feed pressure (bar)',
                        'Q_perm_m3h': 'Q_p (m³/h)', 'T_C': 'T (°C)'},
                title='Permeate flow vs Feed pressure',
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.scatter(
                df_kpi, x='Y_pct', y='SEC_kWh_m3',
                color='P_feed_bar', size='Q_feed_m3h',
                labels={'Y_pct': 'Recovery Y (%)',
                        'SEC_kWh_m3': 'SEC (kWh/m³)',
                        'P_feed_bar': 'P (bar)'},
                title='SEC vs Recovery',
            )
            st.plotly_chart(fig, use_container_width=True)


# === Tab 5 — Fouling ==========================================================
with tab_foul:
    st.subheader('Fouling indicator — normalised flux trend')

    st.markdown(
        'Tracks the decline of the **normalised water flux** '
        '`Ĵ = Q_p / (ΔP_net × TCF)` relative to the baseline (Run #1). '
        'A drop greater than the chosen threshold flags the membrane for '
        'a Chemical-Cleaning (CIP) procedure.'
    )

    threshold = st.slider('CIP-required threshold (% decline)',
                          min_value=5.0, max_value=25.0, value=10.0, step=1.0)

    df_norm = normalized_flux(df)
    df_foul = fouling_status(df_norm, threshold_pct=threshold)

    color_map = {'OK': 'green', 'WARNING': 'orange', 'CIP_REQUIRED': 'red'}

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_foul['Run'],
        y=df_foul['Jw_normalized'],
        mode='lines+markers',
        marker=dict(size=14,
                    color=[color_map[s] for s in df_foul['status']],
                    line=dict(color='black', width=1)),
        line=dict(color='lightgray'),
        text=df_foul['status'],
        hovertemplate=('Run %{x}<br>'
                       'Ĵ = %{y:.5f}<br>'
                       'Status: %{text}<extra></extra>'),
        name='Normalised flux',
    ))
    fig.update_layout(
        xaxis_title='Run #',
        yaxis_title='Normalised flux Ĵ',
        title='Normalised water flux trend',
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('**Status table**')
    st.dataframe(
        df_foul[['Run', 'P_feed_bar', 'T_C', 'C_feed_ppm',
                 'Q_perm_m3h', 'Jw_normalized',
                 'decline_pct', 'status']],
        use_container_width=True, hide_index=True,
    )

    # Status legend
    st.markdown(
        '<div style="display:flex;gap:1.5rem;margin-top:1rem;">'
        '<span>🟢 OK — clean operation</span>'
        '<span>🟠 WARNING — monitor closely</span>'
        '<span>🔴 CIP_REQUIRED — schedule cleaning</span>'
        '</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
st.markdown('---')
st.caption(
    'Phase 1 implementation — offline simulation only. '
    'Phase 2 will extend the framework with real-time data acquisition via '
    'PLC / SCADA / OPC-UA.'
)
