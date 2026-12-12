"""Streamlit Dashboard for Smart Room Occupancy Estimation (Kelompok X3).

Hybrid Intelligent System: GA -> PSO -> RNN -> Fuzzy Logic (Mamdani) -> Streamlit
Course: TE2514031 - Kecerdasan Buatan | Kelas X | Institut Teknologi Kalimantan
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.config import ARTIFACTS_DIR, N_CLASSES, PROJECT_INFO, SENSOR_GROUPS
from src.fuzzy_hvac import (
    CO2_MF,
    CO2_U,
    HVAC_GUIDANCE,
    HVAC_ORDER,
    OCC_MF,
    OCC_U,
    OUT_MF,
    OUT_U,
    RULES,
    fuzzy_decision,
)
from src.hybrid_pipeline import hybrid_predict_batch, hybrid_predict_window
from src.rnn_model import build_rnn
from src.room_visualization import room_figure
from src.comparison_dashboard import show_sensor_comparison

st.set_page_config(
    page_title="Smart Room Occupancy – Kelompok X3",
    page_icon="🏢",
    layout="wide",
)

# Subtle clean UI polish
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .hvac-banner {
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .pipeline-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #F8FAFC;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        font-family: monospace;
        font-size: 0.95rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .st-key-room_inspector [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }
    .st-key-room_inspector [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 18rem;
        min-width: 0;
    }
    .st-key-room_inspector [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
        flex-grow: 1.2;
    }
    .room-plan {
        display: grid;
        grid-template-areas: "wall wall" "desk3 desk4" "center center" "desk1 desk2" "door door";
        grid-template-columns: repeat(2, minmax(0, 1fr));
        grid-template-rows: auto 1fr auto 1fr auto;
        align-items: center;
        gap: .65rem 1rem;
        aspect-ratio: 4.6 / 6;
        max-width: 30rem;
        padding: 0 .75rem;
        border: 2px solid #64748B;
        background: #FFFFFF;
        color: #0F172A;
        box-sizing: border-box;
        position: relative;
    }
    .room-plan::after {
        content: "";
        position: absolute;
        bottom: -2px;
        left: calc(50% - 1.25rem);
        width: 2.5rem;
        border-bottom: 2px dashed #FFFFFF;
    }
    .room-node {
        padding: .35rem .5rem;
        border: 1px solid #94A3B8;
        background: #F8FAFC;
        font-size: .875rem;
        line-height: 1.45;
        font-variant-numeric: tabular-nums;
    }
    .room-node[aria-current="true"] {
        outline: 2px solid #2563EB;
        outline-offset: 1px;
        background: #EFF6FF;
    }
    .room-node--wall, .room-node--center, .room-node--door { justify-self: center; }
    .room-node--wall { align-self: start; border-top: 0; }
    .room-node--door { align-self: end; border-bottom: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained hybrid AI model and artifacts...")
def load_artifacts():
    results_path = ARTIFACTS_DIR / "results.json"
    if not results_path.exists():
        st.error(
            "Artifacts not found in `artifacts/`. Please run `python train_pipeline.py` first."
        )
        st.stop()

    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    # Load scaler with JSON fallback for cross-version safety
    scaler = None
    scaler_params = None
    scaler_json = ARTIFACTS_DIR / "scaler_params.json"
    if scaler_json.exists():
        with open(scaler_json, "r", encoding="utf-8") as f:
            scaler_params = json.load(f)
    scaler_joblib = ARTIFACTS_DIR / "scaler.joblib"
    if scaler_joblib.exists():
        try:
            scaler = joblib.load(scaler_joblib)
        except Exception:
            scaler = None

    # Load Keras model with portable .npz weights fallback
    from tensorflow import keras

    model_path = ARTIFACTS_DIR / "model_final.keras"
    weights_npz = ARTIFACTS_DIR / "model_weights.npz"
    model = None
    try:
        model = keras.models.load_model(model_path, compile=False)
    except Exception:
        hp = results["final_hp"]
        model = build_rnn(
            n_feat=len(results["selected"]),
            seq_len=int(hp["seq_len"]),
            units=int(hp["units"]),
            dropout=float(hp["dropout"]),
            lr=float(hp["lr"]),
            n_classes=N_CLASSES,
        )
        if weights_npz.exists():
            npz = np.load(weights_npz)
            model.set_weights([npz[k] for k in npz.files])

    data_df = pd.read_csv(ARTIFACTS_DIR / "data_clean.csv")
    data_df["datetime"] = pd.to_datetime(
        data_df["Date"].astype(str) + " " + data_df["Time"].astype(str)
    )

    sample_csv_bytes = (ARTIFACTS_DIR / "sample_input.csv").read_bytes()
    test_pred_path = ARTIFACTS_DIR / "test_predictions.csv"
    test_pred_df = pd.read_csv(test_pred_path) if test_pred_path.exists() else None

    return model, scaler, scaler_params, results, data_df, sample_csv_bytes, test_pred_df


model, scaler, scaler_params, R, data_df, sample_csv_bytes, test_pred_df = load_artifacts()
FEATS = R["features"]
SEL = R["selected"]
HP = R["final_hp"]
TARGET = R["target"]
SEQ_LEN = int(HP["seq_len"])
INFO = R.get("project_info", PROJECT_INFO)
GA_REVISION = R.get("ga_revision")
REVISION_REQUIRED = "Run `python train_pipeline.py` and restart the app to load the revised GA artifacts."

# The UCI description specifies sound as microphone voltage and gives no unit for CO₂ slope.
CHANNELS = {
    "Temp": ("Temperature", "°C", ".2f"),
    "Light": ("Light", "lux", ".1f"),
    "Sound": ("Sound", "V", ".3f"),
    "CO2": ("CO₂", "ppm", ".1f"),
    "CO2_Slope": ("CO₂ slope (derived)", "", ".5g"),
    "PIR": ("PIR motion", "", ""),
}


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🏢 Smart Room Occupancy")
st.sidebar.caption(f"{INFO['group']} · {INFO['class_name']} · {INFO['course']}")

PAGES = [
    "Project Overview",
    "Dataset Explorer",
    "GA Optimization",
    "PSO Optimization",
    "Neural Network (RNN)",
    "Fuzzy Inference (HVAC)",
    "Prediction / Simulation",
    "Model Comparison (A–E)",
]
page = st.sidebar.radio("Navigation", PAGES, index=0)

st.sidebar.divider()
st.sidebar.markdown("**Final Hybrid Configuration**")
st.sidebar.markdown(
    f"- **Sensors (GA):** `{len(SEL)}/{len(FEATS)}`\n"
    f"- **RNN Units:** `{HP['units']}` | **Window:** `{SEQ_LEN}`\n"
    f"- **Test Accuracy:** `{R['test_metrics']['accuracy']*100:.2f}%`\n"
    f"- **Test Macro-F1:** `{R['test_metrics']['f1_macro']:.4f}`\n"
    f"- **HVAC Agreement:** `{R['model_e']['label_agreement_pct']:.1f}%`"
)
st.sidebar.divider()
st.sidebar.caption("Institut Teknologi Kalimantan (ITK)\nGasal 2026/2027")
if R.get("fast_mode"):
    if (ARTIFACTS_DIR / "sensor_comparison.json").is_file():
        st.sidebar.warning("Model deployment: fast training. Hasil eksperimen revisi tersedia terpisah di Model Comparison; budget-nya tercantum pada panel perbandingan.")
    else:
        st.sidebar.warning("Loaded model: fast training run. Full training results have not been loaded.")
else:
    st.sidebar.caption("Loaded model: full training budget.")


# ---------------------------------------------------------------------------
# Helpers for Plots
# ---------------------------------------------------------------------------
def _channel_label(feature: str) -> str:
    node, kind = feature.split("_", 1)
    label, unit, _ = CHANNELS[kind]
    return f"{node} {label}" + (f" ({unit})" if unit else "")


def _motion_state(value: float) -> str:
    return "Motion detected" if value == 1 else "No motion detected"


def _channel_reading(feature: str, value: float) -> str:
    _, kind = feature.split("_", 1)
    if kind == "PIR":
        return _motion_state(value)
    _, unit, fmt = CHANNELS[kind]
    reading = format(value, fmt)
    return f"{reading} {unit}" if unit else reading


def _room_plan(vals: dict[str, float], selected: str) -> str:
    def node(area: str, sensor: str, location: str, readings: list[str]) -> str:
        current = ' aria-current="true"' if selected.startswith(f"{sensor}_") else ""
        return (
            f'<div class="room-node room-node--{area}" style="grid-area:{area}"{current}>'
            f"<strong>{sensor} · {location}</strong><br>{'<br>'.join(readings)}</div>"
        )

    def reading(feature: str) -> str:
        return _channel_reading(feature, vals[feature])

    def desk(i: int) -> str:
        sensor = f"S{i}"
        return node(
            f"desk{i}", sensor, f"Desk {i}",
            [f"{kind}: {reading(f'{sensor}_{kind}')}" for kind in ("Temp", "Light", "Sound")],
        )

    nodes = [
        node("wall", "S7", "Top wall", [f"PIR: {reading('S7_PIR')}"]),
        desk(3),
        desk(4),
        node("center", "S5", "Center", [
            f"CO₂: {reading('S5_CO2')}",
            f"Derived slope: {reading('S5_CO2_Slope')}",
        ]),
        desk(1),
        desk(2),
        node("door", "S6", "By door", [f"PIR: {reading('S6_PIR')}"]),
    ]
    return '<div class="room-plan" role="group" aria-label="Lab floor plan, 4.6 by 6 meters">' + "".join(nodes) + "</div>"


def _sensor_distribution(feature: str, live_value: float, by_occupancy: list[dict]) -> go.Figure:
    classes = [str(i) for i in range(len(by_occupancy))]
    counts = [row["n"] for row in by_occupancy]
    fig = go.Figure()
    if feature.endswith("_PIR"):
        fig.add_bar(
            x=classes,
            y=[row["active_rate"] for row in by_occupancy],
            customdata=counts,
            marker_color="#2563EB",
            texttemplate="%{y:.0%}",
            textposition="auto",
            hovertemplate="Occupancy: %{x}<br>Active: %{y:.1%}<br>Training readings: %{customdata}<extra></extra>",
        )
        fig.update_yaxes(title="P(active)", tickformat=".0%", range=[0, 1])
    else:
        minima = [row["min"] for row in by_occupancy]
        maxima = [row["max"] for row in by_occupancy]
        fig.add_box(
            x=classes,
            q1=[row["q1"] for row in by_occupancy],
            median=[row["median"] for row in by_occupancy],
            q3=[row["q3"] for row in by_occupancy],
            lowerfence=minima,
            upperfence=maxima,
            text=[f"{count:,} training readings" for count in counts],
            name="Training distribution",
            marker_color="#2563EB",
            boxpoints=False,
        )
        fig.add_hline(y=live_value, line_color="#0F172A", line_dash="dash", line_width=2)
        lower = min(live_value, min(minima))
        upper = max(live_value, max(maxima))
        padding = (upper - lower) * 0.05
        if padding:
            fig.update_yaxes(range=[lower - padding, upper + padding])
        kind = feature.split("_", 1)[1]
        label, unit, _ = CHANNELS[kind]
        fig.update_yaxes(title=f"{label} ({unit})" if unit else label)
    fig.update_xaxes(
        title="Recorded occupancy (people)",
        type="category",
        tickvals=classes,
        ticktext=[f"{occupancy}<br>n={n:,}" for occupancy, n in zip(classes, counts)],
        fixedrange=True,
        automargin=True,
    )
    fig.update_yaxes(fixedrange=True, automargin=True)
    fig.update_layout(height=360, showlegend=False, margin=dict(l=10, r=12, t=15, b=20))
    return fig


def _show_room_inspector(vals: dict[str, float], prediction: dict) -> None:
    with st.container(key="room_inspector"):
        channel = st.selectbox(
            "Sensor channel to inspect", FEATS, index=FEATS.index("S5_CO2"), format_func=_channel_label,
            help="Memilih kanal untuk disorot pada denah dan grafik distribusi training. Pilihan ini tidak mengubah input sensor atau kanal hasil GA.",
        )
        plan, graph = st.columns([1, 1.2])
        with plan:
            st.markdown("#### Lab sensor layout")
            st.markdown(
                "4.6 m × 6 m · "
                "[Original lab plan (IIIT Hyderabad)](https://spcrc.iiit.ac.in/blog/img/post/8_dataset_occupancy/occupancy.png)"
            )
            view = st.radio("Room view", ["3D", "2D"], horizontal=True)
            if view == "3D":
                st.plotly_chart(room_figure(vals, channel, SEL, prediction), width="stretch", key="room_3d")
                st.caption("Drag to rotate; scroll to zoom. People show the predicted count, not measured locations. Heights are illustrative. HVAC is a recommendation, not measured cooling.")
            else:
                st.html(_room_plan(vals, channel))
        with graph:
            st.markdown("#### Training readings by recorded occupancy")
            live_reading = _channel_reading(channel, vals[channel])
            live_line = "" if channel.endswith("_PIR") or GA_REVISION is None else " (dashed line)"
            model_use = "Used by the occupancy model" if channel in SEL else "Not used by the occupancy model"
            if channel == "S5_CO2":
                model_use += " · Used directly by HVAC"
            st.caption(f"Current {_channel_label(channel)} reading: **{live_reading}**{live_line} · {model_use}")
            if GA_REVISION is None:
                st.info(REVISION_REQUIRED)
            else:
                by_occupancy = GA_REVISION["sensor_profile"][channel]["by_occupancy"]
                if channel.endswith("_PIR"):
                    st.caption("Each bar shows the share of training readings with motion detected.")
                else:
                    st.caption("Boxes span the middle 50%, with a median line and min–max whiskers.")
                st.plotly_chart(
                    _sensor_distribution(channel, vals[channel], by_occupancy),
                    width="stretch",
                    config={"displayModeBar": False},
                )


def plot_defuzzification(fz: dict, occ: float, co2: float) -> go.Figure:
    fig = go.Figure()
    colors = {"Minimum": "#10B981", "Low": "#3B82F6", "Medium": "#F59E0B", "High": "#EF4444"}
    for name, fn in OUT_MF.items():
        fig.add_trace(
            go.Scatter(
                x=OUT_U,
                y=fn(OUT_U),
                mode="lines",
                name=f"MF: {name}",
                line=dict(width=1.5, dash="dot", color=colors[name]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=OUT_U,
            y=fz["aggregate"],
            fill="tozeroy",
            mode="lines",
            name="Aggregated Output",
            line=dict(color="#1D4ED8", width=2.5),
            fillcolor="rgba(37, 99, 235, 0.30)",
        )
    )
    fig.add_vline(
        x=fz["score"],
        line_dash="dash",
        line_color="#0F172A",
        line_width=2.5,
        annotation_text=f"Centroid = {fz['score']:.1f} ({fz['label']})",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Mamdani Aggregation & Centroid Defuzzification (Occ={occ:.2f}, CO2={co2:.0f} ppm)",
        xaxis_title="HVAC Intensity Score (0 – 100)",
        yaxis_title="Membership Degree (μ)",
        yaxis=dict(range=[0, 1.08]),
        height=360,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
    )
    return fig


# ---------------------------------------------------------------------------
# PAGE 1: PROJECT OVERVIEW
# ---------------------------------------------------------------------------
if page == "Project Overview":
    st.title(INFO["title"])
    st.caption(f"{INFO['subtitle']} | {INFO['course']} ({INFO['semester']})")

    st.markdown(
        """
        <div class="pipeline-box">
            UCI Dataset (ID 864)  ──▶  Preprocessing & Blocked Split  ──▶  GA (Sensor Selection)
            ──▶  PSO (RNN Hyperparameters)  ──▶  SimpleRNN (0–3 Occupants)
            ──▶  Fuzzy Mamdani (HVAC Level)  ──▶  Streamlit Dashboard
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dataset Rows", f"{R['dataset_profile']['rows']:,}", "16 non-intrusive sensors")
    k2.metric("GA Selected Sensors", f"{len(SEL)} / {len(FEATS)}", f"{(1 - len(SEL)/len(FEATS))*100:.1f}% reduction")
    k3.metric("Test Macro-F1 (Model D)", f"{R['test_metrics']['f1_macro']:.4f}", f"Acc: {R['test_metrics']['accuracy']*100:.2f}%")
    k4.metric("HVAC Agreement (Model E)", f"{R['model_e']['label_agreement_pct']:.1f}%", f"±1 Level: {R['model_e']['within_one_level_pct']:.1f}%")
    st.caption(
        "Cara membaca: GA memilih kanal, PSO mencari pengaturan RNN, lalu fuzzy mengubah prediksi menjadi saran HVAC. "
        "Reduction menunjukkan pengurangan jumlah kanal input; Macro-F1 merangkum kinerja dengan bobot sama untuk setiap kelas."
    )

    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.subheader("Problem Statement & Motivation")
        st.markdown(
            """
            Smart buildings waste substantial energy when Heating, Ventilation, and Air Conditioning (**HVAC**)
            systems run on static schedules regardless of actual occupancy — over-cooling empty rooms or
            under-ventilating crowded spaces. Camera-based counters solve occupancy detection but raise
            **privacy concerns**.

            This project builds a **privacy-preserving Hybrid Intelligent System** that:
            1. Estimates room occupancy (**0 to 3 occupants**) from environmental sensors (*Temperature, Light, Sound, CO₂, PIR*).
            2. Uses a **Genetic Algorithm (GA)** to eliminate redundant sensors while preserving predictive accuracy.
            3. Uses **Particle Swarm Optimization (PSO)** to tune **SimpleRNN** hyperparameters automatically.
            4. Converts probabilistic occupancy estimates and live CO₂ levels into interpretable **HVAC control recommendations**
               (*Minimum, Low, Medium, High*) via a **Mamdani Fuzzy Inference System**.
            """
        )

        st.subheader("Hybrid Architecture Roles")
        arch_df = pd.DataFrame(
            [
                {"Stage": "1. Preprocessing", "Method": "Blocked Chronological Split + StandardScaler", "Role": "Prevents time-series leakage across train/val/test & handles 17.9x class imbalance via class weights."},
                {"Stage": "2. Feature Selection", "Method": "Genetic Algorithm (Binary Chromosome)", "Role": f"Selects {len(SEL)}/{len(FEATS)} channels using validation Macro-F1 and the GA objective."},
                {"Stage": "3. Hyperparameter Tuning", "Method": "Particle Swarm Optimization (5D Swarm)", "Role": "Optimizes learning rate, RNN units, dropout, window length, and batch size."},
                {"Stage": "4. Prediction Engine", "Method": "SimpleRNN (Sequence Classifier)", "Role": "Learns temporal sensor dynamics to predict occupancy probabilities p(0..3) and expected count."},
                {"Stage": "5. Decision Layer", "Method": "Mamdani Fuzzy Logic (Centroid)", "Role": "Maps expected occupancy & CO₂ (ppm) to HVAC levels: Minimum, Low, Medium, High."},
            ]
        )
        st.dataframe(arch_df, width="stretch", hide_index=True)

    with col_right:
        st.subheader("Team & Course Information")
        st.markdown(
            f"""
            - **Institution:** {INFO['institution']}
            - **Course:** {INFO['course']} ({INFO['class_name']})
            - **Lecturer:** {INFO['lecturer']}
            - **Group:** {INFO['group']}
            - **Dataset:** [{INFO['dataset_name']}]({INFO['dataset_url']})
            """
        )
        members_df = pd.DataFrame(INFO["members"]).rename(columns={"nim": "NIM", "name": "Member Name"})
        st.dataframe(members_df, width="stretch", hide_index=True)

        st.subheader("Sensor Modalities (UCI ID 864)")
        mod_rows = [{"Modality": k, "Sensors": ", ".join(v), "Count": len(v)} for k, v in SENSOR_GROUPS.items()]
        st.dataframe(pd.DataFrame(mod_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: DATASET EXPLORER
# ---------------------------------------------------------------------------
elif page == "Dataset Explorer":
    st.title("Dataset Explorer & Sensor Trends")
    prof = R["dataset_profile"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Samples", f"{prof['rows']:,}")
    c2.metric("Sensor Features", f"{prof['n_features']}")
    c3.metric("Missing Values", f"{prof['missing_values']}")
    c4.metric("Median Interval", f"{prof['median_interval_sec']:.0f} sec")
    c5.metric("Imbalance Ratio", f"{prof['imbalance_ratio']:.1f}x")
    st.caption(
        "Ringkasan ini dihitung dari seluruh dataset bersih. Imbalance Ratio membandingkan jumlah sampel kelas terbesar "
        "dengan terkecil; semakin besar nilainya, semakin tidak seimbang datanya."
    )

    st.info(
        f"**Recording Period:** `{prof['start_time']}` → `{prof['end_time']}` · "
        f"**Duplicate Timestamps:** `{prof['duplicate_timestamps']}` · "
        f"**Gaps > 5 min:** `{prof['gaps_over_5min']}` · "
        f"**Identical Sensor Rows Retained:** `{prof['identical_sensor_rows']}` "
        "(retained to preserve continuous time-series windows)."
    )

    tab_dist, tab_trends, tab_corr, tab_split, tab_stats = st.tabs(
        ["Target Distribution", "Sensor Trends", "Correlation Matrix", "Chronological Split", "Descriptive Stats"]
    )

    with tab_dist:
        vc = data_df[TARGET].value_counts().sort_index().reset_index()
        vc.columns = ["Occupancy", "Count"]
        vc["Percentage"] = (vc["Count"] / len(data_df) * 100).round(2)

        col1, col2 = st.columns(2)
        with col1:
            fig_bar = px.bar(
                vc,
                x="Occupancy",
                y="Count",
                text=vc["Percentage"].apply(lambda v: f"{v:.2f}%"),
                color="Occupancy",
                color_continuous_scale="Blues",
                title="Target Class Distribution (Severe 17.9x Imbalance)",
            )
            fig_bar.update_layout(xaxis=dict(dtick=1), height=380, showlegend=False)
            st.plotly_chart(fig_bar, width="stretch")
        with col2:
            fig_box = px.box(
                data_df,
                x=TARGET,
                y="S5_CO2",
                color=data_df[TARGET].astype(str),
                title="CO₂ Concentration (ppm) by Room Occupancy Count",
                labels={TARGET: "Occupants", "S5_CO2": "CO₂ (ppm)"},
            )
            fig_box.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_box, width="stretch")

        st.warning(
            "**Evaluation Implication:** Class 0 accounts for **81.23%** of all samples. "
            "A naive classifier always predicting 0 achieves 81.2% accuracy with only ~0.22 macro-F1. "
            "Therefore, **Macro-F1** and **per-class Precision/Recall** are our primary evaluation metrics."
        )

    with tab_trends:
        st.subheader("Interactive Sensor Trends & Occupancy Timeline")
        selected_sensors = st.multiselect(
            "Select sensors to visualize alongside Room Occupancy Count",
            options=FEATS,
            default=["S1_Temp", "S1_Light", "S1_Sound", "S5_CO2"],
            help="Hanya memilih kanal yang digambar. Tidak mengubah sensor yang digunakan model atau hasil training.",
        )
        max_idx = len(data_df) - 1
        start_i, end_i = st.slider(
            "Sample Index Window (chronological order)",
            min_value=0,
            max_value=max_idx,
            value=(0, min(2500, max_idx)),
            step=100,
            help="Pilih indeks awal dan akhir baris untuk grafik; kedua ujung termasuk. KPI dataset tetap memakai seluruh data.",
        )
        sub = data_df.iloc[start_i:end_i + 1]
        if selected_sensors:
            plot_cols = selected_sensors + [TARGET]
            fig_t = make_subplots(
                rows=len(plot_cols),
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=plot_cols,
            )
            for row_idx, col_name in enumerate(plot_cols, start=1):
                color = "#EF4444" if col_name == TARGET else "#2563EB"
                fig_t.add_trace(
                    go.Scatter(
                        x=sub["datetime"],
                        y=sub[col_name],
                        mode="lines",
                        name=col_name,
                        line=dict(width=1.4, color=color),
                    ),
                    row=row_idx,
                    col=1,
                )
            fig_t.update_layout(height=200 * len(plot_cols), showlegend=False, margin=dict(t=40, b=30))
            st.plotly_chart(fig_t, width="stretch")

    with tab_corr:
        corr = data_df[FEATS + [TARGET]].corr()
        col1, col2 = st.columns([1.4, 1])
        with col1:
            fig_hm = px.imshow(
                corr.round(2),
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title="Sensor & Target Pearson Correlation Heatmap",
            )
            fig_hm.update_layout(height=540)
            st.plotly_chart(fig_hm, width="stretch")
        with col2:
            target_corr = corr[TARGET].drop(TARGET).sort_values(ascending=True).reset_index()
            target_corr.columns = ["Sensor", "Correlation"]
            fig_tc = px.bar(
                target_corr,
                x="Correlation",
                y="Sensor",
                orientation="h",
                color="Correlation",
                color_continuous_scale="Blues",
                title="Feature Correlation with Occupancy Count",
            )
            fig_tc.update_layout(height=540, showlegend=False)
            st.plotly_chart(fig_tc, width="stretch")

    with tab_split:
        st.subheader(f"Gap-Aware Blocked Chronological Split (N_BLOCKS = {R['n_blocks']})")
        st.markdown(
            """
            A naive chronological 70/15/15 split places **100% Class 0 (empty room)** into the test set because
            occupancy events occur on specific recording days (`Dec 22`, `Dec 23`, `Jan 10`).
            To prevent data leakage **while ensuring every class is represented in train, val, and test**,
            we partition the timeline into chronological blocks (70% train → 15% val → 15% test within each block)
            and strictly prohibit RNN sequence windows from crossing block boundaries or >5-minute recording gaps.
            """
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Naive 70/15/15 Chronological Split (Fails on Test)**")
            pure_rows = []
            for sp, info in R["pure_split_diagnostic"].items():
                row = {"Split": sp.upper(), "Total": info["n"]}
                for cls in range(N_CLASSES):
                    row[f"Class {cls}"] = info["counts"].get(str(cls), 0)
                pure_rows.append(row)
            st.dataframe(pd.DataFrame(pure_rows), width="stretch", hide_index=True)

        with c_right:
            st.markdown(f"**Blocked Chronological Split (N_BLOCKS={R['n_blocks']})**")
            blk_rows = []
            for sp, info in R["split_summary"].items():
                row = {"Split": sp.upper(), "Total": info["n"]}
                for cls in range(N_CLASSES):
                    row[f"Class {cls}"] = info["counts"].get(str(cls), 0)
                blk_rows.append(row)
            st.dataframe(pd.DataFrame(blk_rows), width="stretch", hide_index=True)

    with tab_stats:
        st.caption("Setiap baris adalah satu variabel: count = jumlah data, mean = rata-rata, std = sebaran, 50% = median, dan min/max = nilai terendah/tertinggi yang tercatat.")
        st.dataframe(data_df[FEATS + [TARGET]].describe().T.round(3), width="stretch")
        with st.expander("Preview First 20 Rows of Clean Dataset"):
            st.dataframe(data_df.drop(columns=["datetime"]).head(20), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3: GA OPTIMIZATION
# ---------------------------------------------------------------------------
elif page == "GA Optimization":
    st.title("Genetic Algorithm (GA) — Sensor Selection")
    st.markdown(f"Each of the {len(FEATS)} channel genes is either `1` (selected) or `0` (excluded). These are selection flags, not sensor readings or power states. Measured values remain continuous; PIR records binary motion.")
    if GA_REVISION is None:
        st.caption("These artifacts use the original GA objective, with no channel-score bonus.")
        st.latex(r"\mathrm{Fitness}=F_{\mathrm{val}}-\lambda\,k/d")
        st.info(REVISION_REQUIRED)
    elif R["ga_params"].get("objective") == "heterogeneous":
        st.latex(r"\mathrm{Fitness}=F_{\mathrm{val}}-\lambda k/d+\beta\overline{I(X_j;Y)/H(Y)}-\gamma\overline{|\rho_{ij}|}")
        st.caption("Training-only mutual information treats PIR as discrete and other readings as continuous. The redundancy penalty uses mean absolute Spearman correlation between selected pairs. Neither term assumes readings must increase with occupancy.")
    else:
        st.latex(r"\mathrm{Fitness}=F_{\mathrm{val}}-\lambda\,k/d+\beta\,\bar{s}_{\mathrm{selected}}")
        st.caption("The mean channel score includes zeros and uses training data only.")
    st.caption(r"$F_{\mathrm{val}}$ is validation Macro-F1, $k$ is the number of selected channels, and $d$ is the total.")

    if GA_REVISION and GA_REVISION.get("objective_version") == 2:
        st.subheader("Sensor characteristics and fitness experiments")
        st.caption(f"Deployed objective: {GA_REVISION['deployed_variant']}. Selection uses validation F1; test scores are reporting only.")
        st.dataframe(pd.DataFrame(GA_REVISION["characteristics"]["rows"]), hide_index=True)
        st.dataframe(pd.DataFrame(GA_REVISION["objective_trials"]), hide_index=True)
        st.write("Selected-mask fitness components", GA_REVISION["fitness_components"])
    elif (ARTIFACTS_DIR / "sensor_comparison.json").is_file():
        st.info("Halaman GA ini menjelaskan model deployment dengan objective sebelumnya. Hasil revisi karakteristik sensor dapat dilihat di Model Comparison → Perbandingan Revisi Karakteristik Sensor.")
    else:
        st.info("Sensor-type fitness experiments are ready in the training pipeline. Retrain to populate their results; this model still uses the previous objective.")

    ga_sum = R["ga_summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Fitness", f"{ga_sum['best_fitness']:.4f}")
    c2.metric("Mean Fitness", f"{ga_sum['mean_fitness']:.4f}")
    c3.metric("Std Fitness", f"{ga_sum['std_fitness']:.4f}")
    c4.metric("Selected Sensors", f"{len(SEL)} / {len(FEATS)}")
    st.caption(
        "Fitness adalah skor untuk membandingkan kombinasi kanal, bukan test accuracy. Best, Mean, dan Std merangkum "
        "pemenang tiap run; frekuensi pemilihan di bawah menunjukkan seberapa sering kanal dipilih antar-run."
    )

    col_cfg, col_runs = st.columns([1, 1.4])
    with col_cfg:
        st.subheader("GA Configuration & Operators")
        cfg_rows = [
            {"Parameter": "Population Size", "Value": str(R["ga_cfg"]["pop"])},
            {"Parameter": "Max Generations", "Value": str(R["ga_cfg"]["gens"])},
            {"Parameter": "Independent Runs", "Value": str(R["ga_cfg"]["runs"])},
            {"Parameter": "Evaluation Epochs", "Value": str(R["ga_cfg"]["epochs"])},
            {"Parameter": "Early-Stop Patience", "Value": str(R["ga_cfg"]["patience"])},
            {"Parameter": "Selection", "Value": f"Tournament (k={R['ga_params']['tournament_k']}) + Elitism"},
            {"Parameter": "Crossover", "Value": f"Uniform (rate={R['ga_params']['crossover_rate']})"},
            {"Parameter": "Mutation", "Value": f"Bit-flip (rate={R['ga_params']['mutation_rate']})"},
            {"Parameter": "Sparsity Penalty (λ)", "Value": str(R["ga_params"]["lam"])},
        ]
        if GA_REVISION is not None:
            cfg_rows.append({"Parameter": "Channel Score Weight (β)", "Value": str(R["ga_params"]["beta"])})
            cfg_rows.append({"Parameter": "Redundancy Penalty (γ)", "Value": str(R["ga_params"].get("gamma", 0))})
        st.dataframe(pd.DataFrame(cfg_rows), width="stretch", hide_index=True)

    with col_runs:
        st.subheader("Multi-Run GA Convergence Curve")
        fig_ga = go.Figure()
        gens = list(range(1, R["ga_cfg"]["gens"] + 1))
        for i, run in enumerate(R["ga_runs"]):
            fig_ga.add_trace(
                go.Scatter(
                    x=gens,
                    y=run["best_hist"],
                    mode="lines+markers",
                    name=f"Run {i+1} (best={run['fitness']:.4f})",
                    opacity=0.65,
                )
            )
        mean_curve = np.mean([r["best_hist"] for r in R["ga_runs"]], axis=0)
        fig_ga.add_trace(
            go.Scatter(
                x=gens,
                y=mean_curve,
                mode="lines",
                name="Mean Across Runs",
                line=dict(color="#0F172A", width=3),
            )
        )
        fig_ga.update_layout(
            xaxis_title="Generation",
            yaxis_title="Best Fitness",
            height=370,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_ga, width="stretch")

    col_chrom, col_freq = st.columns([1.1, 1.1])
    with col_chrom:
        st.subheader("Best Chromosome & Selected Sensors")
        chrom = ga_sum["best_chromosome"]
        st.code(f"Best Binary Chromosome:\n{chrom}", language="python")
        sensor_rows = []
        for f_name, bit in zip(FEATS, chrom):
            grp = next((g for g, members in SENSOR_GROUPS.items() if f_name in members), "Other")
            sensor_rows.append(
                {
                    "Sensor": f_name,
                    "Group": grp,
                    "Gene": bit,
                    "Status": "✅ Selected" if bit == 1 else "— Dropped",
                    "Selection Freq": f"{ga_sum['feature_frequency'][f_name]*100:.0f}%",
                }
            )
        st.dataframe(pd.DataFrame(sensor_rows), width="stretch", hide_index=True, height=400)

    with col_freq:
        st.subheader("Sensor Selection Frequency Across Runs")
        freq_df = pd.DataFrame(
            [{"Sensor": k, "Frequency": v} for k, v in ga_sum["feature_frequency"].items()]
        ).sort_values("Frequency", ascending=True)
        fig_freq = px.bar(
            freq_df,
            x="Frequency",
            y="Sensor",
            orientation="h",
            color="Frequency",
            color_continuous_scale="Teal",
            range_x=[0, 1.05],
            text=freq_df["Frequency"].apply(lambda v: f"{v*100:.0f}%"),
        )
        fig_freq.update_layout(height=470, showlegend=False, xaxis_title="Selection Ratio Across Independent Runs")
        st.plotly_chart(fig_freq, width="stretch")

    if GA_REVISION is not None:
        st.subheader("Sparsity Penalty Sweep on Validation Data")
        tolerance = GA_REVISION["lambda_val_tolerance"]
        st.caption(
            f"Among trial winners within {tolerance:g} of the best validation Macro-F1, "
            "selection favors fewer channels, then higher Macro-F1, then smaller λ."
        )
        st.dataframe(
            pd.DataFrame([
                {
                    "λ": trial["lambda"],
                    "Validation Macro-F1": trial["val_f1"],
                    "Channels": trial["n_features"],
                    "Chosen": trial["lambda"] == GA_REVISION["selected_lambda"],
                }
                for trial in GA_REVISION["lambda_trials"]
            ]),
            column_config={"Validation Macro-F1": st.column_config.NumberColumn(format="%.4f")},
            width="stretch",
            hide_index=True,
        )

        st.subheader("Training Association by Occupancy Transition")
        st.caption(
            "Each transition compares readings from two neighboring recorded occupancy classes. "
            "The value is the chance that a higher-class reading is greater, with ties counted as half. "
            "50% indicates no directional advantage."
        )
        st.latex(r"\mathrm{Channel\ score}=\max(0,\;2\min(p_{0\to1},\,p_{1\to2},\,p_{2\to3})-1)")
        transition_labels = ("0 → 1", "1 → 2", "2 → 3")
        st.dataframe(
            pd.DataFrame([
                {
                    "Channel": _channel_label(feature),
                    **{label: 100 * p for label, p in zip(transition_labels, profile["transitions"])},
                    "Score": profile["score"],
                    "Selected": feature in SEL,
                }
                for feature, profile in GA_REVISION["sensor_profile"].items()
            ]).sort_values("Score", ascending=False),
            column_config={
                **{label: st.column_config.NumberColumn(format="%.1f%%") for label in transition_labels},
                "Score": st.column_config.NumberColumn(format="%.4f"),
            },
            width="stretch",
            hide_index=True,
        )

        st.subheader("Validation Ablation of Selected Channels")
        st.caption(
            f"Validation Macro-F1 with all selected channels: {GA_REVISION['base_val_f1']:.4f}. "
            "Δ is the full-mask score minus the score after removing one channel. "
            "A positive Δ means the score fell after removal."
        )
        ablation = GA_REVISION["validation_ablation"]
        if ablation:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Removed Channel": _channel_label(row["feature"]),
                        "Macro-F1 After Removal": row["without_f1"],
                        "Δ Macro-F1": row["delta_f1"],
                    }
                    for row in ablation
                ]).sort_values("Δ Macro-F1", ascending=False),
                column_config={
                    "Macro-F1 After Removal": st.column_config.NumberColumn(format="%.4f"),
                    "Δ Macro-F1": st.column_config.NumberColumn(format="%+.4f"),
                },
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No channel could be removed while keeping an input for the occupancy model.")


# ---------------------------------------------------------------------------
# PAGE 4: PSO OPTIMIZATION
# ---------------------------------------------------------------------------
elif page == "PSO Optimization":
    st.title("Particle Swarm Optimization (PSO) — RNN Hyperparameters")
    st.markdown(
        "Each particle encodes a 5D hyperparameter vector `[log10(lr), units, dropout, seq_len, batch_idx]`. "
        "Velocity update: `v ← w·v + c₁·r₁·(pbest − x) + c₂·r₂·(gbest − x)` maximizing validation Macro-F1."
    )

    exp_choice = st.radio(
        "PSO Experiment View",
        ["Model D: PSO on GA-Selected Sensors (Final)", "Model C: PSO on All 16 Sensors (Comparison)"],
        horizontal=True,
        help="Mengganti hasil eksperimen yang ditampilkan. Tidak menjalankan training baru atau mengganti model final yang dipakai simulasi.",
    )
    if exp_choice.startswith("Model D"):
        pso_sum = R["pso_ga_summary"]
        pso_runs = R["pso_ga_runs"]
    else:
        pso_sum = R["pso_all_summary"]
        pso_runs = R["pso_all_runs"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Global Best F1 (Val)", f"{pso_sum['best_fitness']:.4f}")
    c2.metric("Mean Best F1", f"{pso_sum['mean_fitness']:.4f}")
    c3.metric("Std Across Runs", f"{pso_sum['std_fitness']:.4f}")
    c4.metric("Independent Runs", f"{R['pso_cfg']['runs']}")
    st.caption(
        "PSO mencari pengaturan RNN berdasarkan validation Macro-F1. Search Space adalah batas pilihan eksperimen; "
        "Optimal Hyperparameters menampilkan konfigurasi terbaik yang ditemukan dalam batas dan budget tersebut."
    )

    col_space, col_conv = st.columns([1.05, 1.35])
    with col_space:
        st.subheader("Hyperparameter Search Space")
        st.dataframe(pd.DataFrame(R["pso_space_spec"]), width="stretch", hide_index=True)

        st.subheader("Swarm Configuration")
        sw_df = pd.DataFrame(
            [
                {"Parameter": "Swarm Size (Particles)", "Value": str(R["pso_cfg"]["swarm"])},
                {"Parameter": "Max Iterations", "Value": str(R["pso_cfg"]["iters"])},
                {"Parameter": "Independent Runs", "Value": str(R["pso_cfg"]["runs"])},
                {"Parameter": "Evaluation Epochs", "Value": str(R["pso_cfg"]["epochs"])},
                {"Parameter": "Inertia Weight (w)", "Value": str(R["pso_params"]["w"])},
                {"Parameter": "Cognitive Coeff (c₁)", "Value": str(R["pso_params"]["c1"])},
                {"Parameter": "Social Coeff (c₂)", "Value": str(R["pso_params"]["c2"])},
            ]
        )
        st.dataframe(sw_df, width="stretch", hide_index=True)

    with col_conv:
        st.subheader("PSO Convergence Curve (Global Best Macro-F1)")
        fig_pso = go.Figure()
        iters = list(range(1, R["pso_cfg"]["iters"] + 1))
        for i, run in enumerate(pso_runs):
            fig_pso.add_trace(
                go.Scatter(
                    x=iters,
                    y=run["hist"],
                    mode="lines+markers",
                    name=f"Run {i+1} (best={run['fitness']:.4f})",
                    opacity=0.65,
                )
            )
        mean_pso = np.mean([r["hist"] for r in pso_runs], axis=0)
        fig_pso.add_trace(
            go.Scatter(
                x=iters,
                y=mean_pso,
                mode="lines",
                name="Mean Across Runs",
                line=dict(color="#0F172A", width=3),
            )
        )
        fig_pso.update_layout(
            xaxis_title="Iteration",
            yaxis_title="Global Best Validation Macro-F1",
            height=360,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_pso, width="stretch")

        st.subheader("Optimal Hyperparameters Discovered")
        best_hp = pso_sum["best_hp"]
        hp_cols = st.columns(5)
        hp_cols[0].metric("Learning Rate", f"{best_hp['lr']:.5f}", help="Mengatur besar langkah pembaruan bobot saat training; bukan nilai akurasi.")
        hp_cols[1].metric("RNN Units", f"{best_hp['units']}", help="Jumlah unit memori pada lapisan RNN; menentukan kapasitas jaringan.")
        hp_cols[2].metric("Dropout", f"{best_hp['dropout']:.3f}", help="Proporsi unit yang dinonaktifkan secara acak saat training untuk membantu mengurangi overfitting.")
        hp_cols[3].metric("Seq Length", f"{best_hp['seq_len']}", help="Jumlah baris sensor berurutan yang dibaca untuk satu prediksi; bukan durasi dalam detik.")
        hp_cols[4].metric("Batch Size", f"{best_hp['batch']}", help="Jumlah contoh yang diproses bersama sebelum satu pembaruan bobot saat training.")

    st.subheader("Per-Run Global Best Summary")
    run_rows = [
        {
            "Run": i + 1,
            "Val Macro-F1": round(r["fitness"], 4),
            "Stopped Iter": r["stopped_iter"],
            "LR": round(r["hp"]["lr"], 6),
            "Units": r["hp"]["units"],
            "Dropout": round(r["hp"]["dropout"], 3),
            "Seq Len": r["hp"]["seq_len"],
            "Batch": r["hp"]["batch"],
        }
        for i, r in enumerate(pso_runs)
    ]
    st.dataframe(pd.DataFrame(run_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: NEURAL NETWORK (RNN)
# ---------------------------------------------------------------------------
elif page == "Neural Network (RNN)":
    st.title("Neural Network — SimpleRNN Architecture & Performance")
    tm = R["test_metrics"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Accuracy", f"{tm['accuracy']*100:.2f}%", help="Proporsi prediksi kelas yang sama dengan label aktual pada test set.")
    m2.metric("Macro Precision", f"{tm['precision']:.4f}", help="Dari prediksi suatu kelas, berapa proporsi yang benar? Nilai dirata-ratakan dengan bobot sama untuk setiap kelas.")
    m3.metric("Macro Recall", f"{tm['recall']:.4f}", help="Dari seluruh sampel aktual suatu kelas, berapa yang berhasil ditemukan? Nilai dirata-ratakan antar-kelas.")
    m4.metric("Macro F1-Score", f"{tm['f1_macro']:.4f}", help="Rata-rata F1 tiap kelas; F1 menyeimbangkan precision dan recall. Semakin tinggi biasanya semakin baik.")
    m5.metric("MAE (Expected Occ)", f"{tm['mae_exp']:.3f} persons", help="Rata-rata selisih absolut antara jumlah orang aktual dan expected occupancy. Satuannya orang; semakin kecil semakin baik.")
    st.caption("KPI ini berasal dari test set untuk satu seed final terpilih. Halaman Model Comparison merangkum beberapa seed, sehingga angkanya dapat berbeda.")

    col_arch, col_seeds = st.columns([1.1, 1])
    with col_arch:
        st.subheader("SimpleRNN Layer Architecture")
        arch = R["model_architecture"]
        st.caption(
            f"Input Shape: `(window={SEQ_LEN}, sensors={len(SEL)})` · "
            f"Optimizer: `Adam(lr={HP['lr']:.5f})` · Batch Size: `{HP['batch']}` · "
            f"Total Trainable Parameters: **{arch['total_params']:,}**"
        )
        st.dataframe(pd.DataFrame(arch["layers"]), width="stretch", hide_index=True)

    with col_seeds:
        st.subheader(f"Multi-Seed Selection (Best Seed = {R['best_seed']})")
        st.caption("Seed dipilih berdasarkan validation Macro-F1, lalu validation loss jika seri. Dalam setiap training, bobot terbaik dipulihkan berdasarkan validation loss; test score hanya untuk pelaporan.")
        st.dataframe(pd.DataFrame(R["model_d_seed_table"]), width="stretch", hide_index=True)

    # Training & Validation Loss / Accuracy Curves
    st.subheader("Training & Validation Learning Curves (Best Model D)")
    hist = R["history"]
    epochs_x = list(range(1, len(hist["loss"]) + 1))
    c_loss, c_acc = st.columns(2)
    with c_loss:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs_x, y=hist["loss"], name="Train Loss", mode="lines+markers"))
        fig_loss.add_trace(go.Scatter(x=epochs_x, y=hist["val_loss"], name="Val Loss", mode="lines+markers"))
        fig_loss.update_layout(title="Loss Curve", xaxis_title="Epoch", yaxis_title="Cross-Entropy Loss", height=320)
        st.plotly_chart(fig_loss, width="stretch")
    with c_acc:
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(x=epochs_x, y=hist["accuracy"], name="Train Accuracy", mode="lines+markers"))
        fig_acc.add_trace(go.Scatter(x=epochs_x, y=hist["val_accuracy"], name="Val Accuracy", mode="lines+markers"))
        fig_acc.update_layout(title="Accuracy Curve", xaxis_title="Epoch", yaxis_title="Accuracy", height=320)
        st.plotly_chart(fig_acc, width="stretch")

    # Confusion Matrix & Classification Report
    col_cm, col_rep = st.columns([1, 1.35])
    with col_cm:
        st.subheader("Confusion Matrix (Test Set)")
        st.caption("Baris = jumlah orang aktual; kolom = kelas prediksi. Sel diagonal adalah prediksi benar, sedangkan sel lain menunjukkan kesalahan.")
        cm = np.array(R["confusion"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=[f"Pred {i}" for i in range(N_CLASSES)],
            y=[f"Actual {i}" for i in range(N_CLASSES)],
            labels=dict(x="Predicted Occupancy", y="Actual Occupancy", color="Count"),
        )
        fig_cm.update_layout(height=360)
        st.plotly_chart(fig_cm, width="stretch")

    with col_rep:
        st.subheader("Classification Report & Per-Class Error")
        rep_df = pd.DataFrame(R["classification_report"]).T.round(4)
        st.dataframe(rep_df, width="stretch")

        err_df = pd.DataFrame(R["mape_per_class"]).T
        err_df.index.name = "Class"
        st.caption("Per-class MAE & MAPE (MAPE is undefined for occupancy = 0).")
        st.dataframe(err_df, width="stretch")

    # Actual vs Predicted Occupancy Timeline on Test Set
    if test_pred_df is not None:
        st.subheader("Actual vs. RNN Predicted Occupancy on Test Set")
        n_show = st.slider(
            "Number of test samples to display", 100, len(test_pred_df), min(500, len(test_pred_df)), 50,
            help="Menampilkan sejumlah sampel test pertama pada grafik. Tidak mengubah KPI yang dihitung dari seluruh test set.",
        )
        sub_tp = test_pred_df.iloc[:n_show]
        fig_tp = go.Figure()
        fig_tp.add_trace(
            go.Scatter(
                x=list(range(len(sub_tp))),
                y=sub_tp["actual"],
                mode="lines",
                name="Actual Occupancy",
                line=dict(shape="hv", color="#0F172A", width=2),
            )
        )
        fig_tp.add_trace(
            go.Scatter(
                x=list(range(len(sub_tp))),
                y=sub_tp["expected_occupancy"],
                mode="lines",
                name="RNN Expected Occupancy",
                line=dict(color="#2563EB", width=1.8),
                opacity=0.85,
            )
        )
        fig_tp.update_layout(
            xaxis_title="Test Sample Index",
            yaxis_title="Occupants (0 – 3)",
            height=330,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_tp, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 6: FUZZY INFERENCE (HVAC)
# ---------------------------------------------------------------------------
elif page == "Fuzzy Inference (HVAC)":
    st.title("Mamdani Fuzzy Inference System — HVAC Decision Support")
    st.markdown(
        "Translates continuous **RNN Expected Occupancy (0–3)** and **CO₂ Concentration (300–1500 ppm)** "
        "into an explainable **HVAC Recommendation** (`Minimum`, `Low`, `Medium`, `High`) using centroid defuzzification."
    )

    # Membership Function Plots
    st.subheader("1. Linguistic Variables & Membership Functions")
    c_mf1, c_mf2, c_mf3 = st.columns(3)
    for col_ui, (u_arr, mf_dict, title, xlabel) in zip(
        [c_mf1, c_mf2, c_mf3],
        [
            (OCC_U, OCC_MF, "Input 1: Occupancy", "Expected Occupants (0–3)"),
            (CO2_U, CO2_MF, "Input 2: CO₂ Level", "CO₂ (ppm)"),
            (OUT_U, OUT_MF, "Output: HVAC Score", "HVAC Score (0–100)"),
        ],
    ):
        fig_mf = go.Figure()
        for term, fn in mf_dict.items():
            fig_mf.add_trace(go.Scatter(x=u_arr, y=fn(u_arr), mode="lines", name=term, line=dict(width=2.2)))
        fig_mf.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title="μ",
            yaxis=dict(range=[0, 1.08]),
            height=290,
            margin=dict(l=35, r=15, t=40, b=35),
            legend=dict(orientation="h", y=-0.32),
        )
        col_ui.plotly_chart(fig_mf, width="stretch")

    # Interactive Sandbox
    st.subheader("2. Interactive Mamdani Inference & Defuzzification Explorer")
    st.caption(
        "Geser kedua input untuk mencoba fuzzy secara langsung. Membership (μ) menunjukkan derajat kecocokan dengan suatu kategori; "
        "centroid merangkum area output menjadi score rekomendasi 0–100, bukan persentase energi yang terukur."
    )
    sc1, sc2 = st.columns([1, 1.8])
    with sc1:
        sim_occ = st.slider("Simulated Expected Occupancy (persons)", 0.0, 3.0, 1.65, 0.05)
        sim_co2 = st.slider("Simulated CO₂ Concentration (ppm)", 300.0, 1500.0, 780.0, 10.0)
        fz_sim = fuzzy_decision(sim_occ, sim_co2)
        g = fz_sim["guidance"]

        st.markdown(
            f"""
            <div class="hvac-banner" style="background:{g['color']};">
                <div style="font-size:0.85rem; opacity:0.9;">RECOMMENDED HVAC LEVEL</div>
                <div style="font-size:1.8rem; font-weight:700;">{fz_sim['label']} (Score: {fz_sim['score']:.1f} / 100)</div>
                <div style="font-size:0.9rem; margin-top:0.4rem;">
                    <b>Fan Speed:</b> {g['fan_speed']} &nbsp;|&nbsp; <b>Setpoint:</b> {g['setpoint']}<br/>
                    {g['action']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Fuzzification Degrees**")
        st.json({"Occupancy μ": fz_sim["mu_occ"], "CO₂ μ": fz_sim["mu_co2"]})

    with sc2:
        st.plotly_chart(plot_defuzzification(fz_sim, sim_occ, sim_co2), width="stretch")
        st.markdown("**Active Fired Rules (Mamdani Min-AND)**")
        st.dataframe(pd.DataFrame(fz_sim["fired"]), width="stretch", hide_index=True)

    # Complete Rule Base & Model E Test Evaluation
    col_rb, col_me = st.columns([1, 1.2])
    with col_rb:
        st.subheader("3. Complete IF-THEN Rule Base (9 Rules)")
        rb_df = pd.DataFrame(RULES, columns=["IF Occupancy", "AND CO₂", "THEN HVAC"])
        rb_df.index = [f"R{i+1}" for i in range(len(RULES))]
        st.dataframe(rb_df, width="stretch")

    with col_me:
        st.subheader("4. Model E Evaluation on Test Set")
        st.caption("Referensi HVAC dihitung dari jumlah orang aktual dan CO₂ yang sama. KPI ini mengevaluasi kecocokan rekomendasi pada test set dan tidak berubah saat slider sandbox digeser.")
        me = R["model_e"]
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric("Label Agreement", f"{me['label_agreement_pct']:.1f}%")
        ec2.metric("Within ±1 Level", f"{me['within_one_level_pct']:.1f}%")
        ec3.metric("HVAC Score MAE", f"{me['score_mae']:.2f} pts")
        st.caption(
            f"Monotonic HVAC Score Increase Across Occupancy 0→3: **{'Yes ✅' if me['monotonic'] else 'No ⚠️'}** · "
            f"Under-provision: `{me['under_provision_pct']:.2f}%` · Over-provision: `{me['over_provision_pct']:.2f}%`"
        )
        st.dataframe(pd.DataFrame(R["model_e_per_occ"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: PREDICTION / SIMULATION
# ---------------------------------------------------------------------------
elif page == "Prediction / Simulation":
    st.title("Live Prediction & HVAC Decision Simulation")
    mode = st.radio("Input Mode", ["Manual Sensor Input", "Upload CSV (Time-Series Batch)"], horizontal=True)

    if mode == "Manual Sensor Input":
        st.caption(
            "Presets set the inputs, not the prediction. "
            f"The current inputs are repeated for {SEQ_LEN} time steps to form the model window."
        )

        preset_options = [
            "Custom / Dataset Median",
            "Preset: Empty Room (0 Occupants)",
            "Preset: 1 Occupant",
            "Preset: 2 Occupants",
            "Preset: 3 Occupants (High Load)",
        ]
        preset_name = st.selectbox(
            "Room Preset", preset_options,
            help="Preset mengisi nilai awal sensor, bukan memaksa jawaban model. Custom memakai median dataset; preset kelas memakai median training jika profilnya tersedia.",
        )
        preset_class = preset_options.index(preset_name) - 1
        if preset_class < 0:
            defaults = data_df[FEATS].median().to_dict()
        elif GA_REVISION is not None:
            defaults = {
                feature: GA_REVISION["sensor_profile"][feature]["by_occupancy"][preset_class]["median"]
                for feature in FEATS
            }
            st.caption("Class presets use medians from the training data.")
        else:
            defaults = data_df.loc[data_df[TARGET] == preset_class, FEATS].median().to_dict()

        vals = {}
        with st.expander("Sensor controls (★ used by the occupancy model)"):
            cols = st.columns(4)
            for i, feat in enumerate(FEATS):
                lo = float(data_df[feat].min())
                hi = float(data_df[feat].max())
                val = float(np.clip(defaults[feat], lo, hi))
                label = f"★ {_channel_label(feat)}" if feat in SEL else _channel_label(feat)
                key = f"manual:{preset_class}:{feat}"
                control = cols[i % 4]
                if feat.endswith("_PIR"):
                    vals[feat] = control.selectbox(
                        label, [0.0, 1.0], index=int(round(val)), key=key,
                        format_func=_motion_state,
                    )
                else:
                    vals[feat] = control.slider(label, lo, hi, val, key=key)

        raw_window = pd.DataFrame([vals] * SEQ_LEN)
        pred_out = hybrid_predict_window(raw_window, model, FEATS, SEL, SEQ_LEN, scaler=scaler, scaler_params=scaler_params)
        fz = pred_out["hvac"]
        g = fz["guidance"]

        _show_room_inspector(vals, pred_out)

        st.divider()
        st.subheader("Room-level Prediction")
        st.caption("Predicted Class memilih kelas dengan probabilitas terbesar. Expected Occupancy menghitung Σ p(k) × k, sehingga dapat berupa pecahan yang menggambarkan estimasi probabilistik.")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Occupancy Class", f"{pred_out['pred_class']} person(s)")
        r2.metric("Expected Occupancy (Σ p·k)", f"{pred_out['expected_occupancy']:.2f}", help="p(k) adalah probabilitas kelas k, dengan k = 0, 1, 2, 3 orang. Nilai ini menjadi input kontinu untuk fuzzy.")
        r3.metric("Input CO₂", f"{pred_out['co2_ppm']:.0f} ppm")
        r4.metric("HVAC Recommendation", fz["label"], f"Score {fz['score']:.1f}/100")

        st.markdown(
            f"""
            <div class="hvac-banner" style="background:{g['color']};">
                <b>HVAC Decision: {fz['label']}</b> — Fan Speed: {g['fan_speed']} | Target Setpoint: {g['setpoint']}<br/>
                {g['action']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        pc1, pc2 = st.columns([1, 1.35])
        with pc1:
            prob_df = pd.DataFrame(
                {"Occupancy Class": [f"{k} Occupants" for k in range(N_CLASSES)], "Probability": pred_out["probabilities"]}
            )
            fig_prob = px.bar(
                prob_df,
                x="Occupancy Class",
                y="Probability",
                text=prob_df["Probability"].apply(lambda v: f"{v*100:.1f}%"),
                color="Probability",
                color_continuous_scale="Blues",
                range_y=[0, 1.12],
                title="RNN Softmax Class Probabilities",
            )
            fig_prob.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_prob, width="stretch")
        with pc2:
            st.plotly_chart(
                plot_defuzzification(fz, pred_out["expected_occupancy"], pred_out["co2_ppm"]),
                width="stretch",
            )

        with st.expander("View Active Fuzzy Rules & Membership Degrees"):
            st.dataframe(pd.DataFrame(fz["fired"]), width="stretch", hide_index=True)

    else:
        dl_col, up_col = st.columns([1, 2])
        with dl_col:
            st.download_button(
                "📥 Download Sample Test CSV (300 rows)",
                data=sample_csv_bytes,
                file_name="sample_room_occupancy_input.csv",
                mime="text/csv",
                width="stretch",
            )
            st.caption(f"CSV must contain all 16 sensor columns and at least `{SEQ_LEN}` chronological rows.")
            st.caption("Urutan CSV digunakan apa adanya. Siapkan baris secara kronologis dan kontinu; mode upload tidak memisahkan recording gap secara otomatis.")
        with up_col:
            uploaded = st.file_uploader("Upload Sensor CSV File", type=["csv"])

        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            missing_cols = [c for c in FEATS if c not in up_df.columns]
            if missing_cols:
                st.error(f"Missing required sensor columns: {missing_cols}")
            elif len(up_df) < SEQ_LEN:
                st.error(f"Uploaded file has {len(up_df)} rows, but minimum window length is {SEQ_LEN}.")
            else:
                batch_df = hybrid_predict_batch(
                    up_df, model, FEATS, SEL, SEQ_LEN, scaler=scaler, scaler_params=scaler_params
                )
                st.success(f"Processed {len(batch_df)} sliding windows successfully!")

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Windows Predicted", f"{len(batch_df)}")
                b2.metric("Mean Expected Occupancy", f"{batch_df['expected_occupancy'].mean():.2f}")
                b3.metric("Peak Occupancy Predicted", f"{int(batch_df['pred_class'].max())} persons")
                b4.metric("Most Frequent HVAC", batch_df["hvac_label"].mode().iloc[0])

                # Multi-panel Occupancy + Sensor Trends + HVAC Score Timeline
                x_axis = batch_df["timestamp"] if "timestamp" in batch_df.columns else batch_df["step"]
                fig_b = make_subplots(
                    rows=3,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.06,
                    subplot_titles=("Predicted Occupancy (Class & Expected)", "Key Sensor Trends (CO₂ & Light)", "Fuzzy HVAC Score (0–100)"),
                )
                fig_b.add_trace(go.Scatter(x=x_axis, y=batch_df["pred_class"], name="Pred Class", line=dict(shape="hv", color="#0F172A")), row=1, col=1)
                fig_b.add_trace(go.Scatter(x=x_axis, y=batch_df["expected_occupancy"], name="Expected Occ", line=dict(color="#2563EB")), row=1, col=1)
                fig_b.add_trace(go.Scatter(x=x_axis, y=batch_df["S5_CO2"], name="S5_CO2 (ppm)", line=dict(color="#DC2626")), row=2, col=1)
                fig_b.add_trace(go.Scatter(x=x_axis, y=batch_df["S1_Light"], name="S1_Light (lux)", line=dict(color="#F59E0B")), row=2, col=1)
                fig_b.add_trace(go.Scatter(x=x_axis, y=batch_df["hvac_score"], name="HVAC Score", fill="tozeroy", line=dict(color="#10B981")), row=3, col=1)
                fig_b.update_layout(height=620, margin=dict(t=40, b=30))
                st.plotly_chart(fig_b, width="stretch")

                st.dataframe(batch_df.head(50), width="stretch")
                st.caption(f"Preview menampilkan hingga 50 hasil pertama; unduhan memuat seluruh hasil. Jumlah window = jumlah baris − {SEQ_LEN} + 1. Confidence adalah probabilitas terbesar model, bukan accuracy.")
                st.download_button(
                    "📥 Download Batch Predictions CSV",
                    data=batch_df.to_csv(index=False).encode("utf-8"),
                    file_name="x3_occupancy_hvac_predictions.csv",
                    mime="text/csv",
                )


# ---------------------------------------------------------------------------
# PAGE 8: MODEL COMPARISON (A–E)
# ---------------------------------------------------------------------------
elif page == "Model Comparison (A–E)":
    st.title("Comparative Experiments — Models A, B, C, D, and E")
    st.markdown(
        "All models are evaluated on the **exact same blocked chronological test set** across multiple random seeds (`mean ± std`)."
    )

    comp_df = pd.DataFrame(R["comparison"])
    comp_num = pd.DataFrame(R["comparison_num"])

    st.subheader("1. Quantitative Comparison Table (Models A–D vs. Dummy Baseline)")
    st.caption(
        f"Hasil training model deployment · budget {'fast' if R.get('fast_mode') else 'full'}. "
        "Perbandingan revisi karakteristik sensor di bawah memiliki protokol eksperimen tersendiri."
    )
    display_cols = ["Model", "n_features", "accuracy", "precision", "recall", "f1_macro", "mae_exp", "mape_exp"]
    st.dataframe(comp_df[display_cols], width="stretch", hide_index=True)
    st.caption(
        "A: RNN baseline · B: GA + RNN · C: PSO + RNN · D: GA + PSO + RNN. Mean ± std menunjukkan rata-rata dan variasi antar-seed; "
        "F1 lebih tinggi dan MAE lebih rendah biasanya lebih baik. Selisih kecil perlu dibaca bersama variasinya."
    )

    has_sensor_comparison = show_sensor_comparison(ARTIFACTS_DIR)

    st.subheader("GA Variants on the Same Test Windows")
    if has_sensor_comparison:
        st.caption("Grafik berikut adalah hasil GA pada training model deployment. Perbandingan revisi yang diuji ulang dengan budget seragam tersedia pada bagian Sebelum vs Sesudah di atas.")
    if GA_REVISION is None:
        st.info(REVISION_REQUIRED)
    else:
        rows = GA_REVISION["comparison"]
        variants = [row["variant"] for row in rows]
        means = [row["f1_macro"] for row in rows]
        deviations = [row["f1_macro_std"] for row in rows]
        st.caption(
            f"Each variant uses the same {GA_REVISION['common_test_samples']:,} blocked test windows and the same seeds. "
            "Bars show mean test Macro-F1; whiskers show ±1 standard deviation across seeds. Blue marks the deployed GA."
        )
        fig_variants = go.Figure(go.Bar(
            x=variants,
            y=means,
            error_y=dict(type="data", array=deviations, visible=True),
            marker_color=["#2563EB" if v == GA_REVISION.get("deployed_variant", "Tuned lambda + sensor score") else "#94A3B8" for v in variants],
            text=[f"{m:.4f}" for m in means],
            textposition="outside",
            textfont=dict(color="#0F172A", size=13),
            cliponaxis=False,
            customdata=[[row["f1_macro_std"], row["n_features"], row["lambda"], row["beta"]] for row in rows],
            hovertemplate=(
                "%{x}<br>Test Macro-F1: %{y:.4f} ± %{customdata[0]:.4f}"
                "<br>Channels: %{customdata[1]}<br>λ: %{customdata[2]} · β: %{customdata[3]}<extra></extra>"
            ),
        ))
        fig_variants.update_layout(
            yaxis=dict(
                title="Test Macro-F1",
                range=[
                    min(0, min(m - sd for m, sd in zip(means, deviations))),
                    max(1.0, max(m + sd for m, sd in zip(means, deviations))) + 0.05,
                ],
                fixedrange=True,
            ),
            xaxis=dict(
                tickvals=variants,
                ticktext=variants,
                tickangle=0,
                fixedrange=True,
            ),
            height=320,
            margin=dict(l=56, r=12, t=12, b=62),
        )
        st.plotly_chart(fig_variants, width="stretch", config={"displayModeBar": False})

    st.subheader("Experiments by sensor characteristic")
    if GA_REVISION and GA_REVISION.get("sensor_experiments"):
        st.caption("Each sensor type alone, then all channels except that type. Same baseline RNN hyperparameters, seeds, and test timestamps as Model A. Differences measure predictive utility, not causal effects.")
        st.dataframe(pd.DataFrame(GA_REVISION["sensor_experiments"]), hide_index=True)
    elif has_sensor_comparison:
        st.caption("Hasil eksperimen tiap jenis sensor tersedia pada tab ‘Eksperimen per jenis sensor’ dalam perbandingan revisi di atas.")
    else:
        st.info("Run full training to generate temperature, light, sound, CO₂ level, CO₂ slope, and PIR experiments.")

    # Bar charts with error bars
    mdl_only = comp_num[~comp_num["Model"].str.startswith("Dummy")].copy()
    dummy_row = comp_num[comp_num["Model"].str.startswith("Dummy")].iloc[0]

    c_ch1, c_ch2 = st.columns(2)
    with c_ch1:
        fig_f1 = go.Figure()
        fig_f1.add_trace(
            go.Bar(
                x=mdl_only["Model"],
                y=mdl_only["f1_macro"],
                error_y=dict(type="data", array=mdl_only["f1_macro_std"], visible=True),
                marker_color=["#94A3B8", "#38BDF8", "#818CF8", "#2563EB"],
                text=mdl_only["f1_macro"].apply(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
        fig_f1.add_hline(
            y=float(dummy_row["f1_macro"]),
            line_dash="dash",
            line_color="#EF4444",
            annotation_text=f"Dummy Macro-F1 ({dummy_row['f1_macro']:.3f})",
        )
        fig_f1.update_layout(
            title="Test Macro-F1 Comparison (Higher is Better)",
            yaxis_title="Macro-F1 Score",
            yaxis=dict(range=[0, 1.08]),
            height=380,
        )
        st.plotly_chart(fig_f1, width="stretch")

    with c_ch2:
        fig_mae = go.Figure()
        fig_mae.add_trace(
            go.Bar(
                x=mdl_only["Model"],
                y=mdl_only["mae_exp"],
                error_y=dict(type="data", array=mdl_only["mae_exp_std"], visible=True),
                marker_color=["#94A3B8", "#38BDF8", "#818CF8", "#10B981"],
                text=mdl_only["mae_exp"].apply(lambda v: f"{v:.3f}"),
                textposition="outside",
            )
        )
        fig_mae.update_layout(
            title="Expected Occupancy MAE (Lower is Better)",
            yaxis_title="MAE (persons)",
            height=380,
        )
        st.plotly_chart(fig_mae, width="stretch")

    # Model E Section
    st.subheader("2. Model E — Final Hybrid System (GA + PSO + RNN + Fuzzy Mamdani)")
    st.markdown(
        "Model E wraps Model D's probabilistic occupancy prediction with the **Mamdani Fuzzy Decision Layer** "
        "using live `S5_CO2` to recommend actionable HVAC levels (`Minimum`, `Low`, `Medium`, `High`)."
    )
    me = R["model_e"]
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("HVAC Label Agreement", f"{me['label_agreement_pct']:.2f}%")
    e2.metric("Within ±1 HVAC Level", f"{me['within_one_level_pct']:.2f}%")
    e3.metric("HVAC Score MAE", f"{me['score_mae']:.2f} / 100")
    e4.metric("Monotonic Escalation", "Yes ✅" if me["monotonic"] else "No ⚠️")

    ct = R["model_e_crosstab"]
    ct_col1, ct_col2 = st.columns([1.1, 1])
    with ct_col1:
        fig_ct = px.imshow(
            np.array(ct["values"]),
            x=ct["columns"],
            y=[f"Actual {i}" for i in ct["index"]],
            text_auto=True,
            color_continuous_scale="YlGnBu",
            title="Actual Occupancy vs. Recommended HVAC Level (Test Set)",
            labels=dict(x="Recommended HVAC Level", y="Actual Occupancy", color="Samples"),
        )
        fig_ct.update_layout(height=340)
        st.plotly_chart(fig_ct, width="stretch")
    with ct_col2:
        per_occ_df = pd.DataFrame(R["model_e_per_occ"])
        fig_mo = px.bar(
            per_occ_df,
            x="actual_occ",
            y="mean",
            error_y="std",
            text=per_occ_df["mean"].apply(lambda v: f"{v:.1f}"),
            color="mean",
            color_continuous_scale="RdYlGn_r",
            title="Mean HVAC Intensity Score by Actual Occupancy",
            labels={"actual_occ": "Actual Occupancy Count", "mean": "Mean HVAC Score (0–100)"},
        )
        fig_mo.update_layout(xaxis=dict(dtick=1), height=340, showlegend=False)
        st.plotly_chart(fig_mo, width="stretch")
