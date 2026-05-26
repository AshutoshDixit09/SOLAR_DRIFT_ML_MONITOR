from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from solar_drift_ml_model import FEATURE_COLUMNS, forecast_efficiency_loss, recommend_action


st.set_page_config(page_title="Solar Drift Monitor", layout="wide")

DATA_PATH = Path("outputs/processed_real_solar_data.csv")
MODEL_PATH = Path("models/solar_condition_model.pkl")
METRICS_PATH = Path("outputs/model_metrics.json")

CONDITION_COLORS = {
    "normal": "#16a34a",
    "dust_accumulation": "#ca8a04",
    "partial_shading": "#2563eb",
    "sudden_fault": "#dc2626",
    "aging_degradation": "#7c3aed",
}


st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
        color: #101828;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.94);
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1420px;
    }
    .hero {
        background:
            linear-gradient(135deg, rgba(10, 20, 38, .96), rgba(18, 94, 89, .94)),
            radial-gradient(circle at 85% 20%, rgba(250, 204, 21, .28), transparent 32%);
        border-radius: 8px;
        padding: 26px 30px;
        color: #ffffff;
        margin-bottom: 18px;
        box-shadow: 0 18px 42px rgba(16, 24, 40, 0.16);
    }
    .hero h1 {
        font-size: 34px;
        line-height: 1.15;
        margin: 0 0 8px 0;
        letter-spacing: 0;
    }
    .hero p {
        font-size: 15px;
        margin: 0;
        color: #d7f7ef;
        max-width: 960px;
    }
    .card {
        background: #ffffff;
        border: 1px solid #d8e2ee;
        border-radius: 8px;
        padding: 17px 18px;
        box-shadow: 0 10px 28px rgba(16, 24, 40, 0.06);
        min-height: 118px;
    }
    .card.alert {
        border-left: 5px solid #dc2626;
    }
    .card.good {
        border-left: 5px solid #16a34a;
    }
    .card.warn {
        border-left: 5px solid #ca8a04;
    }
    .label {
        color: #667085;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .04em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .value {
        color: #101828;
        font-size: 27px;
        font-weight: 850;
        line-height: 1.1;
        overflow-wrap: anywhere;
    }
    .note {
        color: #667085;
        font-size: 13px;
        margin-top: 8px;
    }
    .recommendation {
        background: #ecfdf5;
        border-left: 5px solid #0f766e;
        border-radius: 8px;
        color: #14342f;
        padding: 15px 18px;
        margin: 14px 0 16px 0;
        font-weight: 700;
    }
    .section-title {
        color: #182230;
        font-size: 18px;
        font-weight: 850;
        margin: 18px 0 10px 0;
    }
    .subtle-box {
        background: #ffffff;
        border: 1px solid #d8e2ee;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .small-text {
        color: #667085;
        font-size: 13px;
    }
    div[data-testid="stMetric"] {
        color: #101828 !important;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #475467 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #101828 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, note: str = "", state: str = "") -> str:
    classes = f"card {state}".strip()
    return f"""
    <div class="{classes}">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        <div class="note">{note}</div>
    </div>
    """


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    return data.sort_values("timestamp")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def selection_points(event) -> list:
    if event is None:
        return []
    if isinstance(event, dict):
        return event.get("selection", {}).get("points", [])
    selection = getattr(event, "selection", None)
    if isinstance(selection, dict):
        return selection.get("points", [])
    return getattr(selection, "points", []) or []


def dominant_condition(day_df: pd.DataFrame) -> str:
    if day_df.empty:
        return "no_data"
    return day_df["predicted_condition"].value_counts().idxmax()


def condition_state(condition: str) -> str:
    if condition == "normal":
        return "good"
    if condition in {"sudden_fault", "partial_shading"}:
        return "alert"
    return "warn"


st.markdown(
    """
    <div class="hero">
        <h1>Solar Panel Efficiency Drift Monitor</h1>
        <p>Interactive health console for expected-vs-actual power, daily panel state,
        degradation classification, forecasting, and maintenance action.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not DATA_PATH.exists() or not MODEL_PATH.exists():
    st.warning("Run the training script first so the processed data and model are available.")
    st.code("python real_data_training.py --data-dir data --plant Plant_1", language="powershell")
    st.stop()

data = load_data()
model = load_model()
metrics = load_metrics()

daylight = data[data["irradiance_w_m2"] > 50].copy()
daylight["predicted_condition"] = model.predict(daylight[FEATURE_COLUMNS])
daylight["date"] = daylight["timestamp"].dt.date

latest = daylight.iloc[-1]
latest_condition = str(latest["predicted_condition"])
forecast = forecast_efficiency_loss(daylight)
recommendation = recommend_action(
    latest_condition,
    float(latest["drift_percent"]),
    forecast["forecast_drift_percent"],
)

min_day = daylight["date"].min()
max_day = daylight["date"].max()

with st.sidebar:
    st.subheader("Inspection Controls")
    selected_day = st.date_input(
        "Inspect panel state for date",
        value=max_day,
        min_value=min_day,
        max_value=max_day,
    )
    window_days = st.slider("Trend window", 3, 30, 10)
    show_rows = st.slider("Recent records", 25, 250, 100, step=25)
    st.caption("Tip: click a point on the power trend to inspect that specific day.")

overview_cols = st.columns(4)
overview_cards = [
    (
        "Current State",
        latest_condition.replace("_", " ").title(),
        "Latest daylight panel condition",
        condition_state(latest_condition),
    ),
    ("Efficiency Ratio", f"{latest['efficiency_ratio']:.3f}", "Actual / expected output", ""),
    ("Current Drift", f"{latest['drift_percent'] * 100:.1f}%", "Present performance loss", ""),
    ("Forecast Drift", f"{forecast['forecast_drift_percent'] * 100:.1f}%", "Projected short-term loss", ""),
]
for col, (label, value, note, state) in zip(overview_cols, overview_cards):
    col.markdown(metric_card(label, value, note, state), unsafe_allow_html=True)

st.markdown(f'<div class="recommendation">{recommendation}</div>', unsafe_allow_html=True)

tab_overview, tab_inspector, tab_quality, tab_records = st.tabs(
    ["Live Overview", "Day Inspector", "Model Quality", "Records"]
)

with tab_overview:
    start_date = pd.Timestamp(max_day) - pd.Timedelta(days=window_days)
    trend = daylight[daylight["timestamp"] >= start_date].copy()

    st.markdown('<div class="section-title">Interactive Power Trend</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend["timestamp"],
            y=trend["expected_power_w"],
            mode="lines",
            name="Expected power",
            line=dict(color="#0f766e", width=2),
            hovertemplate="Time: %{x}<br>Expected: %{y:.0f} W<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["timestamp"],
            y=trend["actual_power_w"],
            mode="lines+markers",
            name="Actual power",
            marker=dict(
                size=7,
                color=trend["predicted_condition"].map(CONDITION_COLORS).fillna("#64748b"),
            ),
            line=dict(color="#334155", width=1.4),
            customdata=trend[["predicted_condition", "efficiency_ratio", "drift_percent"]],
            hovertemplate=(
                "Time: %{x}<br>"
                "Actual: %{y:.0f} W<br>"
                "Condition: %{customdata[0]}<br>"
                "Efficiency: %{customdata[1]:.3f}<br>"
                "Drift: %{customdata[2]:.1%}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=15, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title=None,
        yaxis_title="Power (W)",
        hovermode="x unified",
    )
    try:
        event = st.plotly_chart(
            fig,
            use_container_width=True,
            key="power_trend",
            on_select="rerun",
            selection_mode="points",
        )
    except TypeError:
        event = None
        st.plotly_chart(fig, use_container_width=True, key="power_trend")
        st.caption("Point-click inspection needs a recent Streamlit version. Use the sidebar date picker if selection is unavailable.")

    points = selection_points(event)
    if points and points[0].get("x"):
        selected_day = pd.to_datetime(points[0]["x"]).date()
        st.success(f"Selected graph point: showing panel state for {selected_day}")

    st.markdown('<div class="section-title">Condition Distribution</div>', unsafe_allow_html=True)
    dist_cols = st.columns([1, 1])
    condition_counts = trend["predicted_condition"].value_counts().reset_index()
    condition_counts.columns = ["condition", "records"]
    with dist_cols[0]:
        pie = px.pie(
            condition_counts,
            values="records",
            names="condition",
            color="condition",
            color_discrete_map=CONDITION_COLORS,
            hole=0.55,
        )
        pie.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10), showlegend=True)
        st.plotly_chart(pie, use_container_width=True)
    with dist_cols[1]:
        daily = (
            trend.groupby("date", as_index=False)
            .agg(
                avg_drift=("drift_percent", "mean"),
                avg_efficiency=("efficiency_ratio", "mean"),
                energy_actual=("actual_power_w", "sum"),
                energy_expected=("expected_power_w", "sum"),
            )
        )
        bar = px.bar(
            daily,
            x="date",
            y="avg_drift",
            color="avg_drift",
            color_continuous_scale=["#16a34a", "#facc15", "#dc2626"],
            labels={"avg_drift": "Average drift"},
        )
        bar.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="white")
        st.plotly_chart(bar, use_container_width=True)

with tab_inspector:
    day_df = daylight[daylight["date"] == selected_day].copy()
    st.markdown(f'<div class="section-title">Panel State On {selected_day}</div>', unsafe_allow_html=True)

    if day_df.empty:
        st.warning("No daylight records are available for this date.")
    else:
        day_condition = dominant_condition(day_df)
        day_drift = day_df["drift_percent"].mean()
        day_eff = day_df["efficiency_ratio"].mean()
        worst_row = day_df.loc[day_df["drift_percent"].idxmax()]
        day_forecast = forecast_efficiency_loss(day_df)
        day_recommendation = recommend_action(
            day_condition,
            float(day_drift),
            day_forecast["forecast_drift_percent"],
        )

        day_cols = st.columns(5)
        day_cards = [
            ("Day State", day_condition.replace("_", " ").title(), "Dominant condition", condition_state(day_condition)),
            ("Avg Efficiency", f"{day_eff:.3f}", "Daily mean ratio", ""),
            ("Avg Drift", f"{day_drift * 100:.1f}%", "Daily mean loss", ""),
            ("Worst Drift", f"{worst_row['drift_percent'] * 100:.1f}%", str(worst_row["timestamp"]), "alert"),
            ("Records", f"{len(day_df)}", "Daylight samples", ""),
        ]
        for col, (label, value, note, state) in zip(day_cols, day_cards):
            col.markdown(metric_card(label, value, note, state), unsafe_allow_html=True)

        st.markdown(f'<div class="recommendation">{day_recommendation}</div>', unsafe_allow_html=True)

        day_fig = go.Figure()
        day_fig.add_trace(
            go.Scatter(
                x=day_df["timestamp"],
                y=day_df["actual_power_w"],
                mode="lines+markers",
                name="Actual power",
                marker=dict(
                    size=8,
                    color=day_df["predicted_condition"].map(CONDITION_COLORS).fillna("#64748b"),
                ),
                customdata=day_df[["predicted_condition", "efficiency_ratio", "drift_percent"]],
                hovertemplate=(
                    "Time: %{x}<br>Actual: %{y:.0f} W<br>"
                    "Condition: %{customdata[0]}<br>"
                    "Efficiency: %{customdata[1]:.3f}<br>"
                    "Drift: %{customdata[2]:.1%}<extra></extra>"
                ),
            )
        )
        day_fig.add_trace(
            go.Scatter(
                x=day_df["timestamp"],
                y=day_df["expected_power_w"],
                mode="lines",
                name="Expected power",
                line=dict(color="#0f766e", width=2),
            )
        )
        day_fig.update_layout(
            height=410,
            margin=dict(l=10, r=10, t=15, b=10),
            paper_bgcolor="white",
            plot_bgcolor="white",
            yaxis_title="Power (W)",
            hovermode="x unified",
        )
        st.plotly_chart(day_fig, use_container_width=True)

        condition_table = (
            day_df["predicted_condition"]
            .value_counts()
            .rename_axis("condition")
            .reset_index(name="records")
        )
        st.dataframe(condition_table, use_container_width=True, hide_index=True)

with tab_quality:
    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
    if not metrics:
        st.info("Retrain with the latest real_data_training.py to generate model_metrics.json.")
    else:
        perf_cols = st.columns(5)
        perf_cards = [
            ("Accuracy", f"{metrics.get('condition_accuracy', 0) * 100:.2f}%", "Overall condition accuracy", "good"),
            ("Macro F1", f"{metrics.get('condition_macro_f1', 0):.3f}", "Balances all classes", ""),
            ("Weighted F1", f"{metrics.get('condition_weighted_f1', 0):.3f}", "Weighted by class size", ""),
            ("Power MAE", f"{metrics.get('expected_power_mae_w', 0):,.0f} W", "Expected power error", ""),
            ("Power RMSE", f"{metrics.get('expected_power_rmse_w', 0):,.0f} W", "Penalizes large errors", ""),
        ]
        for col, (label, value, note, state) in zip(perf_cols, perf_cards):
            col.markdown(metric_card(label, value, note, state), unsafe_allow_html=True)

        report = pd.DataFrame(metrics["classification_report"]).T
        report = report.drop(index=["accuracy"], errors="ignore")
        st.markdown('<div class="section-title">Class-Wise Report</div>', unsafe_allow_html=True)
        st.dataframe(report.round(3), use_container_width=True)

        matrix = metrics.get("confusion_matrix")
        classes = metrics.get("class_order")
        if matrix and classes:
            cm = px.imshow(
                matrix,
                x=classes,
                y=classes,
                text_auto=True,
                color_continuous_scale="Teal",
                labels=dict(x="Predicted", y="Actual", color="Count"),
            )
            cm.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(cm, use_container_width=True)

with tab_records:
    st.markdown('<div class="section-title">Recent Classified Records</div>', unsafe_allow_html=True)
    recent = daylight.tail(show_rows).copy()
    st.dataframe(
        recent[
            [
                "timestamp",
                "actual_power_w",
                "expected_power_w",
                "efficiency_ratio",
                "drift_percent",
                "predicted_condition",
            ]
        ].style.format(
            {
                "actual_power_w": "{:,.0f}",
                "expected_power_w": "{:,.0f}",
                "efficiency_ratio": "{:.3f}",
                "drift_percent": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
