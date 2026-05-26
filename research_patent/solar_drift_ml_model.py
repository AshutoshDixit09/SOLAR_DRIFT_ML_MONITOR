"""
Starter ML pipeline for real-time solar panel efficiency drift detection.

The design is intentionally hybrid:
1. Compute expected power using irradiance, area, efficiency, and temperature.
2. Learn from the residual/drift pattern between expected and actual output.
3. Classify likely degradation cause and recommend maintenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError:
    RandomForestClassifier = None
    classification_report = None
    confusion_matrix = None
    train_test_split = None
    Pipeline = None
    StandardScaler = None


TEMP_COEFFICIENT = -0.004
REFERENCE_PANEL_TEMP_C = 25.0


@dataclass(frozen=True)
class PanelConfig:
    panel_area_m2: float = 1.9
    rated_efficiency: float = 0.19
    temp_coefficient: float = TEMP_COEFFICIENT


def estimate_panel_temperature(ambient_temp_c: pd.Series, irradiance_w_m2: pd.Series) -> pd.Series:
    """Simple panel temperature estimate when a direct panel sensor is unavailable."""
    return ambient_temp_c + 0.03 * irradiance_w_m2


def compute_expected_power(df: pd.DataFrame, config: PanelConfig) -> pd.Series:
    temperature_factor = 1 + config.temp_coefficient * (
        df["panel_temp_c"] - REFERENCE_PANEL_TEMP_C
    )
    expected = (
        df["irradiance_w_m2"]
        * config.panel_area_m2
        * config.rated_efficiency
        * temperature_factor
    )
    return expected.clip(lower=0)


def add_drift_features(df: pd.DataFrame, config: PanelConfig) -> pd.DataFrame:
    out = df.copy()
    if "panel_temp_c" not in out.columns:
        out["panel_temp_c"] = estimate_panel_temperature(
            out["ambient_temp_c"], out["irradiance_w_m2"]
        )

    out["expected_power_w"] = compute_expected_power(out, config)
    out["drift_w"] = out["expected_power_w"] - out["actual_power_w"]
    out["efficiency_ratio"] = out["actual_power_w"] / out["expected_power_w"].replace(0, np.nan)
    out["drift_percent"] = out["drift_w"] / out["expected_power_w"].replace(0, np.nan)
    out["drift_percent"] = out["drift_percent"].replace([np.inf, -np.inf], np.nan).fillna(0)
    out["efficiency_ratio"] = out["efficiency_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0)

    out["hour"] = out["timestamp"].dt.hour
    out["day_of_year"] = out["timestamp"].dt.dayofyear

    # Rolling features use recent temporal behavior, which is the main novelty driver.
    out = out.sort_values("timestamp")
    out["drift_mean_6"] = out["drift_percent"].rolling(6, min_periods=1).mean()
    out["drift_std_6"] = out["drift_percent"].rolling(6, min_periods=2).std().fillna(0)
    out["drift_mean_24"] = out["drift_percent"].rolling(24, min_periods=1).mean()
    out["efficiency_mean_24"] = out["efficiency_ratio"].rolling(24, min_periods=1).mean()
    out["drift_slope_24"] = out["drift_percent"].diff(24).fillna(0)
    out["max_drop_6"] = out["actual_power_w"].pct_change().rolling(6, min_periods=1).min().fillna(0)
    return out


def simulate_solar_dataset(days: int = 45, freq: str = "30min", seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=int(days * 24 * 2), freq=freq)
    df = pd.DataFrame({"timestamp": timestamps})

    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    daylight_curve = np.sin(np.pi * (hour - 6) / 12).clip(lower=0)
    cloud_noise = rng.normal(1.0, 0.12, len(df)).clip(0.45, 1.15)

    df["irradiance_w_m2"] = (950 * daylight_curve * cloud_noise).round(2)
    df["ambient_temp_c"] = 24 + 8 * daylight_curve + rng.normal(0, 1.5, len(df))
    df["panel_temp_c"] = estimate_panel_temperature(df["ambient_temp_c"], df["irradiance_w_m2"])

    config = PanelConfig()
    df["expected_clean_power_w"] = compute_expected_power(df, config)
    df["condition"] = "normal"
    degradation_factor = np.ones(len(df))

    # Dust: gradual degradation over days 8-18.
    dust_mask = (df["timestamp"] >= "2026-01-08") & (df["timestamp"] < "2026-01-19")
    dust_progress = np.linspace(0, 0.18, dust_mask.sum())
    degradation_factor[dust_mask.to_numpy()] -= dust_progress
    df.loc[dust_mask, "condition"] = "dust_accumulation"

    # Partial shading: recurring noon-time dips over days 20-27.
    shading_mask = (
        (df["timestamp"] >= "2026-01-20")
        & (df["timestamp"] < "2026-01-28")
        & (df["timestamp"].dt.hour.between(11, 13))
    )
    degradation_factor[shading_mask.to_numpy()] -= 0.25
    df.loc[shading_mask, "condition"] = "partial_shading"

    # Sudden fault: abrupt persistent drop over days 31-33.
    fault_mask = (df["timestamp"] >= "2026-01-31") & (df["timestamp"] < "2026-02-03")
    degradation_factor[fault_mask.to_numpy()] -= 0.38
    df.loc[fault_mask, "condition"] = "sudden_fault"

    # Aging: slow persistent degradation after day 35.
    aging_mask = df["timestamp"] >= "2026-02-05"
    aging_progress = np.linspace(0.04, 0.14, aging_mask.sum())
    degradation_factor[aging_mask.to_numpy()] -= aging_progress
    df.loc[aging_mask, "condition"] = "aging_degradation"

    measurement_noise = rng.normal(1.0, 0.035, len(df))
    df["actual_power_w"] = (
        df["expected_clean_power_w"] * degradation_factor * measurement_noise
    ).clip(lower=0)

    # Night records do not carry useful fault labels for power drift learning.
    df.loc[df["irradiance_w_m2"] < 50, "condition"] = "normal"
    return df.drop(columns=["expected_clean_power_w"])


FEATURE_COLUMNS = [
    "irradiance_w_m2",
    "ambient_temp_c",
    "panel_temp_c",
    "expected_power_w",
    "drift_w",
    "drift_percent",
    "efficiency_ratio",
    "hour",
    "day_of_year",
    "drift_mean_6",
    "drift_std_6",
    "drift_mean_24",
    "efficiency_mean_24",
    "drift_slope_24",
    "max_drop_6",
]


def train_condition_classifier(df: pd.DataFrame) -> Pipeline:
    if RandomForestClassifier is None:
        raise RuntimeError(
            "scikit-learn is required for RandomForestClassifier. "
            "Install dependencies with: pip install -r requirements.txt"
        )

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=9,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(df[FEATURE_COLUMNS], df["condition"])
    return model


class RuleBasedConditionClassifier:
    """Explainable fallback classifier for demos when scikit-learn is unavailable."""

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        labels = []
        for _, row in features.iterrows():
            if row["drift_percent"] > 0.30 or row["max_drop_6"] < -0.30:
                labels.append("sudden_fault")
            elif 11 <= row["hour"] <= 13 and row["drift_percent"] > 0.15:
                labels.append("partial_shading")
            elif row["drift_slope_24"] > 0.06 and row["drift_mean_24"] > 0.08:
                labels.append("dust_accumulation")
            elif row["efficiency_mean_24"] < 0.90 and row["drift_slope_24"] > 0:
                labels.append("aging_degradation")
            else:
                labels.append("normal")
        return np.array(labels)


def forecast_efficiency_loss(df: pd.DataFrame, horizon_steps: int = 48) -> Dict[str, float]:
    """Linear trend forecast over the latest useful daylight observations."""
    daylight = df[df["irradiance_w_m2"] > 100].tail(96).copy()
    if len(daylight) < 10:
        return {"forecast_efficiency_ratio": float("nan"), "forecast_drift_percent": float("nan")}

    x = np.arange(len(daylight))
    y = daylight["efficiency_ratio"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    future_efficiency = intercept + slope * (len(daylight) + horizon_steps)
    forecast_drift = 1 - future_efficiency
    return {
        "forecast_efficiency_ratio": float(future_efficiency),
        "forecast_drift_percent": float(forecast_drift),
    }


def recommend_action(condition: str, drift_percent: float, forecast_drift_percent: float) -> str:
    severity = "low"
    if drift_percent > 0.30:
        severity = "critical"
    elif drift_percent > 0.20:
        severity = "high"
    elif drift_percent > 0.10:
        severity = "medium"

    if condition == "dust_accumulation":
        action = "Schedule panel cleaning and compare output after cleaning."
    elif condition == "partial_shading":
        action = "Inspect nearby objects, vegetation, and recurring time-of-day shadows."
    elif condition == "sudden_fault":
        action = "Trigger immediate electrical inspection of wiring, inverter, and panel string."
    elif condition == "aging_degradation":
        action = "Track degradation against warranty threshold and plan replacement review."
    else:
        action = "No maintenance needed; continue monitoring."

    if forecast_drift_percent > 0.20 and condition == "normal":
        action = "Forecast indicates future loss; inspect before drift becomes severe."

    return f"{severity.upper()} severity: {action}"


def run_demo() -> None:
    config = PanelConfig()
    raw = simulate_solar_dataset()
    data = add_drift_features(raw, config)

    daylight = data[data["irradiance_w_m2"] > 50].copy()

    if RandomForestClassifier is None:
        print("scikit-learn is not installed; using rule-based demo classifier.")
        print("For the ML Random Forest version, run: pip install -r requirements.txt")
        model = RuleBasedConditionClassifier()
    else:
        train_df, test_df = train_test_split(
            daylight,
            test_size=0.25,
            random_state=42,
            stratify=daylight["condition"],
        )

        model = train_condition_classifier(train_df)
        predictions = model.predict(test_df[FEATURE_COLUMNS])

        print("Classification report")
        print(classification_report(test_df["condition"], predictions))
        print("Confusion matrix")
        print(confusion_matrix(test_df["condition"], predictions))

    latest = daylight.iloc[-1]
    latest_features = daylight.tail(1)[FEATURE_COLUMNS]
    latest_condition = model.predict(latest_features)[0]
    forecast = forecast_efficiency_loss(data)
    recommendation = recommend_action(
        latest_condition,
        float(latest["drift_percent"]),
        forecast["forecast_drift_percent"],
    )

    print("\nLatest status")
    print(f"Predicted condition: {latest_condition}")
    print(f"Current efficiency ratio: {latest['efficiency_ratio']:.3f}")
    print(f"Current drift percent: {latest['drift_percent']:.3f}")
    print(f"Forecast drift percent: {forecast['forecast_drift_percent']:.3f}")
    print(f"Recommendation: {recommendation}")


if __name__ == "__main__":
    run_demo()
