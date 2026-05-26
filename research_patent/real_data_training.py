"""
Train the solar drift model on real-world CSV data.

Supported starter format:
- Kaggle "Solar Power Generation Data"
  - Plant_1_Generation_Data.csv
  - Plant_1_Weather_Sensor_Data.csv

The script also accepts any merged CSV if it contains equivalent columns:
timestamp, actual_power_w, irradiance_w_m2, ambient_temp_c, panel_temp_c.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from solar_drift_ml_model import FEATURE_COLUMNS, forecast_efficiency_loss, recommend_action


OUTPUT_DIR = Path("outputs")
MODELS_DIR = Path("models")


def _first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _parse_datetime(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    if parsed.isna().mean() > 0.5:
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def load_kaggle_plant_data(data_dir: Path, plant: str = "Plant_1") -> pd.DataFrame:
    generation_path = data_dir / f"{plant}_Generation_Data.csv"
    weather_path = data_dir / f"{plant}_Weather_Sensor_Data.csv"

    if not generation_path.exists() or not weather_path.exists():
        raise FileNotFoundError(
            f"Expected {generation_path.name} and {weather_path.name} inside {data_dir}."
        )

    generation = pd.read_csv(generation_path)
    weather = pd.read_csv(weather_path)

    generation["timestamp"] = _parse_datetime(generation["DATE_TIME"])
    weather["timestamp"] = _parse_datetime(weather["DATE_TIME"])

    power_col = "AC_POWER" if "AC_POWER" in generation.columns else "DC_POWER"
    gen_agg = (
        generation.dropna(subset=["timestamp"])
        .groupby("timestamp", as_index=False)
        .agg(actual_power_w=(power_col, "sum"))
    )

    weather_agg = (
        weather.dropna(subset=["timestamp"])
        .groupby("timestamp", as_index=False)
        .agg(
            irradiance_w_m2=("IRRADIATION", "mean"),
            ambient_temp_c=("AMBIENT_TEMPERATURE", "mean"),
            panel_temp_c=("MODULE_TEMPERATURE", "mean"),
        )
    )

    data = pd.merge(gen_agg, weather_agg, on="timestamp", how="inner")

    # Kaggle's IRRADIATION is usually in kW/m2-like units. Convert small values to W/m2.
    if data["irradiance_w_m2"].quantile(0.99) <= 10:
        data["irradiance_w_m2"] = data["irradiance_w_m2"] * 1000

    # If power appears to be in kW, convert to W. If already large, keep as-is.
    if data["actual_power_w"].quantile(0.99) < 10000:
        data["actual_power_w"] = data["actual_power_w"] * 1000

    return data


def load_generic_csv(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    timestamp_col = _first_existing(raw.columns, ["timestamp", "date_time", "datetime", "DATE_TIME"])
    power_col = _first_existing(raw.columns, ["actual_power_w", "ac_power", "AC_POWER", "dc_power", "DC_POWER"])
    irradiance_col = _first_existing(raw.columns, ["irradiance_w_m2", "irradiation", "IRRADIATION", "ghi", "GHI"])
    ambient_col = _first_existing(raw.columns, ["ambient_temp_c", "ambient_temperature", "AMBIENT_TEMPERATURE"])
    panel_col = _first_existing(raw.columns, ["panel_temp_c", "module_temperature", "MODULE_TEMPERATURE"])

    required = {
        "timestamp": timestamp_col,
        "actual_power_w": power_col,
        "irradiance_w_m2": irradiance_col,
        "ambient_temp_c": ambient_col,
    }
    missing = [name for name, col in required.items() if col is None]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    data = pd.DataFrame(
        {
            "timestamp": _parse_datetime(raw[timestamp_col]),
            "actual_power_w": pd.to_numeric(raw[power_col], errors="coerce"),
            "irradiance_w_m2": pd.to_numeric(raw[irradiance_col], errors="coerce"),
            "ambient_temp_c": pd.to_numeric(raw[ambient_col], errors="coerce"),
        }
    )
    if panel_col:
        data["panel_temp_c"] = pd.to_numeric(raw[panel_col], errors="coerce")
    else:
        data["panel_temp_c"] = data["ambient_temp_c"] + 0.03 * data["irradiance_w_m2"]

    if data["irradiance_w_m2"].quantile(0.99) <= 10:
        data["irradiance_w_m2"] = data["irradiance_w_m2"] * 1000
    if data["actual_power_w"].quantile(0.99) < 10000:
        data["actual_power_w"] = data["actual_power_w"] * 1000

    return data


def add_real_data_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df = df.dropna(subset=["timestamp", "actual_power_w", "irradiance_w_m2", "ambient_temp_c"])
    df = df.sort_values("timestamp")
    df = df[df["irradiance_w_m2"] >= 20].copy()

    temperature_factor = 1 - 0.004 * (df["panel_temp_c"] - 25)
    raw_expected = (df["irradiance_w_m2"] * temperature_factor.clip(lower=0.2)).clip(lower=1)

    daylight = df[df["irradiance_w_m2"] > 100].copy()
    scale = (daylight["actual_power_w"] / raw_expected.loc[daylight.index]).replace(
        [np.inf, -np.inf], np.nan
    ).quantile(0.95)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0

    df["expected_power_w"] = raw_expected * scale
    df["drift_w"] = df["expected_power_w"] - df["actual_power_w"]
    df["efficiency_ratio"] = df["actual_power_w"] / df["expected_power_w"].replace(0, np.nan)
    df["drift_percent"] = 1 - df["efficiency_ratio"]
    df["efficiency_ratio"] = df["efficiency_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["drift_percent"] = df["drift_percent"].replace([np.inf, -np.inf], np.nan).fillna(0)

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["drift_mean_6"] = df["drift_percent"].rolling(6, min_periods=1).mean()
    df["drift_std_6"] = df["drift_percent"].rolling(6, min_periods=2).std().fillna(0)
    df["drift_mean_24"] = df["drift_percent"].rolling(24, min_periods=1).mean()
    df["efficiency_mean_24"] = df["efficiency_ratio"].rolling(24, min_periods=1).mean()
    df["drift_slope_24"] = df["drift_percent"].diff(24).fillna(0)
    df["max_drop_6"] = df["actual_power_w"].pct_change().rolling(6, min_periods=1).min().fillna(0)
    return df


def create_weak_labels(df: pd.DataFrame) -> pd.Series:
    labels = pd.Series("normal", index=df.index)

    labels[(df["drift_percent"] > 0.30) | (df["max_drop_6"] < -0.35)] = "sudden_fault"
    labels[
        (df["hour"].between(10, 14))
        & (df["drift_percent"] > 0.16)
        & (df["drift_mean_24"] < 0.18)
    ] = "partial_shading"
    labels[
        (df["drift_mean_24"] > 0.08)
        & (df["drift_slope_24"] > 0.04)
        & (df["drift_percent"] < 0.30)
    ] = "dust_accumulation"
    labels[
        (df["efficiency_mean_24"] < 0.88)
        & (df["drift_mean_24"] > 0.10)
        & (df["drift_slope_24"] >= 0)
    ] = "aging_degradation"
    return labels


def train_expected_power_model(df: pd.DataFrame) -> RandomForestRegressor:
    features = ["irradiance_w_m2", "ambient_temp_c", "panel_temp_c", "hour", "day_of_year"]
    model = RandomForestRegressor(n_estimators=250, max_depth=12, random_state=42)
    model.fit(df[features], df["actual_power_w"])
    return model


def train_condition_model(df: pd.DataFrame) -> Pipeline:
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(df[FEATURE_COLUMNS], df["condition"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data", help="Folder containing Kaggle plant CSV files.")
    parser.add_argument("--plant", default="Plant_1", help="Plant prefix, for example Plant_1 or Plant_2.")
    parser.add_argument("--csv", default=None, help="Optional single merged CSV path.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.csv:
        raw = load_generic_csv(Path(args.csv))
    else:
        raw = load_kaggle_plant_data(data_dir, args.plant)

    featured = add_real_data_features(raw)
    featured["condition"] = create_weak_labels(featured)
    daylight = featured[featured["irradiance_w_m2"] > 50].copy()

    train_df, test_df = train_test_split(
        daylight,
        test_size=0.25,
        random_state=42,
        stratify=daylight["condition"],
    )

    expected_model = train_expected_power_model(train_df)
    expected_features = ["irradiance_w_m2", "ambient_temp_c", "panel_temp_c", "hour", "day_of_year"]
    expected_pred = expected_model.predict(test_df[expected_features])
    mae = mean_absolute_error(test_df["actual_power_w"], expected_pred)
    rmse = mean_squared_error(test_df["actual_power_w"], expected_pred) ** 0.5

    condition_model = train_condition_model(train_df)
    predictions = condition_model.predict(test_df[FEATURE_COLUMNS])
    report = classification_report(test_df["condition"], predictions, output_dict=True)
    matrix = confusion_matrix(test_df["condition"], predictions)
    metrics = {
        "expected_power_mae_w": mae,
        "expected_power_rmse_w": rmse,
        "condition_accuracy": accuracy_score(test_df["condition"], predictions),
        "condition_macro_f1": f1_score(test_df["condition"], predictions, average="macro"),
        "condition_weighted_f1": f1_score(test_df["condition"], predictions, average="weighted"),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_order": sorted(test_df["condition"].unique().tolist()),
        "test_records": int(len(test_df)),
        "training_records": int(len(train_df)),
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    featured.to_csv(OUTPUT_DIR / "processed_real_solar_data.csv", index=False)
    with (OUTPUT_DIR / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    joblib.dump(condition_model, MODELS_DIR / "solar_condition_model.pkl")
    joblib.dump(expected_model, MODELS_DIR / "expected_power_model.pkl")

    latest = daylight.iloc[-1]
    forecast = forecast_efficiency_loss(daylight)
    latest_condition = condition_model.predict(daylight.tail(1)[FEATURE_COLUMNS])[0]
    recommendation = recommend_action(
        latest_condition,
        float(latest["drift_percent"]),
        forecast["forecast_drift_percent"],
    )

    print("Expected power model")
    print(f"MAE: {mae:.2f} W")
    print(f"RMSE: {rmse:.2f} W")
    print("\nCondition classification report")
    print(classification_report(test_df["condition"], predictions))
    print("Confusion matrix")
    print(confusion_matrix(test_df["condition"], predictions))
    print("\nSaved files")
    print(f"- {OUTPUT_DIR / 'processed_real_solar_data.csv'}")
    print(f"- {OUTPUT_DIR / 'model_metrics.json'}")
    print(f"- {MODELS_DIR / 'solar_condition_model.pkl'}")
    print(f"- {MODELS_DIR / 'expected_power_model.pkl'}")
    print("\nLatest daylight status")
    print(f"Predicted condition: {latest_condition}")
    print(f"Current efficiency ratio: {latest['efficiency_ratio']:.3f}")
    print(f"Current drift percent: {latest['drift_percent']:.3f}")
    print(f"Forecast drift percent: {forecast['forecast_drift_percent']:.3f}")
    print(f"Recommendation: {recommendation}")


if __name__ == "__main__":
    main()
