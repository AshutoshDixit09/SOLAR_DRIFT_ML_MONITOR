# Technical ML Model: Solar Panel Efficiency Drift Detection

## 1. Project Goal

Build a real-time predictive maintenance model for solar panels that compares expected power output against actual meter output, detects efficiency drift, classifies likely causes, forecasts future degradation, and recommends maintenance actions.

The model should not rely only on static threshold alerts. It should learn temporal deviation patterns such as gradual loss, sudden faults, recurring shading dips, and long-term aging.

## 2. Core Modeling Idea

Use a hybrid model:

1. Physics-informed expected output model
2. Drift and residual feature engineering
3. ML-based condition classification
4. Time-series forecasting for future efficiency loss
5. Rule + ML recommendation layer

This architecture is suitable for the invention because the expected output changes dynamically with irradiance, temperature, panel area, and panel efficiency.

## 3. Input Data

Each record should represent one timestamped observation.

Required fields:

| Field | Description | Example |
| --- | --- | --- |
| timestamp | Date and time of reading | 2026-05-26 10:30 |
| irradiance_w_m2 | Solar irradiance | 820 |
| ambient_temp_c | Ambient temperature | 34 |
| panel_temp_c | Panel temperature, measured or estimated | 48 |
| panel_area_m2 | Total panel area | 1.9 |
| rated_efficiency | Nominal panel efficiency | 0.19 |
| actual_power_w | Meter/inverter output | 245 |

Optional fields:

| Field | Description |
| --- | --- |
| humidity | Useful for weather-context modeling |
| wind_speed | Helps estimate panel temperature |
| cloud_cover | Improves expected-power adjustment |
| string_voltage | Useful for electrical fault detection |
| string_current | Useful for electrical fault detection |
| cleaning_event | Useful as maintenance history |

## 4. Expected Power Model

Expected power is computed before ML:

```text
temperature_factor = 1 + temp_coefficient * (panel_temp_c - 25)
expected_power_w = irradiance_w_m2 * panel_area_m2 * rated_efficiency * temperature_factor
```

Typical crystalline silicon temperature coefficient:

```text
temp_coefficient = -0.004 per degree C
```

If panel temperature is not available:

```text
panel_temp_c = ambient_temp_c + 0.03 * irradiance_w_m2
```

This is an approximation and can later be replaced with a better NOCT-based formula.

## 5. Drift Metrics

For each timestamp:

```text
efficiency_ratio = actual_power_w / expected_power_w
drift_w = expected_power_w - actual_power_w
drift_percent = drift_w / expected_power_w
```

Interpretation:

| Drift Pattern | Likely Cause |
| --- | --- |
| Slow increasing drift over days/weeks | Dust accumulation or aging |
| Sudden large drift | Fault, damage, wiring issue, inverter issue |
| Periodic dips at similar time of day | Partial shading |
| Drift strongly related to temperature | Thermal derating or ventilation problem |
| Stable low output after known age | Panel degradation |

## 6. Feature Engineering

Create features from expected-vs-actual deviation:

Point features:

```text
expected_power_w
efficiency_ratio
drift_w
drift_percent
hour_of_day
day_of_year
irradiance_w_m2
ambient_temp_c
panel_temp_c
```

Rolling-window features:

```text
drift_mean_1h
drift_std_1h
drift_mean_24h
drift_slope_24h
efficiency_mean_24h
efficiency_slope_7d
max_drop_1h
same_hour_drift_mean_7d
```

Pattern features:

```text
sudden_drop_flag
gradual_decline_score
periodic_shading_score
temperature_sensitivity_score
```

## 7. ML Tasks

### Task A: Anomaly Detection

Goal:

Detect when actual output is abnormally below expected output.

Recommended models:

| Stage | Model |
| --- | --- |
| Prototype | Z-score / rolling threshold on drift_percent |
| ML baseline | Isolation Forest |
| Advanced | Autoencoder or LSTM autoencoder |

Prototype rule:

```text
anomaly = drift_percent > rolling_mean + 3 * rolling_std
```

### Task B: Cause Classification

Goal:

Classify the detected issue:

```text
normal
dust_accumulation
partial_shading
sudden_fault
aging_degradation
thermal_loss
```

Recommended model:

```text
RandomForestClassifier
```

Why:

It is explainable, handles nonlinear features, works with tabular time-window features, and is strong enough for a project prototype.

Advanced option:

Use GradientBoosting, XGBoost, or LightGBM if available.

### Task C: Forecasting

Goal:

Predict future efficiency ratio and estimate time until critical performance loss.

Recommended prototype:

```text
LinearRegression on recent efficiency trend
```

Recommended advanced model:

```text
Prophet, ARIMA, LSTM, or Temporal Fusion Transformer
```

For this project, start with linear trend forecasting because it is easy to explain in a patent/report context.

## 8. Recommendation Layer

Use cause class + severity + forecast horizon:

| Condition | Recommendation |
| --- | --- |
| dust_accumulation | Schedule cleaning |
| partial_shading | Inspect obstruction/shadow source |
| sudden_fault | Immediate electrical inspection |
| aging_degradation | Monitor degradation, compare warranty threshold |
| thermal_loss | Check ventilation, mounting, heat exposure |
| normal | No action |

Severity:

```text
low: drift_percent 5-10%
medium: drift_percent 10-20%
high: drift_percent > 20%
critical: sudden drop > 30%
```

## 9. End-to-End Pipeline

```mermaid
flowchart TD
    A["Weather API / Sensor Data"] --> B["Expected Power Model"]
    C["Meter / Inverter Output"] --> D["Actual Output Stream"]
    B --> E["Drift Metrics"]
    D --> E
    E --> F["Rolling Feature Engineering"]
    F --> G["Anomaly Detection"]
    F --> H["Cause Classification"]
    F --> I["Efficiency Forecasting"]
    G --> J["Severity Estimation"]
    H --> K["Maintenance Recommendation"]
    I --> K
    J --> K
    K --> L["Dashboard / Alert"]
```

## 10. Evaluation Metrics

Anomaly detection:

```text
precision
recall
F1-score
false alarm rate
mean detection delay
```

Classification:

```text
accuracy
macro F1-score
confusion matrix
class-wise recall
```

Forecasting:

```text
MAE
RMSE
MAPE
forecast horizon error
```

Business/project metrics:

```text
energy loss detected early
maintenance lead time
reduction in undetected drift days
```

## 11. MVP Development Plan

Phase 1:

Build simulated solar data with normal, dust, shading, sudden fault, and aging patterns.

Phase 2:

Implement expected power model and drift calculation.

Phase 3:

Train Random Forest classifier using engineered drift features.

Phase 4:

Add efficiency trend forecasting and maintenance recommendations.

Phase 5:

Build Streamlit dashboard with:

```text
current efficiency
expected vs actual graph
drift trend
cause classification
forecasted degradation
recommended action
```

## 12. Patent-Friendly Technical Claim Framing

The ML model can be described as:

> A hybrid dynamic output pattern modeling system that generates a real-time expected power baseline from environmental and panel parameters, computes temporal deviation features from actual output, classifies degradation patterns using machine learning, forecasts future efficiency decline, and generates maintenance recommendations based on the predicted drift trajectory and classified root cause.

