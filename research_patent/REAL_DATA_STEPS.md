# Sequential Real-World ML Improvement Plan

## Goal

Move the project from simulated proof-of-concept to a real-world solar panel drift detection model.

## Step 1: Confirm Python Environment

Open PowerShell in the project folder:

```powershell
cd "C:\Users\kaila\OneDrive\Desktop\research_patent"
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the simulated model still works:

```powershell
python solar_drift_ml_model.py
```

## Step 2: Create Data Folder

Create a folder named `data`:

```powershell
mkdir data
```

## Step 3: Download Real Dataset

Start with the Kaggle Solar Power Generation dataset because it has both generation and weather sensor data.

Dataset:

```text
https://www.kaggle.com/datasets/samuelkamau/solar-data
```

After download, place these files inside:

```text
C:\Users\kaila\OneDrive\Desktop\research_patent\data
```

Expected files:

```text
Plant_1_Generation_Data.csv
Plant_1_Weather_Sensor_Data.csv
Plant_2_Generation_Data.csv
Plant_2_Weather_Sensor_Data.csv
```

If you only use Plant 1, that is fine.

## Step 4: Train On Real Data

Run:

```powershell
python real_data_training.py --data-dir data --plant Plant_1
```

For Plant 2:

```powershell
python real_data_training.py --data-dir data --plant Plant_2
```

The script will:

```text
load generation data
load weather data
merge by timestamp
convert irradiance and power units
calculate expected power
calculate drift features
create weak condition labels
train expected-power model
train condition classifier
save processed data
save trained models
print evaluation results
```

Generated files:

```text
outputs/processed_real_solar_data.csv
outputs/model_metrics.json
models/solar_condition_model.pkl
models/expected_power_model.pkl
```

You can see model accuracy in two places:

```text
1. PowerShell terminal output after training
2. Streamlit dashboard under "Model Performance"
```

## Step 5: Open Dashboard

Run:

```powershell
streamlit run streamlit_app.py
```

The dashboard will show:

```text
latest condition
current efficiency ratio
current drift percent
forecast drift percent
model accuracy
macro F1-score
weighted F1-score
expected-power MAE/RMSE
maintenance recommendation
expected vs actual power graph
drift graph
class-wise accuracy table
recent classified records
```

## Step 6: Improve Accuracy

First improve the expected-power model. This matters more than changing the classifier.

Recommended improvements:

```text
add clear-sky irradiance
add cloud cover
add humidity
add wind speed
add inverter-level features
add cleaning and maintenance history
add real fault labels if available
```

Then improve the classifier:

```text
Random Forest baseline
XGBoost or LightGBM upgrade
LSTM/GRU for time-series sequence learning
hybrid ensemble for final version
```

## Step 7: Real Research/Patent Framing

In your report, describe the final system as:

```text
A hybrid physics-informed and machine-learning system that dynamically models expected photovoltaic output from environmental inputs, computes temporal efficiency drift, classifies degradation patterns, forecasts future performance decline, and generates maintenance recommendations.
```

## Step 8: Optional NREL Upgrade

After the Kaggle workflow works, upgrade to:

```text
NREL PVDAQ for real PV output
NREL NSRDB for irradiance and weather
PVWatts for expected baseline comparison
```

That version is stronger for research, but Kaggle is faster for implementation and demonstration.
