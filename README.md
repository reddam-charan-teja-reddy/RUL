# 🛩️ Engine RUL Prediction & Diagnostics System

A comprehensive Python-based system for **Remaining Useful Life (RUL) prediction** and **engine health diagnostics** using the NASA CMAPSS FD001 turbofan engine degradation dataset. The project features an interactive Streamlit dashboard that integrates data exploration, anomaly detection, machine learning prediction, and engineering-grade visualizations — all in one place.

Built as an end-to-end predictive maintenance pipeline, this project demonstrates how sensor data from jet engines can be transformed into actionable maintenance decisions, bridging the gap between raw telemetry and real-world fleet management.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Features](#features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Module Documentation](#module-documentation)
- [Dashboard Sections](#dashboard-sections)
- [Engineering Interpretation](#engineering-interpretation)
- [Tech Stack](#tech-stack)
- [Testing](#testing)
- [License](#license)

---

## Problem Statement

Unplanned engine failures cost airlines **millions of dollars per incident** in downtime, emergency repairs, and safety risks. Traditional maintenance strategies rely on fixed schedules (time-based maintenance), which either replace parts too early — wasting useful life — or too late — risking catastrophic failure.

**Condition-based maintenance (CBM)** uses real-time sensor data to predict *when* an engine will fail, enabling:

- **Optimised maintenance windows** — repair only when needed
- **Reduced unplanned downtime** — catch degradation before failure
- **Lower costs** — extend component life without compromising safety
- **Fleet-wide insights** — identify systemic issues across engines

This project implements a complete CBM pipeline: from raw sensor data to RUL predictions with confidence metrics, anomaly flags, and an interactive dashboard for maintenance engineers.

---

## Dataset

### NASA CMAPSS FD001

The **Commercial Modular Aero-Propulsion System Simulation (CMAPSS)** dataset is provided by NASA's Prognostics Center of Excellence. FD001 is the simplest subset:

| Property            | Value                                    |
|---------------------|------------------------------------------|
| **Engine count**    | 100 (train) + 100 (test)                 |
| **Fault mode**      | Single (HPC degradation)                 |
| **Operating conditions** | Single (sea level)                  |
| **Sensors**         | 21 per engine per cycle                  |
| **Operational settings** | 3 per engine per cycle              |
| **Total columns**   | 26 (engine_id, cycle, 3 settings, 21 sensors) |

### Column Schema

| Column         | Description                                    |
|----------------|------------------------------------------------|
| `engine_id`    | Engine unit number (1–100)                     |
| `cycle`        | Operating cycle number                         |
| `op_setting_1` | Operational setting 1                          |
| `op_setting_2` | Operational setting 2                          |
| `op_setting_3` | Operational setting 3                          |
| `sensor_1`     | (T2) Total temperature at fan inlet            |
| `sensor_2`     | (T24) Total temperature at LPC outlet          |
| `sensor_3`     | (T30) Total temperature at HPC outlet          |
| `sensor_4`     | (T50) Total temperature at LPT outlet          |
| `sensor_5`     | (P2) Pressure at fan inlet                     |
| `sensor_6`     | (P15) Total pressure in bypass-duct            |
| `sensor_7`     | (P30) Total pressure at HPC outlet             |
| `sensor_8`     | (Nf) Physical fan speed                        |
| `sensor_9`     | (Nc) Physical core speed                       |
| `sensor_10`    | (epr) Engine pressure ratio (P50/P2)           |
| `sensor_11`    | (Ps30) Static pressure at HPC outlet           |
| `sensor_12`    | (phi) Ratio of fuel flow to Ps30               |
| `sensor_13`    | (NRf) Corrected fan speed                      |
| `sensor_14`    | (NRc) Corrected core speed                     |
| `sensor_15`    | (BPR) Bypass ratio                             |
| `sensor_16`    | (farB) Burner fuel-air ratio                   |
| `sensor_17`    | (htBleed) Bleed enthalpy                       |
| `sensor_18`    | (Nf_dmd) Demanded fan speed                    |
| `sensor_19`    | (PCNfR_dmd) Demanded corrected fan speed       |
| `sensor_20`    | (W31) HPT coolant bleed                        |
| `sensor_21`    | (W32) LPT coolant bleed                        |

### Download

1. Download FD001 from the [NASA Prognostics Data Repository](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6)
2. Extract the following files into `data/raw/`:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

---

## Features

### Data Loading & Validation
- Automatic column naming for headerless CMAPSS files
- Schema validation against expected 26-column format
- Data integrity checks (nulls, duplicates, positive IDs, sequential cycles)
- Dataset summary statistics generation

### Preprocessing
- Piecewise-linear RUL computation with configurable clip limit (default: 125 cycles)
- Low-variance sensor identification and removal (variance threshold: 0.01)
- Min-Max normalisation using scikit-learn's `MinMaxScaler`
- Automatic feature/target splitting excluding identifiers

### Anomaly Detection
- Z-score based anomaly detection with configurable threshold (default: 3.0)
- Per-row anomaly flagging with maximum z-score tracking
- Engine-level anomaly aggregation and ranking
- Detailed anomaly drilldown per engine

### Machine Learning
- Random Forest Regressor (100 estimators, reproducible with `random_state=42`)
- Evaluation metrics: RMSE, MAE, R² score
- Feature importance extraction and ranking
- Model persistence via joblib (save/load)

### Visualisation
- Sensor trend plots (individual engine timeseries)
- Degradation patterns across fleet
- Correlation heatmaps (sensor-to-sensor relationships)
- Sensor distribution plots
- Anomaly scatter plots with flagged points
- Actual vs Predicted RUL scatter
- Prediction error distribution histograms
- Feature importance bar charts
- RUL distribution analysis
- Engine lifecycle visualisation

### Interactive Dashboard
- Streamlit-based web interface with sidebar navigation
- Six dedicated sections for different analysis views
- Cached data loading and model training for performance
- Automatic dataset detection with download guidance

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                       │
│                          (app.py)                                │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │ Overview  │ │ Quality  │ │Degradation│ │ Anomaly  │           │
│  │ Section   │ │ Section  │ │ Analysis  │ │Detection │           │
│  └────┬─────┘ └────┬─────┘ └────┬──────┘ └────┬─────┘           │
│  ┌────┴──────────┐ ┌────┴──────────┐  ┌───────┴──────────┐      │
│  │RUL Prediction │ │  Engineering  │  │                  │      │
│  │    Section    │ │   Insights    │  │                  │      │
│  └───────────────┘ └───────────────┘  └──────────────────┘      │
└──────────────────────┬───────────────────────────────────────────┘
                       │
          ┌────────────┼────────────────┐
          │            │                │
          ▼            ▼                ▼
  ┌──────────────┐ ┌──────────┐ ┌──────────────┐
  │ data_loader  │ │preprocessor│ │anomaly_detector│
  │              │ │          │ │              │
  │ Load & validate│ │ RUL, norm │ │ Z-score flags │
  └──────┬───────┘ └────┬─────┘ └──────────────┘
         │              │
         ▼              ▼
  ┌──────────────┐ ┌──────────────┐
  │ model_trainer│ │  visualizer  │
  │              │ │              │
  │ RF training  │ │ 10 plot      │
  │ & evaluation │ │ functions    │
  └──────────────┘ └──────────────┘
```

### Data Flow

```
Raw .txt files ──► data_loader ──► preprocessor ──► model_trainer ──► predictions
                       │               │                                   │
                       └───────────────┴──────► anomaly_detector           │
                                               │                          │
                                               └──────────┐               │
                                                          ▼               ▼
                                                     visualizer ◄─────────┘
                                                          │
                                                          ▼
                                                   Streamlit Dashboard
```

---

## Quick Start

### Prerequisites

- **Python 3.9+** (tested with 3.12)
- **pip** package manager

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd RUL

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download the Dataset

1. Visit the [NASA CMAPSS dataset page](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6)
2. Download and extract the dataset
3. Place the FD001 files in the `data/raw/` directory:

```
data/raw/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

### Run Tests

```bash
# Run all tests with verbose output
pytest tests/ -v

# Run tests for a specific module
pytest tests/test_data_loader.py -v

# Run with coverage (requires pytest-cov)
pytest tests/ --cov=src --cov-report=term-missing
```

---

## Project Structure

```
RUL/
├── app.py                          # Streamlit dashboard entry point
├── requirements.txt                # Python dependencies
├── PROJECT_SPECIFICATION.md        # Full project specification
├── README.md                       # This file
│
├── src/                            # Source modules
│   ├── __init__.py
│   ├── data_loader.py              # Dataset loading & validation
│   ├── preprocessor.py             # RUL computation, normalisation, feature prep
│   ├── anomaly_detector.py         # Z-score anomaly detection
│   ├── model_trainer.py            # Random Forest training & evaluation
│   └── visualizer.py               # Matplotlib/Seaborn plotting functions
│
├── tests/                          # Unit tests (75 tests)
│   ├── __init__.py
│   ├── conftest.py                 # Shared pytest fixtures
│   ├── test_data_loader.py         # 17 tests
│   ├── test_preprocessor.py        # 18 tests
│   ├── test_anomaly_detector.py    # 14 tests (+ 2 extra classes)
│   └── test_model_trainer.py       # 14 tests
│
├── data/
│   ├── raw/                        # Place CMAPSS .txt files here
│   └── processed/                  # Generated processed data
│
└── models/                         # Saved trained models (.joblib)
```

---

## Module Documentation

### `src/data_loader.py`

Handles loading CMAPSS space-delimited text files and validating their structure.

| Function               | Description                                                |
|------------------------|------------------------------------------------------------|
| `load_dataset(path)`   | Load a CMAPSS file into a named DataFrame (26 columns)    |
| `load_rul(path)`       | Load RUL ground truth file as a pandas Series              |
| `validate_columns(df)` | Check DataFrame has expected column names                  |
| `validate_data_integrity(df)` | Check for nulls, duplicates, ID validity, cycle sequence |
| `get_dataset_summary(df)` | Return dict with engine count, row count, sensor stats  |

### `src/preprocessor.py`

Transforms raw data into ML-ready features.

| Function                          | Description                                          |
|-----------------------------------|------------------------------------------------------|
| `compute_rul(df, clip_limit=125)` | Add RUL column with optional piecewise-linear clip   |
| `identify_low_variance_sensors(df, threshold)` | Find sensors with variance below threshold |
| `drop_low_variance(df, columns)`  | Remove specified low-variance columns                |
| `normalize_features(df, columns, scaler)` | Min-Max normalise using sklearn scaler       |
| `prepare_features_and_target(df)` | Split into X (features) and y (RUL target)           |
| `get_processing_summary(before, after)` | Compare DataFrames before/after processing     |

### `src/anomaly_detector.py`

Identifies anomalous sensor readings using statistical methods.

| Function                        | Description                                            |
|---------------------------------|--------------------------------------------------------|
| `detect_anomalies_zscore(df, columns, threshold)` | Flag rows with z-score above threshold |
| `get_anomaly_summary(df)`       | Summary stats: total rows, anomaly count, percentage   |
| `get_anomalous_engines(df, min_anomalies)` | List engines ranked by anomaly count      |
| `get_anomaly_details(df, engine_id)` | Get anomalous rows for a specific engine          |

### `src/model_trainer.py`

Trains and evaluates the Random Forest model for RUL prediction.

| Function                             | Description                                     |
|--------------------------------------|-------------------------------------------------|
| `train_model(X, y, n_estimators)`    | Train RandomForestRegressor                     |
| `evaluate_model(model, X, y)`        | Return dict with RMSE, MAE, R² metrics          |
| `get_feature_importance(model, names)` | DataFrame of features ranked by importance    |
| `get_predictions(model, X)`          | Generate RUL predictions                        |
| `save_model(model, path)`            | Persist model to disk via joblib                |
| `load_model(path)`                   | Load previously saved model                     |

### `src/visualizer.py`

Provides 10 plotting functions, all returning `matplotlib.figure.Figure` objects.

| Function                          | Description                                        |
|-----------------------------------|----------------------------------------------------|
| `plot_sensor_trends(df, engine, sensors)` | Timeseries of selected sensors for one engine |
| `plot_degradation(df, engines, sensor)` | Overlay degradation curves across engines     |
| `plot_correlation_heatmap(df, columns)` | Sensor-to-sensor correlation matrix           |
| `plot_sensor_distributions(df, sensors)` | Distribution of sensor values (histogram)    |
| `plot_anomalies(df, x_col, y_col)` | Scatter plot with anomaly flags highlighted        |
| `plot_actual_vs_predicted(actual, predicted)` | Predicted vs true RUL scatter + ideal line |
| `plot_prediction_error_distribution(actual, pred)` | Histogram of prediction errors          |
| `plot_feature_importance(importance_df, top_n)` | Horizontal bar chart of top features     |
| `plot_rul_distribution(df)`       | Distribution of RUL values across fleet            |
| `plot_engine_lifecycle(df, engine)` | Full lifecycle view for a single engine           |

---

## Dashboard Sections

### 1. Dataset Overview
High-level statistics (engine count, total cycles, sensor ranges), dataset summary table, and general health of the loaded data.

### 2. Data Quality
Integrity check results, null/duplicate detection, column validation status, and data type verification.

### 3. Degradation Analysis
Sensor trend plots for individual engines, degradation patterns across the fleet, and correlation heatmaps revealing sensor relationships.

### 4. Anomaly Detection
Interactive threshold tuning, anomaly summary statistics, engine-level anomaly ranking, and anomaly scatter plots with flagged points.

### 5. RUL Prediction
Model training with metrics display (RMSE, MAE, R²), actual vs predicted scatter plots, prediction error analysis, feature importance charts, and model persistence controls.

### 6. Engineering Insights
Cross-cutting analysis combining predictions, anomalies, and sensor data to provide actionable maintenance recommendations.

---

## Engineering Interpretation

### What CMAPSS Simulates

The CMAPSS dataset simulates a **turbofan engine** degrading over time due to **High-Pressure Compressor (HPC) fault**. Each engine starts in a healthy state and runs until failure. The 21 sensors capture different physical quantities reflecting engine health:

| Sensor Group     | Sensors                        | What They Measure                                   |
|------------------|--------------------------------|-----------------------------------------------------|
| **Temperature**  | T2, T24, T30, T50              | Thermal state at fan, LPC, HPC, and LPT stages     |
| **Pressure**     | P2, P15, P30, Ps30             | Aerodynamic loading across compressor stages        |
| **Speed**        | Nf, Nc, NRf, NRc               | Rotational dynamics of fan and core                 |
| **Ratios/Flow**  | epr, phi, BPR, farB            | Efficiency indicators and fuel-air mixing           |
| **Bleed/Demand** | htBleed, Nf_dmd, PCNfR_dmd, W31, W32 | Control system responses and cooling flow    |

As the HPC degrades, temperature and pressure profiles shift, efficiency ratios change, and the control system compensates — all of which are captured in these sensor readings.

### Predictive Maintenance Value

| Maintenance Strategy | Approach                  | Cost Impact                      |
|----------------------|---------------------------|----------------------------------|
| **Reactive**         | Fix after failure          | Highest — unplanned downtime     |
| **Time-based**       | Fixed schedule             | Medium — may replace early       |
| **Condition-based**  | Predict and schedule       | Lowest — optimal timing          |

This system enables **condition-based maintenance** by:
- Predicting how many cycles remain before failure
- Flagging engines showing abnormal sensor behaviour
- Providing confidence metrics to guide maintenance urgency

### Anomaly Detection in Practice

In fleet monitoring, anomaly detection serves as an **early warning system**:

- **True positives** trigger inspection workflows before failure
- **False positives** add unnecessary inspection cost (but are safer)
- **False negatives** miss degradation — the most dangerous outcome
- The configurable z-score threshold lets engineers tune this trade-off

### Decision Support

The dashboard helps maintenance engineers by:

1. **Triage** — Rank engines by predicted RUL to prioritise the most critical
2. **Validate** — Cross-reference RUL predictions with anomaly flags
3. **Plan** — Schedule maintenance during planned downtime windows
4. **Monitor** — Track degradation trends over time

**Escalation criteria:**
- RUL < 30 cycles → **Immediate attention** required
- RUL 30–60 cycles → **Schedule maintenance** at next opportunity
- Anomaly count > 5% of readings → **Investigate sensor health**

---

## Tech Stack

| Library        | Version | Purpose                              |
|----------------|---------|--------------------------------------|
| pandas         | ≥ 2.0   | Data loading and manipulation        |
| numpy          | ≥ 1.24  | Numerical operations                 |
| scikit-learn   | ≥ 1.3   | Machine learning (RandomForest, MinMaxScaler) |
| matplotlib     | ≥ 3.7   | Plotting engine                      |
| seaborn        | ≥ 0.12  | Statistical visualisation            |
| streamlit      | ≥ 1.28  | Interactive web dashboard            |
| joblib         | ≥ 1.3   | Model serialisation                  |
| pytest         | ≥ 7.0   | Unit testing framework               |

---

## Testing

The test suite contains **75 unit tests** covering all source modules:

| Test File                    | Tests | Coverage Areas                                      |
|------------------------------|-------|-----------------------------------------------------|
| `test_data_loader.py`        | 17    | Loading, validation, schema checks, error handling  |
| `test_preprocessor.py`       | 18    | RUL computation, normalisation, feature splitting   |
| `test_anomaly_detector.py`   | 14    | Z-score detection, summaries, engine ranking        |
| `test_model_trainer.py`      | 14    | Training, evaluation, importance, persistence       |
| **Total**                    | **75**| All public functions tested                         |

Tests use synthetic fixtures (no real dataset required) defined in `tests/conftest.py`.

```bash
# Run all tests
pytest tests/ -v

# Expected output
# ============================= 75 passed in ~3s ==============================
```

---

## License

This project is for educational and research purposes. The CMAPSS dataset is provided by NASA and is publicly available for non-commercial use.
