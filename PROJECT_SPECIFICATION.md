# Engine Performance Diagnostics & Predictive Maintenance System

## Complete Project Specification

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Dataset Description](#3-dataset-description)
4. [Project Architecture](#4-project-architecture)
5. [Folder Structure](#5-folder-structure)
6. [Module Specifications](#6-module-specifications)
7. [Feature Checklist](#7-feature-checklist)
8. [Dashboard Specification](#8-dashboard-specification)
9. [Testing Outline](#9-testing-outline)
10. [Documentation Outline](#10-documentation-outline)
11. [Git Workflow Plan](#11-git-workflow-plan)
12. [Development Roadmap](#12-development-roadmap)
13. [Engineering Relevance](#13-engineering-relevance)

---

## 1. Project Overview

**Project Name:** Engine RUL Prediction & Diagnostics System  
**Type:** Data Science + Engineering  
**Domain:** Predictive Maintenance / Industrial Engine Analytics  
**Interface:** Interactive Streamlit Dashboard  
**Language:** Python

### Objective

Build a Python-based Engine Analytics and Remaining Useful Life (RUL) Prediction System that:

- Loads and validates the NASA CMAPSS FD001 turbofan engine degradation dataset
- Processes, transforms, and engineers features from raw sensor data
- Detects anomalies in engine performance data
- Identifies degradation patterns across engine lifecycles
- Trains a machine learning model to predict Remaining Useful Life (RUL)
- Presents all insights through an interactive Streamlit dashboard
- Communicates actionable engineering insights for maintenance decision-making

### Design Philosophy

| Principle        | Description                                                                                    |
| ---------------- | ---------------------------------------------------------------------------------------------- |
| **Modularity**   | Each concern (loading, processing, detection, modeling, visualization) lives in its own module |
| **Readability**  | Clean, well-documented code that reads like documentation                                      |
| **Reusability**  | Functions designed for reuse across modules and future projects                                |
| **Educational**  | Structured to teach data engineering and ML workflow                                           |
| **Professional** | Simulates a real-world industrial analytics system                                             |

---

## 2. Problem Statement

Turbofan engines operate under extreme conditions and degrade over time. Unplanned engine failures lead to:

- Catastrophic safety risks
- Costly unscheduled maintenance
- Fleet downtime and operational disruption

**Goal:** Given multivariate time-series sensor data from engines run-to-failure, predict how many operational cycles each engine has remaining before failure (Remaining Useful Life — RUL).

**Business Value:**

- Transition from reactive maintenance to **predictive maintenance**
- Optimize maintenance scheduling windows
- Reduce costs by avoiding both premature and late maintenance
- Improve fleet reliability and safety

---

## 3. Dataset Description

### Source

NASA Prognostics Center – Commercial Modular Aero-Propulsion System Simulation (CMAPSS)  
**Subset Used:** FD001 (single operating condition, single fault mode)

### Files

| File              | Description                           | Rows (approx.) |
| ----------------- | ------------------------------------- | -------------- |
| `train_FD001.txt` | Run-to-failure engine data (training) | ~20,631        |
| `test_FD001.txt`  | Partial engine data (testing)         | ~13,096        |
| `RUL_FD001.txt`   | True RUL values for test engines      | 100            |

### Column Schema (26 columns)

| Index | Column Name                | Description                                  |
| ----- | -------------------------- | -------------------------------------------- |
| 0     | `engine_id`                | Engine unit number (1–100 train, 1–100 test) |
| 1     | `cycle`                    | Time cycle index                             |
| 2     | `op_setting_1`             | Operational setting 1                        |
| 3     | `op_setting_2`             | Operational setting 2                        |
| 4     | `op_setting_3`             | Operational setting 3                        |
| 5–25  | `sensor_1` ... `sensor_21` | 21 sensor measurements                       |

### Data Characteristics

- **No column headers** in raw files (space-delimited)
- **No explicit missing values** (but validation still required)
- Sensors have different scales and ranges
- Some sensors are nearly constant (low variance) → candidates for removal
- FD001 uses a single operating condition and single fault mode (HPC degradation)

### RUL Definition

For training data, RUL is computed as:

```
RUL = max_cycle_for_engine - current_cycle
```

The last row for each engine represents cycle of failure (RUL = 0).

---

## 4. Project Architecture

### High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD                   │
│                       (app.py)                          │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐  │
│  │ Dataset  │ │  Data    │ │Degradation│ │ Anomaly   │  │
│  │ Overview │ │ Quality  │ │ Analysis │ │ Detection │  │
│  └──────────┘ └──────────┘ └──────────┘ └───────────┘  │
│  ┌──────────┐ ┌──────────┐                              │
│  │   RUL    │ │Engineering│                              │
│  │Prediction│ │ Insights │                              │
│  └──────────┘ └──────────┘                              │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│                   CORE MODULES (src/)                   │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ data_loader  │→ │ preprocessor │→ │   anomaly     │  │
│  │              │  │              │  │  _detector    │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
│                           │                    │        │
│                           ▼                    ▼        │
│                    ┌──────────────┐  ┌───────────────┐  │
│                    │   model      │  │  visualizer   │  │
│                    │  _trainer    │  │               │  │
│                    └──────────────┘  └───────────────┘  │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│                     DATA LAYER                          │
│           data/raw/  →  data/processed/                 │
│           train_FD001.txt   train_processed.csv         │
│           test_FD001.txt    test_processed.csv          │
│           RUL_FD001.txt                                 │
└─────────────────────────────────────────────────────────┘
```

### Data Flow

```
Raw .txt files
      │
      ▼
[data_loader.py] ─── Load, assign columns, validate structure
      │
      ▼
[preprocessor.py] ── Compute RUL, scale features, engineer features,
      │                drop low-variance sensors
      ▼
      ├──► [anomaly_detector.py] ── Detect anomalies, flag engines
      │
      └──► [model_trainer.py] ──── Train model, evaluate, extract
                                    feature importance
      │
      ▼
[visualizer.py] ──── Generate all plots and charts
      │
      ▼
[app.py] ─────────── Orchestrate and render Streamlit dashboard
```

### Module Dependency Graph

```
app.py
├── src/data_loader.py        (no internal dependencies)
├── src/preprocessor.py        (depends on: data_loader output)
├── src/anomaly_detector.py    (depends on: preprocessor output)
├── src/model_trainer.py       (depends on: preprocessor output)
└── src/visualizer.py          (depends on: all module outputs)
```

---

## 5. Folder Structure

```
RUL/
│
├── app.py                          # Streamlit entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── PROJECT_SPECIFICATION.md        # This file
├── .gitignore                      # Git ignore rules
│
├── src/                            # Core source modules
│   ├── __init__.py                 # Package init
│   ├── data_loader.py              # Dataset loading & validation
│   ├── preprocessor.py             # Data processing & transformation
│   ├── anomaly_detector.py         # Anomaly detection logic
│   ├── model_trainer.py            # ML model training & evaluation
│   └── visualizer.py               # All plotting & visualization functions
│
├── data/                           # Dataset directory
│   ├── raw/                        # Original CMAPSS files
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   └── processed/                  # Processed/transformed data (generated)
│       └── .gitkeep
│
├── models/                         # Saved trained models (generated)
│   └── .gitkeep
│
├── tests/                          # Test suite
│   ├── __init__.py
│   ├── conftest.py                 # Shared pytest fixtures
│   ├── test_data_loader.py         # Tests for data loading
│   ├── test_preprocessor.py        # Tests for preprocessing
│   ├── test_anomaly_detector.py    # Tests for anomaly detection
│   └── test_model_trainer.py       # Tests for model training
│
└── notebooks/                      # Exploratory analysis (optional)
    └── exploration.ipynb
```

### Directory Purposes

| Directory         | Purpose                                                   |
| ----------------- | --------------------------------------------------------- |
| `src/`            | All reusable Python modules — the core logic              |
| `data/raw/`       | Immutable raw dataset files (not tracked in Git if large) |
| `data/processed/` | Generated processed files (not tracked in Git)            |
| `models/`         | Serialized trained models via joblib (not tracked in Git) |
| `tests/`          | pytest unit and validation tests                          |
| `notebooks/`      | Optional Jupyter notebooks for exploration                |

---

## 6. Module Specifications

### 6.1 `src/data_loader.py` — Dataset Loading & Validation

**Responsibility:** Load raw CMAPSS text files, assign column names, validate structure and integrity.

| Function                      | Input             | Output          | Description                                                     |
| ----------------------------- | ----------------- | --------------- | --------------------------------------------------------------- |
| `load_dataset(filepath)`      | Path to .txt file | `pd.DataFrame`  | Read space-delimited file, assign 26 column names               |
| `load_rul(filepath)`          | Path to RUL file  | `pd.Series`     | Load true RUL values for test set                               |
| `validate_columns(df)`        | DataFrame         | `bool` + report | Assert expected 26 columns present                              |
| `validate_data_integrity(df)` | DataFrame         | `dict`          | Check for nulls, negative cycles, duplicate rows, sensor ranges |
| `get_dataset_summary(df)`     | DataFrame         | `dict`          | Return shape, engine count, cycle stats, basic info             |

**Validation Checks:**

- [ ] Correct number of columns (26)
- [ ] Column names match expected schema
- [ ] No null/NaN values
- [ ] `engine_id` values are positive integers
- [ ] `cycle` values are positive and sequential per engine
- [ ] Sensor values are within physically reasonable ranges
- [ ] No fully duplicated rows

---

### 6.2 `src/preprocessor.py` — Data Processing & Transformation

**Responsibility:** Compute RUL, normalize features, engineer features, handle low-variance sensors.

| Function                                       | Input                         | Output                      | Description                                         |
| ---------------------------------------------- | ----------------------------- | --------------------------- | --------------------------------------------------- |
| `compute_rul(df)`                              | Training DataFrame            | DataFrame with `RUL` column | `RUL = max_cycle - current_cycle` per engine        |
| `identify_low_variance_sensors(df, threshold)` | DataFrame, variance threshold | `list[str]`                 | Return sensor columns with variance below threshold |
| `drop_low_variance(df, columns)`               | DataFrame, column list        | DataFrame                   | Remove specified columns                            |
| `normalize_features(df, columns)`              | DataFrame, feature columns    | DataFrame, scaler           | MinMaxScaler or StandardScaler normalization        |
| `prepare_features_and_target(df)`              | Processed DataFrame           | `X, y`                      | Split into feature matrix and RUL target            |
| `get_processing_summary(df_before, df_after)`  | Two DataFrames                | `dict`                      | Summarize what changed during processing            |

**Processing Pipeline:**

1. Compute RUL for training data
2. Identify and remove low-variance sensors (e.g., `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`)
3. Drop `op_setting_3` (constant in FD001)
4. Normalize remaining sensor columns
5. Retain `engine_id` and `cycle` as identifiers (not features)

---

### 6.3 `src/anomaly_detector.py` — Anomaly Detection

**Responsibility:** Detect abnormal engine behavior using statistical or unsupervised methods.

| Function                                          | Input                                     | Output                             | Description                                            |
| ------------------------------------------------- | ----------------------------------------- | ---------------------------------- | ------------------------------------------------------ |
| `detect_anomalies_zscore(df, columns, threshold)` | DataFrame, sensor cols, z-score threshold | DataFrame with `is_anomaly` column | Flag rows where any sensor exceeds z-score threshold   |
| `get_anomaly_summary(df)`                         | DataFrame with anomaly flags              | `dict`                             | Count anomalies per engine, total anomalies, % flagged |
| `get_anomalous_engines(df, min_anomalies)`        | DataFrame, threshold count                | `list[int]`                        | Return engine IDs with anomaly count above threshold   |
| `get_anomaly_details(df, engine_id)`              | DataFrame, engine ID                      | DataFrame                          | Return anomaly rows for a specific engine              |

**Detection Method:**  
Z-score based detection (|z| > 3 or configurable threshold) across selected sensor columns.

**Why Z-score:**

- Simple, interpretable, no training required
- Appropriate for sensor data with roughly normal distributions
- Easy to explain in engineering context
- Configurable sensitivity via threshold parameter

---

### 6.4 `src/model_trainer.py` — ML Model Training & Evaluation

**Responsibility:** Train a regression model to predict RUL, evaluate performance, extract feature importance.

| Function                                       | Input                  | Output                    | Description                 |
| ---------------------------------------------- | ---------------------- | ------------------------- | --------------------------- |
| `train_model(X_train, y_train)`                | Feature matrix, target | Trained model             | Train RandomForestRegressor |
| `evaluate_model(model, X_test, y_test)`        | Model, test data       | `dict` with RMSE, MAE, R² | Compute regression metrics  |
| `get_feature_importance(model, feature_names)` | Model, column names    | `pd.DataFrame`            | Sorted feature importance   |
| `get_predictions(model, X_test)`               | Model, features        | `np.array`                | Generate RUL predictions    |
| `save_model(model, filepath)`                  | Model, path            | None                      | Serialize model via joblib  |
| `load_model(filepath)`                         | Path                   | Model                     | Load serialized model       |

**Model Choice:** `RandomForestRegressor`

**Justification:**

- Handles non-linear relationships well
- Provides feature importance natively
- Robust to outliers
- No extensive hyperparameter tuning required for baseline
- Interpretable for engineering stakeholders

**Evaluation Metrics:**
| Metric | Purpose |
|--------|---------|
| RMSE | Primary error metric — penalizes large errors |
| MAE | Average absolute prediction error |
| R² | Proportion of variance explained |

**Train/Test Strategy:**

- Use CMAPSS provided train/test split
- Training: `train_FD001.txt` (engines run to failure)
- Testing: `test_FD001.txt` + `RUL_FD001.txt` (partial runs with known RUL)

---

### 6.5 `src/visualizer.py` — Visualization Functions

**Responsibility:** Generate all plots used in the Streamlit dashboard and analysis.

| Function                                                    | Input                          | Output              | Description                                     |
| ----------------------------------------------------------- | ------------------------------ | ------------------- | ----------------------------------------------- |
| `plot_sensor_trends(df, engine_id, sensors)`                | DataFrame, engine, sensor list | `matplotlib.Figure` | Line plots of sensor values over cycles         |
| `plot_degradation(df, engine_ids)`                          | DataFrame, engine list         | `Figure`            | RUL vs cycle for selected engines               |
| `plot_correlation_heatmap(df, columns)`                     | DataFrame, columns             | `Figure`            | Sensor correlation matrix                       |
| `plot_sensor_distributions(df, columns)`                    | DataFrame, columns             | `Figure`            | Histogram/KDE for sensor distributions          |
| `plot_anomalies(df, engine_id, sensor)`                     | Anomaly-flagged DataFrame      | `Figure`            | Scatter plot highlighting anomaly points        |
| `plot_actual_vs_predicted(y_actual, y_predicted)`           | Arrays                         | `Figure`            | Scatter plot with diagonal reference            |
| `plot_prediction_error_distribution(y_actual, y_predicted)` | Arrays                         | `Figure`            | Histogram of prediction residuals               |
| `plot_feature_importance(importance_df, top_n)`             | DataFrame, count               | `Figure`            | Horizontal bar chart of feature importance      |
| `plot_rul_distribution(df)`                                 | DataFrame with RUL             | `Figure`            | Distribution of RUL values                      |
| `plot_engine_lifecycle(df, engine_id)`                      | DataFrame, engine              | `Figure`            | Multi-sensor overlay for one engine's lifecycle |

**Plotting Standards:**

- Use `matplotlib` + `seaborn` for all plots
- Consistent color palette across the dashboard
- All plots must have: title, axis labels, legend (where applicable)
- Figures returned as objects (not shown inline) for Streamlit rendering
- Use `plt.tight_layout()` for clean spacing

---

### 6.6 `app.py` — Streamlit Dashboard Entry Point

**Responsibility:** Orchestrate all modules and render the interactive dashboard.

**Not a monolith** — `app.py` should:

- Import and call functions from `src/` modules
- Handle Streamlit layout, widgets, and user interaction
- Contain minimal logic — delegate to modules

---

## 7. Feature Checklist

### 7.1 Dataset Handling

- [ ] Load `train_FD001.txt` with correct parsing
- [ ] Load `test_FD001.txt` with correct parsing
- [ ] Load `RUL_FD001.txt`
- [ ] Assign 26 column names (`engine_id`, `cycle`, `op_setting_1-3`, `sensor_1-21`)
- [ ] Validate column count and names
- [ ] Check for missing/null values
- [ ] Validate sensor value ranges
- [ ] Validate `engine_id` and `cycle` integrity
- [ ] Display dataset summary (shape, dtypes, engine count)

### 7.2 Data Processing & Transformation

- [ ] Compute RUL as `max_cycle - current_cycle` per engine
- [ ] Identify low-variance sensors
- [ ] Remove low-variance sensors
- [ ] Normalize sensor features (MinMaxScaler or StandardScaler)
- [ ] Separate features (X) from target (y = RUL)
- [ ] Support filtering by specific engine IDs
- [ ] Generate processing summary report

### 7.3 Data Quality Analysis

- [ ] Missing value count per column
- [ ] Statistical summary (mean, std, min, max, quartiles)
- [ ] Sensor distribution plots
- [ ] Correlation heatmap across sensors
- [ ] Data validation pass/fail report

### 7.4 Degradation & Pattern Analysis

- [ ] Plot cycle vs RUL for individual engines
- [ ] Plot sensor trends over engine lifecycle
- [ ] Compare degradation across multiple engines
- [ ] Identify which sensors show clear degradation trends
- [ ] Multi-engine overlay comparison

### 7.5 Anomaly Detection

- [ ] Z-score anomaly detection across sensor columns
- [ ] Configurable threshold (default: 3.0)
- [ ] Flag anomalous rows in dataframe
- [ ] Count anomalies per engine
- [ ] Identify most anomalous engines
- [ ] Visualize anomaly points on sensor trend plots
- [ ] Anomaly summary statistics

### 7.6 Machine Learning — RUL Prediction

- [ ] Train RandomForestRegressor on processed training data
- [ ] Predict RUL for test engines
- [ ] Compute RMSE
- [ ] Compute MAE
- [ ] Compute R² score
- [ ] Generate Actual vs Predicted scatter plot
- [ ] Generate prediction error distribution
- [ ] Extract and display feature importance (top N)
- [ ] Save trained model via joblib
- [ ] Load saved model for reuse

### 7.7 Interactive Dashboard (Streamlit)

- [ ] Sidebar navigation or tab-based sections
- [ ] **Section 1:** Dataset Overview — shape, engine count, sample rows
- [ ] **Section 2:** Data Quality — missing values, statistics, distributions
- [ ] **Section 3:** Degradation Analysis — sensor trends, RUL curves, engine selector
- [ ] **Section 4:** Anomaly Detection — anomaly visualization, summary table, engine selector
- [ ] **Section 5:** RUL Prediction — metrics display, Actual vs Predicted, feature importance
- [ ] **Section 6:** Engineering Insights — interpretations, maintenance recommendations
- [ ] Engine ID selector widget (sidebar or inline)
- [ ] Sensor multi-selector widget
- [ ] Responsive layout with `st.columns()` where appropriate

### 7.8 Engineering Insights

- [ ] Identify top sensors influencing RUL (from feature importance)
- [ ] Describe degradation patterns observed in data
- [ ] Explain how predictive maintenance reduces risk
- [ ] Explain how anomaly detection supports reliability
- [ ] Present insights in plain engineering language (not just ML jargon)

---

## 8. Dashboard Specification

### Layout Design

```
┌──────────────────────────────────────────────────────────────┐
│  SIDEBAR                          MAIN CONTENT AREA          │
│  ┌────────────────┐               ┌────────────────────────┐ │
│  │ Navigation     │               │                        │ │
│  │ ○ Overview     │               │   [Active Section      │ │
│  │ ○ Data Quality │               │    Content Renders      │ │
│  │ ○ Degradation  │               │    Here]               │ │
│  │ ○ Anomalies    │               │                        │ │
│  │ ○ Prediction   │               │                        │ │
│  │ ○ Insights     │               │                        │ │
│  ├────────────────┤               │                        │ │
│  │ Filters        │               │                        │ │
│  │ Engine ID: [▼] │               │                        │ │
│  │ Sensors:  [▼▼] │               │                        │ │
│  └────────────────┘               └────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

### Section Details

#### Section 1: Dataset Overview

| Element     | Type            | Content                                              |
| ----------- | --------------- | ---------------------------------------------------- |
| Title       | `st.header`     | "Dataset Overview"                                   |
| Metrics row | `st.metric` x 4 | Total Engines, Total Rows, Total Sensors, Avg Cycles |
| Sample data | `st.dataframe`  | First 10 rows of dataset                             |
| Column info | `st.table`      | Column name, dtype, non-null count                   |

#### Section 2: Data Quality

| Element             | Type                        | Content                                      |
| ------------------- | --------------------------- | -------------------------------------------- |
| Validation report   | `st.success` / `st.warning` | Pass/fail for each validation check          |
| Missing values      | `st.table`                  | Column-wise missing count (expect all zeros) |
| Statistics          | `st.dataframe`              | `df.describe()` output                       |
| Distribution plots  | `st.pyplot`                 | Sensor histograms                            |
| Correlation heatmap | `st.pyplot`                 | Sensor-to-sensor correlation matrix          |

#### Section 3: Degradation Analysis

| Element                 | Type             | Content                            |
| ----------------------- | ---------------- | ---------------------------------- |
| Engine selector         | `st.selectbox`   | Choose engine ID(s)                |
| Sensor selector         | `st.multiselect` | Choose sensors to plot             |
| RUL curve               | `st.pyplot`      | Cycle vs RUL for selected engine   |
| Sensor trends           | `st.pyplot`      | Selected sensors over cycles       |
| Multi-engine comparison | `st.pyplot`      | Overlay multiple engine RUL curves |

#### Section 4: Anomaly Detection

| Element               | Type           | Content                                           |
| --------------------- | -------------- | ------------------------------------------------- |
| Threshold slider      | `st.slider`    | Z-score threshold (1.0 – 5.0, default 3.0)        |
| Summary metrics       | `st.metric`    | Total anomalies, % flagged, most anomalous engine |
| Anomaly table         | `st.dataframe` | Anomalous rows for selected engine                |
| Anomaly plot          | `st.pyplot`    | Sensor trend with anomaly points highlighted      |
| Engine anomaly counts | `st.bar_chart` | Bar chart of anomaly count per engine             |

#### Section 5: RUL Prediction

| Element             | Type            | Content                    |
| ------------------- | --------------- | -------------------------- |
| Metrics             | `st.metric` x 3 | RMSE, MAE, R²              |
| Actual vs Predicted | `st.pyplot`     | Scatter with diagonal line |
| Error distribution  | `st.pyplot`     | Residual histogram         |
| Feature importance  | `st.pyplot`     | Top 10 features bar chart  |

#### Section 6: Engineering Insights

| Element                    | Type          | Content                                  |
| -------------------------- | ------------- | ---------------------------------------- |
| Key findings               | `st.markdown` | Bullet-point insights                    |
| Sensor influence           | `st.info`     | Top sensors and their physical meaning   |
| Maintenance interpretation | `st.markdown` | What the model means for scheduling      |
| Anomaly interpretation     | `st.markdown` | How anomalies map to real-world failures |

---

## 9. Testing Outline

### Testing Framework

- **pytest** (with `conftest.py` for shared fixtures)

### Test File Structure

#### `tests/conftest.py` — Shared Fixtures

| Fixture             | Scope   | Description                                               |
| ------------------- | ------- | --------------------------------------------------------- |
| `sample_train_df`   | session | Small synthetic DataFrame mimicking train_FD001 structure |
| `sample_test_df`    | session | Small synthetic DataFrame mimicking test_FD001 structure  |
| `sample_rul_series` | session | Small synthetic RUL Series                                |
| `raw_data_path`     | session | Path to test data files                                   |

#### `tests/test_data_loader.py`

| Test                                         | What It Validates                  |
| -------------------------------------------- | ---------------------------------- |
| `test_load_dataset_returns_dataframe`        | Output is a pandas DataFrame       |
| `test_load_dataset_correct_columns`          | 26 columns with expected names     |
| `test_load_dataset_correct_shape`            | Non-empty with expected dimensions |
| `test_load_rul_returns_series`               | RUL file loads as Series           |
| `test_validate_columns_pass`                 | Valid DataFrame passes validation  |
| `test_validate_columns_fail`                 | DataFrame with wrong columns fails |
| `test_validate_data_integrity_no_nulls`      | Detects absence of nulls           |
| `test_validate_data_integrity_catches_nulls` | Detects injected nulls             |
| `test_dataset_summary_keys`                  | Summary dict has required keys     |

#### `tests/test_preprocessor.py`

| Test                                         | What It Validates                                 |
| -------------------------------------------- | ------------------------------------------------- |
| `test_compute_rul_correctness`               | RUL = max_cycle - current_cycle for known data    |
| `test_compute_rul_last_cycle_is_zero`        | Last cycle of each engine has RUL = 0             |
| `test_compute_rul_column_added`              | `RUL` column is present after computation         |
| `test_identify_low_variance_returns_list`    | Returns list of column names                      |
| `test_normalize_features_range`              | Normalized values within [0, 1] or standard range |
| `test_prepare_features_excludes_identifiers` | `engine_id`, `cycle` not in feature matrix        |
| `test_prepare_features_target_shape`         | X and y have compatible shapes                    |

#### `tests/test_anomaly_detector.py`

| Test                                    | What It Validates                      |
| --------------------------------------- | -------------------------------------- |
| `test_detect_anomalies_adds_flag`       | `is_anomaly` column added              |
| `test_detect_anomalies_flag_is_boolean` | Flag column is bool type               |
| `test_anomaly_summary_keys`             | Summary has expected keys              |
| `test_no_anomalies_normal_data`         | Clean data produces zero/few anomalies |
| `test_detects_injected_anomalies`       | Extreme values are correctly flagged   |

#### `tests/test_model_trainer.py`

| Test                                  | What It Validates                                       |
| ------------------------------------- | ------------------------------------------------------- |
| `test_train_model_returns_model`      | Returns a fitted model object                           |
| `test_evaluate_model_has_rmse`        | Metrics dict contains `rmse`                            |
| `test_evaluate_model_has_r2`          | Metrics dict contains `r2`                              |
| `test_evaluate_model_has_mae`         | Metrics dict contains `mae`                             |
| `test_r2_positive`                    | R² score is positive (model better than mean)           |
| `test_feature_importance_length`      | Feature importance matches feature count                |
| `test_feature_importance_sums_to_one` | Importance values sum to ~1.0                           |
| `test_save_and_load_model`            | Saved model can be loaded and produces same predictions |

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_data_loader.py -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 10. Documentation Outline

### 10.1 README.md Structure

```markdown
# Engine RUL Prediction & Diagnostics System

## Overview

[2-3 paragraph project description]

## Problem Statement

[Why predicting engine RUL matters]

## Dataset

[CMAPSS FD001 description, source link, column schema]

## Features

[Bullet list of all capabilities]

## Architecture

[Data flow diagram, module descriptions]

## Quick Start

### Prerequisites

- Python 3.9+
- pip

### Installation

[Step-by-step instructions]

### Download Dataset

[Where to get CMAPSS files and where to place them]

### Run the Dashboard

[streamlit run app.py]

### Run Tests

[pytest commands]

## Project Structure

[Folder tree with descriptions]

## Module Documentation

[Brief description of each module's purpose and key functions]

## Example Outputs

[Screenshots or descriptions of dashboard sections]

## Engineering Interpretation

[How results map to real-world engine maintenance]

## Tech Stack

[List of libraries with versions]

## License

[License info]
```

### 10.2 Inline Documentation Standards

Every module must include:

- **Module docstring:** Purpose, author, dependencies
- **Function docstrings:** Google-style with Args, Returns, Raises, Example
- **Inline comments:** For non-obvious logic only (avoid commenting obvious code)

Example function docstring format:

```python
def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Remaining Useful Life for each engine in the dataset.

    RUL is calculated as the difference between the maximum cycle
    number for each engine and the current cycle number.

    Args:
        df: DataFrame containing 'engine_id' and 'cycle' columns.

    Returns:
        DataFrame with an additional 'RUL' column.

    Raises:
        ValueError: If required columns are missing.

    Example:
        >>> processed_df = compute_rul(raw_df)
        >>> processed_df['RUL'].min()
        0
    """
```

### 10.3 Engineering Relevance Section (in README)

Must address:

1. **Engine Diagnostics Context**
   - What CMAPSS simulates
   - How sensor data reflects engine health
   - What each sensor group represents (temperature, pressure, speed, etc.)

2. **Predictive Maintenance Value**
   - Cost of unplanned vs planned maintenance
   - How RUL prediction enables condition-based maintenance
   - Transition from time-based to condition-based scheduling

3. **Anomaly Detection in Industry**
   - Role of anomaly detection in fleet monitoring
   - How flagged anomalies trigger inspection workflows
   - False positive vs false negative trade-offs

4. **Decision Support**
   - How dashboards support maintenance engineers
   - Interpreting model confidence and prediction error
   - Escalation criteria based on predicted RUL and anomaly counts

---

## 11. Git Workflow Plan

### Repository Initialization

```bash
git init
git add .gitignore
git commit -m "init: initialize repository with .gitignore"
```

### .gitignore Contents

```
# Python
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
dist/
build/
*.egg

# Virtual Environment
.venv/
venv/
env/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Data files (large)
data/raw/*.txt
data/processed/

# Models
models/*.joblib
models/*.pkl

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/
```

### Commit Stages

| Stage | Branch | Commit Message                                 | Contents                                                                       |
| ----- | ------ | ---------------------------------------------- | ------------------------------------------------------------------------------ |
| 1     | `main` | `init: project structure and configuration`    | Folder structure, `.gitignore`, `requirements.txt`, empty `__init__.py` files  |
| 2     | `main` | `feat: add data loading and validation module` | `src/data_loader.py` with all loading/validation functions                     |
| 3     | `main` | `feat: add data preprocessing module`          | `src/preprocessor.py` with RUL computation, normalization, feature engineering |
| 4     | `main` | `feat: add anomaly detection module`           | `src/anomaly_detector.py` with z-score detection                               |
| 5     | `main` | `feat: add ML model training module`           | `src/model_trainer.py` with RandomForest training/evaluation                   |
| 6     | `main` | `feat: add visualization module`               | `src/visualizer.py` with all plotting functions                                |
| 7     | `main` | `feat: add Streamlit dashboard`                | `app.py` with all dashboard sections                                           |
| 8     | `main` | `test: add unit tests for all modules`         | `tests/` directory with all test files                                         |
| 9     | `main` | `docs: add README and project documentation`   | `README.md` with full documentation                                            |
| 10    | `main` | `refactor: final cleanup and polish`           | Code cleanup, docstring review, formatting                                     |

### Commit Message Convention

```
<type>: <short description>

Types:
  init:     Project initialization
  feat:     New feature or module
  fix:      Bug fix
  test:     Adding or updating tests
  docs:     Documentation changes
  refactor: Code restructuring without behavior change
  style:    Formatting, linting (no logic change)
  chore:    Maintenance tasks (dependencies, configs)
```

---

## 12. Development Roadmap

### Phase 1: Foundation (Commits 1–2)

**Goal:** Project skeleton + data loading

| Task                       | Deliverable                             | Verification                                   |
| -------------------------- | --------------------------------------- | ---------------------------------------------- |
| Create folder structure    | All directories and `__init__.py` files | Folder tree matches spec                       |
| Write `requirements.txt`   | Dependency list with versions           | `pip install -r requirements.txt` succeeds     |
| Implement `data_loader.py` | Loading and validation functions        | Can load `train_FD001.txt` and display summary |
| Verify with sample data    | Manual test in Python REPL              | DataFrame with 26 columns, correct shape       |

### Phase 2: Processing (Commit 3)

**Goal:** Transform raw data into model-ready features

| Task                             | Deliverable                       | Verification                      |
| -------------------------------- | --------------------------------- | --------------------------------- |
| Implement RUL computation        | `compute_rul()` function          | Last cycle per engine has RUL = 0 |
| Implement low-variance detection | `identify_low_variance_sensors()` | Returns expected constant sensors |
| Implement normalization          | `normalize_features()`            | Feature values in expected range  |
| Implement feature/target split   | `prepare_features_and_target()`   | X excludes identifiers, y is RUL  |

### Phase 3: Anomaly Detection (Commit 4)

**Goal:** Detect and report abnormal engine behavior

| Task                             | Deliverable                 | Verification                                |
| -------------------------------- | --------------------------- | ------------------------------------------- |
| Implement z-score detection      | `detect_anomalies_zscore()` | Flags extreme values correctly              |
| Implement anomaly summary        | `get_anomaly_summary()`     | Returns counts and percentages              |
| Implement engine-level reporting | `get_anomalous_engines()`   | Identifies engines with high anomaly counts |

### Phase 4: Model Training (Commit 5)

**Goal:** Train and evaluate RUL prediction model

| Task                         | Deliverable                     | Verification                         |
| ---------------------------- | ------------------------------- | ------------------------------------ |
| Implement model training     | `train_model()`                 | Returns fitted RandomForestRegressor |
| Implement evaluation         | `evaluate_model()`              | Returns RMSE, MAE, R² dictionary     |
| Implement feature importance | `get_feature_importance()`      | Sorted DataFrame of importances      |
| Implement model persistence  | `save_model()` / `load_model()` | Model survives save/load cycle       |

### Phase 5: Visualization (Commit 6)

**Goal:** Create all plotting functions

| Task                           | Deliverable                                                 | Verification                         |
| ------------------------------ | ----------------------------------------------------------- | ------------------------------------ |
| Sensor trend plots             | `plot_sensor_trends()`                                      | Clear line plots with labels         |
| Degradation plots              | `plot_degradation()`                                        | RUL curves for selected engines      |
| Anomaly visualization          | `plot_anomalies()`                                          | Anomaly points highlighted on trends |
| Model performance plots        | `plot_actual_vs_predicted()`                                | Scatter with reference line          |
| Feature importance plot        | `plot_feature_importance()`                                 | Sorted horizontal bar chart          |
| Distribution/correlation plots | `plot_sensor_distributions()`, `plot_correlation_heatmap()` | Clean, labeled outputs               |

### Phase 6: Dashboard Integration (Commit 7)

**Goal:** Assemble everything into Streamlit dashboard

| Task                     | Deliverable                         | Verification                     |
| ------------------------ | ----------------------------------- | -------------------------------- |
| Dashboard structure      | Sidebar + 6 sections                | Navigation works                 |
| Dataset overview section | Summary metrics + sample data       | Correct numbers displayed        |
| Data quality section     | Validation + stats + distributions  | All checks shown                 |
| Degradation section      | Interactive engine/sensor selection | Plots update on selection change |
| Anomaly section          | Threshold slider + visualizations   | Anomalies update with threshold  |
| Prediction section       | Metrics + plots                     | All metrics and charts render    |
| Insights section         | Engineering text + interpretations  | Clear, actionable insights       |

### Phase 7: Testing (Commit 8)

**Goal:** Comprehensive test coverage

| Task                   | Deliverable                | Verification                |
| ---------------------- | -------------------------- | --------------------------- |
| Shared fixtures        | `conftest.py`              | Fixtures load without error |
| Data loader tests      | `test_data_loader.py`      | All tests pass              |
| Preprocessor tests     | `test_preprocessor.py`     | All tests pass              |
| Anomaly detector tests | `test_anomaly_detector.py` | All tests pass              |
| Model trainer tests    | `test_model_trainer.py`    | All tests pass              |
| Full test run          | `pytest tests/ -v`         | All green, no warnings      |

### Phase 8: Documentation (Commit 9)

**Goal:** Complete project documentation

| Task                  | Deliverable                    | Verification                              |
| --------------------- | ------------------------------ | ----------------------------------------- |
| README.md             | Full documentation             | All sections present                      |
| Docstrings            | All functions documented       | `help(module)` shows docs                 |
| Architecture docs     | Data flow + diagrams in README | Clear and accurate                        |
| Engineering relevance | Interpretation section         | Non-technical stakeholders can understand |

### Phase 9: Polish (Commit 10)

**Goal:** Final quality pass

| Task                  | Deliverable            | Verification                            |
| --------------------- | ---------------------- | --------------------------------------- |
| Code formatting       | Consistent style       | PEP 8 compliant                         |
| Remove dead code      | Clean codebase         | No unused imports or functions          |
| Final dashboard test  | End-to-end run         | `streamlit run app.py` works completely |
| Review all docstrings | Complete documentation | No undocumented public functions        |

---

## 13. Engineering Relevance

### Why This Project Matters

This project directly simulates the kind of system used by:

- **Airline maintenance teams** for fleet health monitoring
- **Engine manufacturers** (GE, Rolls-Royce, Pratt & Whitney) for prognostics
- **Military aviation** for mission readiness assessment
- **Power generation** for gas turbine maintenance planning

### Competency Alignment

| Competency                                | How This Project Demonstrates It                 |
| ----------------------------------------- | ------------------------------------------------ |
| Develop, test, maintain Python apps       | Modular Python project with pytest suite         |
| Work with large-scale engine datasets     | CMAPSS dataset loading, validation, processing   |
| Data validation, cleaning, transformation | Integrity checks, RUL computation, normalization |
| Detect anomalies in performance data      | Z-score anomaly detection across sensors         |
| Identify degradation patterns             | Sensor trend analysis, lifecycle visualization   |
| Apply machine learning models             | RandomForest regression for RUL prediction       |
| Present insights via dashboards           | Streamlit interactive dashboard with 6 sections  |
| Write reusable, modular, documented code  | Clean module separation, Google-style docstrings |
| Follow professional Git workflow          | Structured commits, `.gitignore`, clean history  |
| Include testing and documentation         | pytest suite, README, architecture docs          |

### Sensor-to-Engineering Mapping

| Sensor Group                                                  | Physical Meaning              | Degradation Indicator                    |
| ------------------------------------------------------------- | ----------------------------- | ---------------------------------------- |
| `sensor_2`, `sensor_3`                                        | LPC/HPC outlet temperature    | Rising temperatures indicate degradation |
| `sensor_4`                                                    | LPT outlet temperature        | Thermal efficiency loss                  |
| `sensor_7`, `sensor_8`, `sensor_11`, `sensor_12`, `sensor_13` | Core/fan speeds and pressures | Performance deviation from baseline      |
| `sensor_9`                                                    | Physical fan speed            | RPM instability                          |
| `sensor_14`, `sensor_15`                                      | Bypass ratio related          | Efficiency changes                       |
| `sensor_17`                                                   | Bleed enthalpy                | Thermal system health                    |
| `sensor_20`, `sensor_21`                                      | Pressure measurements         | Compressor health indicators             |

---

## Appendix A: Requirements.txt Specification

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
streamlit>=1.28.0
joblib>=1.2.0
pytest>=7.4.0
```

---

## Appendix B: Key Design Decisions

| Decision               | Choice                       | Rationale                                                  |
| ---------------------- | ---------------------------- | ---------------------------------------------------------- |
| ML Model               | RandomForestRegressor        | Interpretable, robust, provides feature importance         |
| Anomaly Method         | Z-score                      | Simple, explainable, configurable, no training needed      |
| Normalization          | MinMaxScaler                 | Sensors have different scales; bounded [0,1] range         |
| Dashboard              | Streamlit                    | Rapid prototyping, Python-native, interactive widgets      |
| Testing                | pytest                       | Industry standard, fixtures, parametrize, clean syntax     |
| Model Persistence      | joblib                       | Efficient for scikit-learn models                          |
| Low-variance threshold | < 0.01 (after normalization) | Removes near-constant sensors that add noise               |
| RUL cap                | None (or optional max 125)   | FD001 best practice — clip RUL at 125 for piecewise linear |

### Optional Enhancement: RUL Clipping

In practice, RUL values above ~125 cycles provide no additional information (engine is "healthy"). A common approach:

```
RUL_clipped = min(RUL_raw, 125)
```

This converts the linear degradation assumption to a piecewise-linear model, which often improves prediction accuracy. This should be implemented as an **optional parameter** in `compute_rul()`.

---

_This specification is the complete blueprint for implementation. No code should be written until this specification is reviewed and approved._
