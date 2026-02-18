# Engine RUL Prediction using Machine Learning

This project predicts the **Remaining Useful Life (RUL)** of turbofan jet engines using sensor data from the NASA CMAPSS FD001 dataset. It includes data loading, preprocessing, anomaly detection, a Random Forest model for RUL prediction, and a Streamlit dashboard to visualize everything.

The idea behind this project is that instead of doing maintenance on a fixed schedule (which can be wasteful or too late), we can use sensor readings to predict when an engine is likely to fail and schedule maintenance accordingly.

---

## Table of Contents

- [Dataset](#dataset)
- [Features](#features)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Dashboard](#dashboard)
- [Tech Stack](#tech-stack)
- [Testing](#testing)

---

## Dataset

### NASA CMAPSS FD001

The CMAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset is from NASA. FD001 is the simplest version with one fault type and one operating condition.

- **100 training engines** + **100 test engines**
- **21 sensors** + **3 operational settings** per cycle
- Each engine runs from healthy until failure
- Total of 26 columns per row

### Column Format

The dataset has no headers. Columns are: `engine_id`, `cycle`, 3 operational settings, and 21 sensor readings (sensor_1 to sensor_21). Each sensor maps to a physical measurement like temperature, pressure, speed etc.

### Getting the Data

1. Download from [NASA Prognostics Data Repository](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6)
2. Put these files in `data/raw/`:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

---

## Features

- Load and validate CMAPSS dataset files (handles the headerless format)
- Compute RUL labels with configurable clipping (default 125 cycles)
- Remove low-variance sensors that don't carry useful information
- Normalize sensor values using Min-Max scaling
- Detect anomalies using Z-score method
- Train a Random Forest model to predict RUL
- Evaluate with RMSE, MAE, and R² metrics
- Save/load trained models with joblib
- 10 different plot types (trends, heatmaps, distributions, etc.)
- Interactive Streamlit dashboard with 6 sections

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
├── app.py                  # Streamlit dashboard (main entry point)
├── requirements.txt        # Dependencies
├── src/
│   ├── data_loader.py      # Loading and validating dataset files
│   ├── preprocessor.py     # RUL labels, normalization, feature prep
│   ├── anomaly_detector.py # Z-score based anomaly detection
│   ├── model_trainer.py    # Random Forest training and evaluation
│   └── visualizer.py       # All plotting functions
├── tests/                  # Unit tests (75 tests total)
├── data/raw/               # Put CMAPSS .txt files here
├── data/processed/         # Processed data output
└── models/                 # Saved models (.joblib)
```

---

## How It Works

1. **Data Loading** - `data_loader.py` reads the space-delimited CMAPSS files, assigns column names, and validates the data (checks for nulls, duplicates, correct schema etc.)

2. **Preprocessing** - `preprocessor.py` computes the RUL target variable, removes sensors that barely change (low variance), and normalizes the remaining features using Min-Max scaling

3. **Anomaly Detection** - `anomaly_detector.py` uses Z-scores to flag sensor readings that are abnormally far from the mean. You can adjust the threshold to be more or less sensitive

4. **Model Training** - `model_trainer.py` trains a Random Forest Regressor on the processed data and evaluates it using RMSE, MAE, and R²

5. **Visualization** - `visualizer.py` has 10 plotting functions that generate charts for sensor trends, degradation patterns, correlations, prediction results, etc.

6. **Dashboard** - `app.py` ties everything together in a Streamlit web app with sidebar navigation

---

## Dashboard

The dashboard has 6 sections:

- **Dataset Overview** - Basic stats about the data (engine count, cycles, etc.)
- **Data Quality** - Validation results and statistical summaries
- **Degradation Analysis** - Sensor trends and RUL curves for individual engines
- **Anomaly Detection** - Adjust threshold and see which engines have anomalies
- **RUL Prediction** - Model performance metrics, actual vs predicted plots
- **Engineering Insights** - Feature importance and what the results mean

---

## Tech Stack

- **pandas** - data manipulation
- **numpy** - numerical operations
- **scikit-learn** - Random Forest model and MinMaxScaler
- **matplotlib** / **seaborn** - plotting
- **streamlit** - web dashboard
- **joblib** - saving/loading models
- **pytest** - testing

---

## Testing

There are 75 unit tests that cover all the modules. They use synthetic data so you don't need the actual dataset to run them.

```bash
pytest tests/ -v
```

---

## License

This project is for educational purposes. The CMAPSS dataset is from NASA and is publicly available.
