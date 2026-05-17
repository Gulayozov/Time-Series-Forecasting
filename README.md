# Weather Temperature Time Series Forecasting

End-to-end deep learning project for **univariate temperature forecasting** on daily weather data. The work spans three real-world climate datasets, a shared modeling pipeline, and a structured comparison of feedforward and recurrent neural networks.

## Overview

Temperature follows strong temporal patterns—seasonality, trends, and short-term persistence. This repository builds **sequence-based regression models** that use the previous seven days of temperature to predict the next day. Four architectures are trained and evaluated under the same preprocessing and training setup:

| Model | Type | Role |
|-------|------|------|
| **ANN** | Feedforward (Dense) | Baseline that flattens the input window |
| **RNN** | SimpleRNN | Classic recurrent baseline |
| **LSTM** | Long Short-Term Memory | Captures longer-range temporal dependencies |
| **GRU** | Gated Recurrent Unit | Recurrent model with fewer parameters than LSTM |

Each dataset has its own Jupyter notebook with the full workflow: exploration, preprocessing, training, evaluation, and visualization.

## Datasets

| Dataset | File(s) | Target variable | Records | Train / test strategy |
|---------|---------|-----------------|---------|------------------------|
| **Daily Delhi Climate** | `DailyDelhiClimateTrain.csv`, `DailyDelhiClimateTest.csv` | Mean temperature (`meantemp`) | 1,462 train · 114 test | Pre-defined chronological split (2013–2016 train, 2017 test) |
| **Seattle Weather** | `seattle-weather.csv` | Daily max temperature (`temp_max`) | 1,461 days (2012–2015) | 80% / 20% chronological split |
| **CORGIS US Weather** | `weather.csv` | Average temperature (`Data.Temperature.Avg Temp`) | 16,743 station-day rows → **53** unique dates after aggregation | Daily mean across stations; 80% / 20% chronological split |

**Delhi** also includes humidity, wind speed, and pressure in the raw files; exploratory analysis uses all columns, while forecasting focuses on mean temperature. **Seattle** includes precipitation, min temperature, wind, and weather category. **CORGIS** is multi-station US data (precipitation, min/max temp, wind, etc.); records are aggregated to one national daily average before modeling.

## Project structure

```
Regression/
├── DailyDelhiClimate_TimeSeries.ipynb   # Delhi climate pipeline
├── Seattle_Weather_TimeSeries.ipynb     # Seattle weather pipeline
├── CORGIS_Weather_TimeSeries.ipynb      # CORGIS aggregated US weather pipeline
├── DailyDelhiClimateTrain.csv
├── DailyDelhiClimateTest.csv
├── seattle-weather.csv
├── weather.csv
└── README.md
```

## Methodology

### 1. Data understanding and feature analysis

For every dataset, the notebooks:

- Load and inspect shape, column names, and previews
- Check **data types** and **missing values**
- Produce **statistical summaries** (`describe`) on numeric fields
- For Delhi, compare train vs. test distributions across all weather variables before selecting the target

This step establishes data quality, scale, and which column drives the forecasting task.

### 2. Preprocessing

1. **Target selection** — isolate date and the temperature column used for prediction  
2. **Datetime parsing** — convert dates and sort chronologically (order matters for time series)  
3. **Scaling** — `MinMaxScaler` fit on training data only; test (or holdout) data transformed with the same scaler  
4. **Sliding windows** — `create_sequences()` builds supervised samples: each input is **7 consecutive days**, each label is the **next day’s** temperature  

Example sequence shapes (Delhi):

- Training: `(1455, 7, 1)` → 1,455 samples, 7-day lookback, 1 feature  
- Test: `(107, 7, 1)`

The ANN uses a flattened `(batch, 7)` input; RNN, LSTM, and GRU keep the `(batch, 7, 1)` tensor layout.

### 3. Model architecture and training

Shared design across all four models:

**ANN**

```
Dense(64, relu) → Dropout(0.2) → Dense(32, relu) → Dense(1)
```

**RNN / LSTM / GRU**

```
Recurrent(64, tanh) → Dropout(0.2) → Dense(1)
```

**Training configuration**

- Optimizer: Adam  
- Loss: MSE · Metrics: MAE  
- Up to **100 epochs**, **batch size 16**  
- **Validation split: 20%** (from training sequences)  

### 4. Overfitting prevention

- **Dropout (0.2)** after the main hidden / recurrent layer  
- **Early stopping** on `val_loss` with **patience = 10** and `restore_best_weights=True`  
- Validation monitoring during training to stop before the model memorizes noise  

Training vs. validation loss curves are plotted for selected models to confirm stable learning.

### 5. Evaluation and comparison

Predictions are **inverse-transformed** to the original temperature scale before scoring.

| Metric | Purpose |
|--------|---------|
| **MSE** | Penalizes large errors (same as training loss) |
| **MAE** | Average absolute error in degrees |
| **RMSE** | Error in the same units as temperature, sensitive to outliers |

A comparison table ranks all four models on each metric. Bar charts summarize MSE, MAE, and RMSE side by side. **Actual vs. predicted** line plots show how well each architecture tracks the test period.

On the CORGIS notebook (representative run), the feedforward **ANN** achieved the lowest test error among the four models (e.g. MAE ≈ 0.14, RMSE ≈ 0.17 on scaled units before inverse transform). Results vary by dataset; the notebooks document the full comparison for each case.

## Visualizations

Each notebook includes:

- Time-series plots: **actual vs. predicted** temperature per model  
- **Bar charts** for MSE, MAE, and RMSE across ANN, RNN, LSTM, and GRU  
- **Training vs. validation loss** curves (where applicable)  

Together, these make it easy to see both numeric performance and qualitative fit on held-out data.

## Tech stack

- **Python 3**  
- **pandas** · **NumPy** — data handling  
- **scikit-learn** — `MinMaxScaler`, `mean_squared_error`  
- **TensorFlow / Keras** — model building and training  
- **Matplotlib** — plotting  

## How to run

1. Clone or download this repository.  
2. Install dependencies:

   ```bash
   pip install pandas numpy scikit-learn tensorflow matplotlib jupyter
   ```

3. Open the notebook for the dataset you want (e.g. `DailyDelhiClimate_TimeSeries.ipynb`).  
4. **Update CSV paths** if you are not using Google Colab—the notebooks default to `/content/...`; point `read_csv()` to the local files in this folder.  
5. Run all cells in order. Training RNN/LSTM/GRU models may take a few minutes on CPU; GPU accelerates training if available.

## Key takeaways

- **Temporal structure matters** — chronological splits and sliding windows respect the time-series nature of weather data.  
- **Scaling and consistent lookback** — a fixed 7-day window and MinMax scaling keep experiments comparable across models and datasets.  
- **Recurrence is not always best** — on some runs, a regularized ANN matches or beats recurrent models, which highlights the value of systematic comparison rather than assuming LSTM/GRU will win.  
- **Regularization is essential** — dropout and early stopping keep validation loss aligned with training loss on small-to-medium series.

## Author

**Navras Gulayozov**