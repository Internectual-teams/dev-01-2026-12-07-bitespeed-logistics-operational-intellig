# BiteSpeed Logistics – ML Delay Risk Prediction

**Team:** Team-Epsilon  
**Developer:** Ajithkumar  
**Ticket:** AIML-0009-W4-01  
**Sprint:** 4 (December 7–13, 2026)

## Overview

This module generates and cleans synthetic food delivery records to prepare features and binary target labels for delivery delay classification.

## Project structure

```text
part1_ml_delay/
├── __init__.py
├── generate_data.py
├── sample_delivery_data.csv
├── data_prep.py
├── test_data_prep.py
└── README.md
```

## Prerequisites and UV setup

Install Git and UV. On Windows PowerShell, UV can be installed with:

```powershell
winget install --id=astral-sh.uv -e
```

Restart the terminal and verify installation:

```powershell
uv --version
```

Clone the repository if you have not already done so:

```powershell
git clone https://github.com/Internectual-teams/dev-01-2026-12-07-bitespeed-logistics-operational-intellig.git
cd dev-01-2026-12-07-bitespeed-logistics-operational-intellig
```

Run all commands below from the repository root. To reproduce the committed environment using `pyproject.toml` and `uv.lock`:

```powershell
uv sync --locked
```

For initial development only, if `pyproject.toml` does not exist, initialize the project with `uv init --bare`. If dependencies have not been declared, run `uv add pandas numpy`. Commit both dependency files. UV manages the virtual environment automatically; manual activation is not required.

## Dataset generation

```powershell
uv run --locked python part1_ml_delay/generate_data.py
```

This generates `part1_ml_delay/sample_delivery_data.csv` with a fixed random seed of 42. Running it again overwrites the sample CSV.

| Category | Records | Percentage |
| --- | ---: | ---: |
| On-time (0) | 30 | 75% |
| Late (1) | 10 | 25% |
| Total | 40 | 100% |

Four of the 40 records intentionally contain missing or invalid values.

## Dataset schema

| Column | Description |
| --- | --- |
| order_id | Unique order identifier |
| customer_id | Customer identifier |
| distance_km | Delivery distance in kilometers |
| driver_rating | Driver rating (1–5) |
| order_prep_time_min | Preparation time in minutes |
| peak_hour_flag | Peak hour indicator (0 or 1) |
| order_amount | Order amount |
| delivered_late | Binary target (0 or 1) |
| order_timestamp | Order timestamp |

## Data preprocessing

```powershell
uv run --locked python part1_ml_delay/data_prep.py
```

The cleaning function converts invalid numeric values to missing values, validates feature ranges, fills missing continuous features using their median, fills missing peak-hour flags using the mode, and removes invalid target labels. The four intentionally messy records retain their valid labels and are preserved through imputation.

| Feature | Cleaning strategy |
| --- | --- |
| distance_km | Positive values; median imputation |
| driver_rating | Range 1–5; median imputation |
| order_prep_time_min | Positive values; median imputation |
| peak_hour_flag | Binary values; mode imputation |
| delivered_late | Remove invalid target labels |

### Python usage

```python
from part1_ml_delay.data_prep import prepare_data

X, y = prepare_data()
print(X.shape)
print(y.shape)
```

Expected output:

```text
(40, 4)
(40,)
```

`X` is a pandas DataFrame containing the four model features. `y` is a pandas Series containing the binary target labels.

## Validation

```powershell
uv run --locked python -m part1_ml_delay.test_data_prep
```

The validation script checks record count, class distribution, four messy records, missing values, valid feature ranges and X/y dimensions.

Expected output:

```text
All validation tests passed!
```

## Acceptance criteria

- 40 delivery records with required columns.
- 75:25 on-time/late class distribution.
- Four intentionally messy records.
- Cleaning of missing values and invalid ratings.
- Classification-ready X and y.

## Limitations and next steps

The dataset is synthetic and intended for development and integration, not production model evaluation. Model training is outside this ticket. For future training, split the data before fitting imputation statistics and use a training-fitted preprocessing pipeline to prevent data leakage.
