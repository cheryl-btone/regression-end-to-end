# HDB Resale Price Prediction - Regression Project

## Project Overview

This project builds a machine learning regression pipeline to predict HDB resale flat prices using historical resale transaction data.

The project includes data cleaning, feature engineering, feature preprocessing, model training, hyperparameter tuning, and model evaluation. The workflow is structured into modular Python scripts to make the project easier to maintain, reuse, and understand.

---

## Project Structure

```text
Root
│
├── eda.ipynb
├── main.py
├── README.md
├── requirements.txt
│
├── data
│   └── resale_transactions.csv
│
└── src
    ├── __init__.py
    ├── config.yaml
    ├── data_preparation.py
    └── model_training.py
```

---

## File Descriptions

### `eda.ipynb`

This notebook is used for exploratory data analysis. It helps to understand the dataset through summary statistics, missing value checks, visualisations, and preliminary observations.

### `main.py`

This is the main script used to run the full machine learning workflow. It reads the configuration file, loads the dataset, prepares the data, trains models, performs hyperparameter tuning, and evaluates the final model.

### `src/config.yaml`

This file stores project configuration settings such as file path, target column, train-validation-test split settings, model hyperparameters, scoring method, and feature groups.

### `src/data_preparation.py`

This file contains the `DataPreparation` class, which handles data cleaning, feature engineering, train-validation-test splitting, and preprocessing setup.

Key tasks include:

- Removing duplicate rows
- Standardising inconsistent flat type values
- Converting storey range into average floor value
- Filling missing town and flat model names using ID mappings
- Extracting year and month from transaction month
- Converting remaining lease into total months
- Creating preprocessing pipelines for numerical, nominal, ordinal, and passthrough features

### `src/model_training.py`

This file contains the `ModelTrainer` class, which handles model training, prediction, evaluation, and hyperparameter tuning.

Models used include:

- Linear Regression
- Ridge Regression
- Lasso Regression

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

### `requirements.txt`

This file lists the Python dependencies required to run the project.

---

## Dataset

The dataset used in this project is stored in:

```text
data/resale_transactions.csv
```

The target variable is:

```text
resale_price
```

The model uses features such as:

- Flat type
- Floor area
- Storey range
- Lease commence date
- Remaining lease
- Town name
- Flat model name
- Transaction year and month

---

## Configuration

The project uses `src/config.yaml` to control important settings.

Example:

```yaml
file_path: './data/resale_transactions.csv'
target_column: resale_price
val_test_size: 0.2
val_size: 0.5

param_grid:
  regressor__alpha: [0.1, 1, 10, 100, 1000]
  regressor__fit_intercept: [True, False]

cv: 5
scoring: r2

numerical_features:
  - floor_area_sqm
  - remaining_lease_months
  - lease_commence_date
  - year

nominal_features:
  - month
  - town_name
  - flatm_name

ordinal_features:
  - flat_type

passthrough_features:
  - storey_range

flat_type_categories:
  - 1 ROOM
  - 2 ROOM
  - 3 ROOM
  - 4 ROOM
  - 5 ROOM
  - MULTI-GENERATION
  - EXECUTIVE
```

Using a configuration file makes the project easier to modify without changing the Python scripts.

---

## Data Preparation Steps

The data preparation process includes the following steps:

1. Load the CSV dataset.
2. Remove duplicate records.
3. Replace inconsistent flat type values, such as `FOUR ROOM` with `4 ROOM`.
4. Convert `storey_range` from a range format such as `07 TO 09` into an average value such as `8.0`.
5. Fill missing `town_name` and `flatm_name` values using mappings from `town_id` and `flatm_id`.
6. Drop irrelevant columns such as `id`, `town_id`, `flatm_id`, `block`, and `street_name`.
7. Convert the `month` column into datetime format.
8. Extract `year` and `month` as separate features.
9. Convert `remaining_lease` into total months.
10. Split the dataset into training, validation, and test sets.
11. Build a preprocessing pipeline for scaling and encoding.

---

## Feature Preprocessing

The preprocessing pipeline is built using `ColumnTransformer`.

### Numerical Features

Numerical features are scaled using `StandardScaler`.

```text
floor_area_sqm
remaining_lease_months
lease_commence_date
year
```

### Nominal Features

Nominal categorical features are encoded using `OneHotEncoder`.

```text
month
town_name
flatm_name
```

### Ordinal Features

Ordinal categorical features are encoded using `OrdinalEncoder`.

```text
flat_type
```

The order used for `flat_type` is:

```text
1 ROOM
2 ROOM
3 ROOM
4 ROOM
5 ROOM
MULTI-GENERATION
EXECUTIVE
```

### Passthrough Features

These features are kept unchanged.

```text
storey_range
```

---

## Model Training

The project trains and compares the following regression models:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

Each model is trained using a pipeline that combines preprocessing and regression modelling.

Example pipeline structure:

```python
Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", model)
])
```

This ensures that preprocessing is applied correctly during training and prediction.

---

## Hyperparameter Tuning

Grid Search CV is used to tune Ridge and Lasso Regression models.

The hyperparameters are defined in `config.yaml`:

```yaml
param_grid:
  regressor__alpha: [0.1, 1, 10, 100, 1000]
  regressor__fit_intercept: [True, False]
```

The model is evaluated using cross-validation:

```yaml
cv: 5
scoring: r2
```

---

## Model Evaluation

The models are evaluated using the following metrics:

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted resale prices.

### Mean Squared Error (MSE)

Measures the average squared difference between actual and predicted resale prices.

### Root Mean Squared Error (RMSE)

Measures prediction error in the same unit as the target variable.

### R-squared (R2)

Measures how much variation in resale price is explained by the model.

---

## How to Run the Project

### 1. Activate the Conda Environment

```bash
conda activate hdbenv
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Main Script

```bash
python main.py
```

---

## Requirements

The recommended `requirements.txt` contains:

```text
pip==26.0.1
numpy==2.4.4
pandas==3.0.2
scikit-learn==1.7.1
PyYAML==6.0.3
matplotlib==3.10.9
seaborn==0.13.2
ipykernel==7.2.0
```

---

## Key Learning Objectives

This project demonstrates how to:

- Structure a machine learning project into modular Python files
- Use classes and internal helper methods
- Clean and prepare tabular data
- Perform feature engineering
- Build preprocessing pipelines
- Train regression models
- Tune hyperparameters using Grid Search CV
- Evaluate regression models using multiple metrics
- Use a YAML configuration file to manage project settings

---

## Notes on Internal Helper Functions

Internal helper functions in the project are prefixed with an underscore `_`.

Examples:

```python
_clean_data()
_extract_lease_info()
_build_pipeline()
```

This indicates that these functions are intended to be used only inside their respective classes, rather than being called directly from `main.py`.

---

## Author

This project was created as part of a machine learning regression exercise.
