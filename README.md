# Used Car Price Prediction using Random Forest Regressor

## 1. Project Overview

This machine learning project predicts the selling price of a used car from its specifications and usage history. It uses a Random Forest Regression model and a preprocessing pipeline that scales numerical columns, target-mean encodes high-cardinality brand/model columns, and one-hot encodes the remaining categorical columns.

The workflow follows the stages shown in the project reference:
1. Exploratory Data Analysis (EDA)
2. Data preprocessing and feature engineering
3. Random Forest model development
4. Model evaluation and feature importance
5. Sample car price inference

## 2. Dataset

**File:** `cardekho_imputated (2).csv`

The uploaded dataset contains 15,411 rows and 14 columns before cleaning.

| Column | Description |
|---|---|
| `car_name` | Car name (not used as a model feature) |
| `brand` | Vehicle manufacturer |
| `model` | Vehicle model |
| `vehicle_age` | Vehicle age |
| `km_driven` | Distance driven in kilometres |
| `seller_type` | Seller category |
| `fuel_type` | Fuel category |
| `transmission_type` | Transmission category |
| `mileage` | Vehicle mileage |
| `engine` | Engine capacity |
| `max_power` | Maximum power |
| `seats` | Number of seats |
| `selling_price` | Target variable: selling price |

`Unnamed: 0`, if present, is removed as an index-like column. Duplicate rows are removed, rows without a target value are excluded, numerical missing values are filled with their median, and categorical missing values are filled with their mode.

## 3. Machine Learning Approach

### Input features
- Vehicle age
- Kilometres driven
- Mileage
- Engine capacity
- Maximum power
- Seats
- Brand
- Model
- Seller type
- Fuel type
- Transmission type

### Target
`selling_price`

### Preprocessing
- StandardScaler is fitted on the six numerical features using training data only.
- Brand and model are target-mean encoded using training-set averages.
- Seller type, fuel type and transmission type are one-hot encoded.
- Test data is transformed using the preprocessing information learned from training data.

### Model
`RandomForestRegressor(n_estimators=500, max_depth=15, max_features=7, random_state=42)`

## 4. Model Evaluation

The notebook reports:
- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of determination

It also generates an actual-versus-predicted plot, residual distribution, and feature-importance chart. Run the notebook to obtain the metrics for the current dataset and environment; no performance score is assumed in advance.

## 5. Project Files

| File | Purpose |
|---|---|
| `used_car_price_prediction.ipynb` | Google Colab/Jupyter notebook containing one complete code cell |
| `used_car_price_prediction.py` | Same complete workflow as a single Python script |
| `README.md` | Project documentation |
| `Model_Artifacts (2).zip` | Previously supplied model artifacts (reference input; the main script trains a reproducible model from the CSV) |
| `cardekho_imputated (2).csv` | Dataset |

When the code runs, it creates `used_car_price_outputs/` containing the trained model, scaler, encodings, training feature names, metrics, predictions and feature importances.

## 6. How to Run in Google Colab

1. Open https://colab.research.google.com/
2. Create a new notebook.
3. Paste the entire code from the single cell in `used_car_price_prediction.py` into one Colab cell, or open the supplied `.ipynb`.
4. Upload `cardekho_imputated (2).csv` if Colab asks for it.
5. Run the cell and wait for EDA plots, model training and evaluation.
6. The generated output ZIP will be offered for download in Colab.

## 7. How to Run Locally

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

Keep the CSV file in the same folder as the Python script, then run:

```bash
python used_car_price_prediction.py
```

To open the notebook:

```bash
jupyter notebook used_car_price_prediction.ipynb
```

## 8. Change the Example Prediction

In the code, edit the `sample_car` dictionary to provide the vehicle specifications you want to estimate. Use category values that match the dataset where possible. Unseen brands or models fall back to the training target mean.

## 9. Important Notes

- The script trains a new model from the supplied CSV; it does not silently assume that the older pickle artifacts use identical preprocessing.
- Pickle/joblib model files should only be loaded from trusted sources.
- Model estimates are not guaranteed market prices. Actual resale value also depends on condition, location, service history, ownership, insurance and demand.
- The model's test metrics are calculated on a held-out 20% split using `random_state=42`.
