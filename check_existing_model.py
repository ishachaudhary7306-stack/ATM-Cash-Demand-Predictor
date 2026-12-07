
from pathlib import Path
import joblib
import pickle
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "backend" / "saved_model"
DATA_PATH = BASE_DIR / "data" / "ATM_Cash_Demand_India_Adapted_2025_ModelReady.csv"

# Load existing trained model
model = joblib.load(MODEL_DIR / "lgbm_model.pkl")
preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")

with open(MODEL_DIR / "feature_config.pkl", "rb") as f:
    config = pickle.load(f)

features = config["features"]

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# December 2025 test data
test = df[
    df["date"].between("2025-12-01", "2025-12-31")
].copy()

target = "cash_withdrawal_amount"

# Verify required columns
missing = [c for c in features if c not in test.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")

X_test = test[features]
y_test = test[target]

# Predict using existing saved model
X_processed = preprocessor.transform(X_test)
predictions = model.predict(X_processed)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100

print("\nEXISTING MODEL TEST RESULTS")
print("---------------------------")
print("Test records:", len(test))
print(f"MAE  : Rs. {mae:,.2f}")
print(f"RMSE : Rs. {rmse:,.2f}")
print(f"R2   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")

print("\nSample predictions:")
print(pd.DataFrame({
    "Actual": y_test.values[:5],
    "Predicted": predictions[:5].round(2)
}))
