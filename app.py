from datetime import date
from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "backend" / "saved_model"
DATA_PATH = BASE_DIR / "data" / "ATM_Cash_Demand_India_Adapted_2025_ModelReady.csv"

MODEL_PATH = MODEL_DIR / "lgbm_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
CONFIG_PATH = MODEL_DIR / "feature_config.pkl"
TARGET = "cash_withdrawal_amount"

# The present model has 2025 historical data. For this first
# forecasting version, allow up to one year beyond the data.
MAX_FORECAST_DATE = date(2026, 12, 31)


# ============================================================
# 2. STREAMLIT PAGE
# ============================================================
st.set_page_config(
    page_title="ATM Cash Demand Predictor",
    page_icon="🏧",
    layout="wide",
)

st.title("🏧 ATM Cash Demand Predictor")
st.write(
    "Estimate daily ATM cash demand using the saved LightGBM model. "
    "Select an ATM and a date to generate a prediction."
)


# ============================================================
# 3. LOAD THE EXISTING MODEL AND DATASET
# ============================================================
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    with open(CONFIG_PATH, "rb") as file:
        config = pickle.load(file)

    return model, preprocessor, config


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH, parse_dates=["date"])
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data


try:
    model, preprocessor, config = load_model()
    df = load_data()
    features = config["features"]
except Exception as error:
    st.error(f"Could not load model or dataset: {error}")
    st.stop()

required_columns = set(features + ["atm_id", "atm_name", "atm_type", "area_type",
                                   "city", "state", "date", TARGET])
missing_columns = sorted(required_columns - set(df.columns))
if missing_columns:
    st.error(f"Required columns missing from dataset: {missing_columns}")
    st.stop()


# ============================================================
# 4. HELPER: BUILD FEATURES FOR ONE FUTURE DAY
# ============================================================
def make_future_feature_row(atm_history, forecast_day, demand_history):
    """Create the model's 23 input features for one future date.

    Lag and rolling values use only demand values before forecast_day.
    Values already forecast for earlier future days are appended to
    demand_history, so this is a recursive day-by-day forecast.
    """
    atm_history = atm_history.sort_values("date")
    static_row = atm_history.iloc[-1]

    # Historical data has one row per day from 31-Jan-2025 onward.
    # Reuse the same month/day from 2025 when available as a proxy for
    # holiday/festival and weather fields. If unavailable, use monthly
    # weather averages and default holiday/festival flags to zero.
    same_calendar_day = atm_history[
        (atm_history["date"].dt.month == forecast_day.month)
        & (atm_history["date"].dt.day == forecast_day.day)
    ]

    month_history = atm_history[
        atm_history["date"].dt.month == forecast_day.month
    ]

    if not same_calendar_day.empty:
        calendar_template = same_calendar_day.iloc[0]
        is_holiday = int(calendar_template.get("is_holiday", 0) or 0)
        is_festival = int(calendar_template.get("is_festival", 0) or 0)
        temperature_proxy = float(calendar_template["temperature_proxy_c"])
        rainfall_proxy = float(calendar_template["rainfall_proxy_mm"])
    else:
        is_holiday = 0
        is_festival = 0
        temperature_proxy = float(month_history["temperature_proxy_c"].mean())
        rainfall_proxy = float(month_history["rainfall_proxy_mm"].mean())

    values = np.asarray(demand_history, dtype=float)
    if len(values) < 30:
        raise ValueError(
            "At least 30 days of historical demand are required "
            "to create lag and rolling features."
        )

    feature_row = {
        # Calendar features
        "day_of_week": forecast_day.weekday(),
        "month": forecast_day.month,
        "quarter": (forecast_day.month - 1) // 3 + 1,
        "day_of_month": forecast_day.day,
        "week_of_year": forecast_day.isocalendar().week,
        "is_weekend": int(forecast_day.weekday() >= 5),
        "is_holiday": is_holiday,
        "is_festival": is_festival,
        # The dataset marks days 1-7 and 25-end as salary-cycle days.
        "salary_week": int(forecast_day.day <= 7 or forecast_day.day >= 25),

        # Historical demand: all values are from dates before forecast_day
        "lag_1": float(values[-1]),
        "lag_7": float(values[-7]),
        "lag_14": float(values[-14]),
        "lag_30": float(values[-30]),
        "rolling_mean_7": float(np.mean(values[-7:])),
        "rolling_mean_30": float(np.mean(values[-30:])),
        # pandas rolling().std() uses sample standard deviation (ddof=1)
        "rolling_std_7": float(np.std(values[-7:], ddof=1)),

        # ATM and location fields
        "atm_type": static_row["atm_type"],
        "area_type": static_row["area_type"],
        "city": static_row["city"],
        "state": static_row["state"],
        "activity_index": float(static_row["activity_index"]),

        # Weather proxy fields
        "temperature_proxy_c": temperature_proxy,
        "rainfall_proxy_mm": rainfall_proxy,
    }

    return feature_row


# ============================================================
# 5. HELPER: FORECAST FROM THE DAY AFTER THE DATA ENDS
# ============================================================
def forecast_future_date(model, preprocessor, feature_names, atm_history, target_date):
    """Forecast one selected date by predicting every intervening day."""
    atm_history = atm_history.sort_values("date").copy()
    last_observed_date = atm_history["date"].max().date()

    if target_date <= last_observed_date:
        raise ValueError("Future forecast function received a historical date.")

    demand_history = atm_history[TARGET].astype(float).tolist()
    final_prediction = None
    final_input = None

    forecast_dates = pd.date_range(
        start=pd.Timestamp(last_observed_date) + pd.Timedelta(days=1),
        end=pd.Timestamp(target_date),
        freq="D",
    )

    for day in forecast_dates:
        day_date = day.date()
        feature_values = make_future_feature_row(
            atm_history=atm_history,
            forecast_day=day_date,
            demand_history=demand_history,
        )

        # Keep the exact feature order expected by the saved model.
        missing = [name for name in feature_names if name not in feature_values]
        if missing:
            raise ValueError(f"Could not create model features: {missing}")

        X_future = pd.DataFrame(
            [[feature_values[name] for name in feature_names]],
            columns=feature_names,
        )

        X_processed = preprocessor.transform(X_future)
        prediction = float(model.predict(X_processed)[0])

        if not np.isfinite(prediction):
            raise ValueError(f"Model returned an invalid prediction for {day_date}.")

        prediction = max(0.0, prediction)
        demand_history.append(prediction)

        final_prediction = prediction
        final_input = X_future

    return final_prediction, final_input, len(forecast_dates)


# ============================================================
# 6. ATM SELECTION
# ============================================================
st.subheader("Select ATM")

atm_options = (
    df[["atm_id", "atm_name", "city", "state"]]
    .drop_duplicates()
    .sort_values(["city", "atm_name"])
    .reset_index(drop=True)
)

atm_labels = atm_options.apply(
    lambda row: (
        f"{row['atm_name']} | {row['atm_id']} | "
        f"{row['city']}, {row['state']}"
    ),
    axis=1,
).tolist()

selected_atm_label = st.selectbox("Choose an ATM", atm_labels)
selected_index = atm_labels.index(selected_atm_label)
selected_atm_id = atm_options.loc[selected_index, "atm_id"]

atm_data = df[df["atm_id"] == selected_atm_id].copy()
atm_data = atm_data.dropna(subset=["date", TARGET]).sort_values("date")

if atm_data.empty:
    st.error("No historical data is available for this ATM.")
    st.stop()


# ============================================================
# 7. DATE PICKER: HISTORICAL + FUTURE DATES IN 2026
# ============================================================
st.subheader("Select Prediction Date")

min_date = atm_data["date"].min().date()
last_data_date = atm_data["date"].max().date()

if last_data_date >= MAX_FORECAST_DATE:
    max_selectable_date = last_data_date
else:
    max_selectable_date = MAX_FORECAST_DATE

# Default to today's date when it is within the selectable range.
today = date.today()
default_date = min(max(today, min_date), max_selectable_date)

selected_date = st.date_input(
    "Choose a date",
    value=default_date,
    min_value=min_date,
    max_value=max_selectable_date,
    format="DD/MM/YYYY",
)

if selected_date > last_data_date:
    st.caption(
        f"Future forecast available up to {max_selectable_date.strftime('%d %B %Y')}. "
        "Future values are estimated using recursive predictions."
    )
else:
    st.caption(
        f"Historical model-ready data: {min_date.strftime('%d %B %Y')} "
        f"to {last_data_date.strftime('%d %B %Y')}."
    )


# ============================================================
# 8. ATM INFORMATION
# ============================================================
atm_info = atm_options.iloc[selected_index]
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("ATM", str(atm_info["atm_name"]))
with col2:
    st.metric("City", str(atm_info["city"]))
with col3:
    st.metric("State", str(atm_info["state"]))


# ============================================================
# 9. PREDICTION
# ============================================================
st.divider()

if st.button("Predict Cash Demand", type="primary", use_container_width=True):
    try:
        if selected_date <= last_data_date:
            # Historical date: use the precomputed, leakage-safe features
            # already present in the model-ready dataset.
            selected_row = atm_data[
                atm_data["date"].dt.date == selected_date
            ]

            if selected_row.empty:
                st.error("No model-ready record exists for this ATM and date.")
                st.stop()

            row = selected_row.iloc[0]
            X_input = pd.DataFrame(
                [[row[name] for name in features]],
                columns=features,
            )
            X_processed = preprocessor.transform(X_input)
            prediction = float(model.predict(X_processed)[0])
            forecast_steps = 0
            forecast_type = "Historical-date model prediction"

        else:
            # Future date: recursively forecast every day after 2025 data ends.
            prediction, X_input, forecast_steps = forecast_future_date(
                model=model,
                preprocessor=preprocessor,
                feature_names=features,
                atm_history=atm_data,
                target_date=selected_date,
            )
            forecast_type = "Recursive future forecast"

        if not np.isfinite(prediction):
            raise ValueError("Model returned an invalid prediction.")

        prediction = max(0.0, prediction)

        st.success("Prediction generated successfully!")
        st.subheader("Predicted Cash Demand")
        st.metric(
            label=f"Required Cash — {selected_date.strftime('%d %B %Y')}",
            value=f"₹ {prediction:,.2f}",
        )
        st.caption(f"Prediction type: {forecast_type}")

        if forecast_steps > 0:
            st.warning(
                "This is an estimated future forecast, not an observed transaction value. "
                "The model predicts each day between the end of 2025 data and your selected date. "
                "For future dates, holiday/festival flags use the matching 2025 month/day when "
                "available; weather values use the matching 2025 month/day or a monthly average. "
                "Movable festival dates and future weather may differ. The source dataset is "
                "semi-synthetic, so results should be treated as a project prototype, not a "
                "banking or cash-dispatch decision without real-world validation."
            )
            st.caption(f"Recursive daily prediction steps: {forecast_steps}")
        else:
            st.info(
                "This prediction uses the selected ATM's precomputed historical features."
            )

        with st.expander("View input features used"):
            st.dataframe(
                X_input.T.rename(columns={0: "Input Value"}),
                use_container_width=True,
            )

    except Exception as error:
        st.error(f"Prediction error: {error}")


# ============================================================
# 10. FOOTER
# ============================================================
st.divider()
st.caption(
    "ATM Cash Demand Predictor | Existing LightGBM model | "
    "Future outputs are estimates based on recursive forecasting"
)
