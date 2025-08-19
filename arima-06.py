import streamlit as st
import pandas as pd
import numpy as np
import pickle
from statsmodels.tsa.arima.model import ARIMA
import chardet
from datetime import datetime

# ✅ Set up paths
data_path = r"C:\Users\raajj\Downloads\updated_combined_final22.csv"  # Update path
model_cache = r"arima_model.pkl"


# ✅ Detect File Encoding
def detect_encoding(file_path):
    with open(file_path, 'rb') as f:
        raw_data = f.read(50000)  # Read a sample
        result = chardet.detect(raw_data)
        return result['encoding']


# ✅ Load sales data with proper encoding & fix date issue
try:
    encoding_type = detect_encoding(data_path)
    df = pd.read_csv(data_path, encoding=encoding_type)

    # ✅ Strip column names of spaces
    df.columns = df.columns.str.strip()

    # ✅ Ensure 'Festival Date' column exists
    date_column = "Festival Date"  # Corrected column name
    if date_column not in df.columns:
        st.error(f"Error: '{date_column}' column not found. Found columns: {df.columns.tolist()}")
        st.stop()

    # ✅ Convert to datetime & set index
    df[date_column] = pd.to_datetime(df[date_column], errors='coerce')

except FileNotFoundError:
    st.error("Error: Sales data file not found. Please check the file path.")
    st.stop()
except Exception as e:
    st.error(f"Error loading sales data: {e}")
    st.stop()


# ✅ Train ARIMA model
def train_arima(series, order=(5, 1, 0)):
    model = ARIMA(series, order=order)
    model_fit = model.fit()
    with open(model_cache, "wb") as f:
        pickle.dump(model_fit, f)
    return model_fit


# ✅ Load or train ARIMA model
try:
    with open(model_cache, "rb") as f:
        model_fit = pickle.load(f)
except FileNotFoundError:
    st.warning("No trained ARIMA model found. Training a new model...")
    if "Price" in df.columns:
        df["Price"] = df["Price"].replace('[\$,]', '', regex=True).astype(float)  # Convert price to numeric
        model_fit = train_arima(df["Price"])  # Use Price as a proxy for sales
    else:
        st.error("Error: No suitable numeric column found for training.")
        st.stop()


# ✅ Function to predict sales
from datetime import datetime, date
import streamlit as st


def forecast_sales(selected_date):
    """Predicts sales for a given festival date."""

    if isinstance(selected_date, datetime):
        selected_date = selected_date.date()  # Convert to date object

    today_date = date.today()

    # ✅ Ensure sales_data is loaded
    if 'sales_data' not in globals():
        st.error("Error: Sales data is not loaded.")
        return None

    # ✅ Find the last available date in the dataset
    last_trained_date = sales_data.index[-1].date()  # Get last trained date

    # ✅ Ensure prediction date is after the last trained date
    if selected_date <= last_trained_date:
        st.error(f"Error: Selected date {selected_date} must be after {last_trained_date}.")
        return None

    # ✅ Calculate number of days ahead for prediction
    days_ahead = (selected_date - last_trained_date).days

    # ✅ Forecast using ARIMA model
    forecast = model_fit.forecast(steps=days_ahead)

    return forecast.iloc[-1]  # Return the predicted sales


# ✅ Function to get festival products
def get_festival_products(selected_festival):
    """Filters the product list based on the selected festival."""
    return df[df["Seasonal Festival"] == selected_festival][["Product_Name", "Price", "Product_Image"]]


# ✅ Streamlit UI
st.title("📦 E-commerce Festival Sales & Product Recommendation")

# ✅ User Input for Festival Date
selected_date = st.date_input("Enter Festival Date for Prediction", min_value=datetime.today())

# ✅ Suggest Products Based on Festivals
if "Seasonal Festival" in df.columns:
    selected_festival = st.selectbox("Select Festival", df["Seasonal Festival"].unique())
else:
    st.error("Festival data not available in dataset.")
    st.stop()

# ✅ Generate forecast & suggest products on button click
if st.button("Get Recommendations"):
    with st.spinner("Predicting sales & fetching product suggestions..."):
        predicted_sales = forecast_sales(selected_date)
        festival_products = get_festival_products(selected_festival)

    if predicted_sales is not None:
        st.success(f"Predicted sales for {selected_festival} on {selected_date}: {predicted_sales:.2f} units")

    # ✅ Display Product Suggestions
    st.subheader(f"🎁 Recommended Products for {selected_festival}")

    if not festival_products.empty:
        for _, row in festival_products.iterrows():
            col1, col2 = st.columns([1, 3])
            with col1:
                st.image(row["Product_Image"], use_column_width=True)
            with col2:
                st.write(f"**{row['Product_Name']}**")
                st.write(f"💰 Price: ₹{row['Price']}")
                st.write("---")
    else:
        st.warning("No festival-specific products found.")

st.write("This tool predicts festival sales and suggests related products, helping you optimize inventory and sales.")
