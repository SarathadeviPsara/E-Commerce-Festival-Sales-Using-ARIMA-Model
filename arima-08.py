import streamlit as st
import pandas as pd
import numpy as np
import pickle
from statsmodels.tsa.arima.model import ARIMA
import chardet
from datetime import datetime, timedelta

# ✅ Set up paths
data_path = r"C:\Users\raajj\Downloads\updated_combined_final22_no_fabric.csv"  # Update path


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

    # ✅ Ensure required columns exist
    required_columns = {"Festival Date", "Seasonal Festival", "Product_Name", "Price", "Product_Image"}
    missing_cols = required_columns - set(df.columns)
    if missing_cols:
        st.error(f"Error: Missing columns: {missing_cols}")
        st.stop()

    # ✅ Convert to datetime
    df["Festival Date"] = pd.to_datetime(df["Festival Date"], errors='coerce')

    # ✅ Clean Price Column
    df["Price"] = df["Price"].astype(str)  # Ensure it's a string
    df["Price"] = df["Price"].str.replace(r"[^\d.]", "", regex=True)  # Remove non-numeric characters
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")  # Convert to float, set invalid values to NaN

    # ✅ Drop rows with NaN prices
    df = df.dropna(subset=["Price"])

except FileNotFoundError:
    st.error("Error: Sales data file not found. Please check the file path.")
    st.stop()
except Exception as e:
    st.error(f"Error loading sales data: {e}")
    st.stop()


# ✅ Train ARIMA model for price prediction
def train_arima(series, order=(5, 1, 0)):
    model = ARIMA(series, order=order)
    model_fit = model.fit()
    return model_fit


# ✅ Store trained models for each product
product_models = {}
for product in df["Product_Name"].unique():
    product_data = df[df["Product_Name"] == product].sort_values("Festival Date")
    if len(product_data) > 10:  # Ensure enough data points
        model_fit = train_arima(product_data["Price"].astype(float))
        product_models[product] = model_fit


# ✅ Function to forecast product price
def forecast_price(product_name, selected_date):
    if product_name in product_models:
        model_fit = product_models[product_name]
        forecast_steps = (selected_date - df["Festival Date"].max().date()).days
        forecast = model_fit.forecast(steps=forecast_steps)
        return round(forecast.iloc[-1], 2)
    return "N/A"


# ✅ Function to get festival products
def get_festival_products(selected_festival, selected_date):
    """Filters the product list based on the selected festival and predicts future prices."""
    festival_products = df[df["Seasonal Festival"] == selected_festival]
    festival_products = festival_products.sort_values("Price", ascending=False).head(10)  # Get top products
    festival_products["Predicted_Price"] = festival_products["Product_Name"].apply(
        lambda product: forecast_price(product, selected_date)
    )
    return festival_products[["Product_Name", "Predicted_Price", "Product_Image"]]


# ✅ Streamlit UI
st.title("📦 E-commerce Festival Sales & Product Recommendation")

# ✅ User Input for Festival Date
selected_date = st.date_input("Enter Festival Date for Prediction", min_value=datetime.today().date())

# ✅ Suggest Products Based on Festivals
selected_festival = st.selectbox("Select Festival", df["Seasonal Festival"].unique())

# ✅ Generate forecast & suggest products on button click
if st.button("Get Recommendations"):
    with st.spinner("Predicting sales & fetching product suggestions..."):
        festival_products = get_festival_products(selected_festival, selected_date)

    # ✅ Display Product Suggestions
    st.subheader(f"🎁 Recommended Products for {selected_festival}")

    if not festival_products.empty:
        for _, row in festival_products.iterrows():
            col1, col2 = st.columns([1, 3])
            with col1:
                st.image(row["Product_Image"], use_column_width=True)
            with col2:
                st.write(f"*{row['Product_Name']}*")
                st.write(f"💰 Predicted Price: ₹{row['Predicted_Price']}")
                st.write("---")
    else:
        st.warning("No festival-specific products found.")

st.write("This tool predicts festival sales and suggests related products, helping you optimize inventory and sales.")