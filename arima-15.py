import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt


# -----------------------------------
# Utility Functions
# -----------------------------------

def load_data(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def apply_arima_analysis(df):
    df = df.copy()
    if 'Price' not in df.columns or df['Price'].isnull().all():
        st.warning("No 'Price' data available for ARIMA analysis.")
        return df

    # Aggregate prices by date (if available)
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.dropna(subset=['Date'])
        price_ts = df.groupby('Date')['Price'].mean()
    else:
        price_ts = pd.Series(df['Price'].values, index=pd.date_range(start='2020-01-01', periods=len(df), freq='D'))

    # Fit ARIMA model
    try:
        model = ARIMA(price_ts, order=(1, 1, 1))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=7)
        st.subheader("📈 ARIMA Price Forecast")
        st.line_chart(pd.concat([price_ts, forecast]))
    except Exception as e:
        st.warning(f"ARIMA model failed: {e}")

    return df


def show_product(product, column):
    with column:
        st.markdown(f"**{product.get('Product Name', 'Unnamed')}**")
        if 'Image URL' in product and pd.notna(product['Image URL']):
            st.image(product['Image URL'], use_column_width=True)
        if 'Price' in product:
            st.write(f"💰 Price: ${product['Price']}")
        if 'Category' in product:
            st.write(f"🏷️ Category: {product['Category']}")


# -----------------------------------
# Main App
# -----------------------------------

def main():
    st.title("🛍️ Product Filter App")
    st.write("Upload your product data and filter by category, price, or forecast future trends using ARIMA.")

    uploaded_file = st.file_uploader("Upload your product CSV file", type=["csv"])
    if not uploaded_file:
        st.info("Please upload a CSV file to continue.")
        return

    all_products = load_data(uploaded_file)
    if all_products is None or all_products.empty:
        return

    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    price_col = 'Price' if 'Price' in all_products.columns else None
    category_col = 'Category' if 'Category' in all_products.columns else None

    # Price slider
    if price_col:
        min_price, max_price = all_products[price_col].min(), all_products[price_col].max()
        min_price, max_price = st.sidebar.slider("Select Price Range", float(min_price), float(max_price),
                                                 (float(min_price), float(max_price)))

    # Category multiselect
    selected_categories = []
    if category_col:
        unique_categories = all_products[category_col].dropna().unique()
        selected_categories = st.sidebar.multiselect("Select Categories", unique_categories)

    # ARIMA option
    use_arima = st.sidebar.checkbox("Apply ARIMA Forecast", value=False)

    # Apply filters
    date_range = all_products.copy()

    if price_col:
        date_range[price_col] = pd.to_numeric(date_range[price_col], errors='coerce')
        date_range = date_range[
            (date_range[price_col] >= min_price) &
            (date_range[price_col] <= max_price)
            ]

    if category_col and selected_categories:
        date_range = date_range[
            date_range[category_col].isin(selected_categories)
        ]

    if use_arima:
        date_range = apply_arima_analysis(date_range)

    # Display results
    st.subheader("🛍️ Filtered Products")
    if date_range.empty:
        st.warning("No products match your selected filters.")
    else:
        cols = st.columns(3)
        for idx, (_, product) in enumerate(date_range.iterrows()):
            show_product(product, cols[idx % 3])


if __name__ == "__main__":
    main()
