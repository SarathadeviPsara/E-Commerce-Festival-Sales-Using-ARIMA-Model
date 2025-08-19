import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from PIL import Image
import requests
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Festival Deals Finder", page_icon="")
st.title("Festival Shopping Assistant")

FESTIVALS = {
    1: ["New Year", "Makar Sankranti", "Pongal"],
    2: ["Valentine's Day", "Maha Shivaratri"],
    3: ["Holi", "Ugadi"],
    4: ["Ram Navami", "Easter", "Baisakhi"],
    5: ["Akshaya Tritiya", "Eid"],
    6: ["Rath Yatra"],
    7: ["Guru Purnima"],
    8: ["Rakhi", "Independence Day"],
    9: ["Ganesh Chaturthi"],
    10: ["Diwali", "Dussehra"],
    11: ["Chhath Puja"],
    12: ["Christmas"]
}


def fix_dates(df):
    if 'Festival Date' in df.columns:
        df['Festival Date'] = pd.to_datetime(df['Festival Date'], errors='coerce')
    return df

import chardet  # Add this import at the top if not already

def load_data(file):
    try:
        if file.name.endswith('.csv'):
            # Try utf-8 first
            try:
                df = pd.read_csv(file)
            except UnicodeDecodeError:
                # Read bytes and detect encoding
                file.seek(0)  # Go back to start of file
                raw_data = file.read()
                result = chardet.detect(raw_data)
                encoding = result['encoding']
                file.seek(0)
                df = pd.read_csv(BytesIO(raw_data), encoding=encoding)
        else:
            df = pd.read_excel(file)
        return fix_dates(df)
    except Exception as e:
        st.error(f"Error loading {file.name}: {str(e)}")
        return pd.DataFrame()


def safe_get(d, keys, default=""):
    for key in keys:
        if key in d and pd.notna(d[key]):
            return d[key]
    return default


def apply_arima_analysis(df):
    if len(df) < 10:
        return df

    price_col = next((col for col in df.columns if 'price' in col.lower()), None)
    if not price_col:
        return df

    try:
        df = df.sort_values('Festival Date').reset_index(drop=True)
        prices = df[price_col].values
        if len(prices) >= 10:
            model = ARIMA(prices, order=(2, 1, 0))
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=3)

            df_with_trend = df.copy()
            trend_direction = "stable"

            if forecast[-1] > prices[-1] * 1.05:
                trend_direction = "rising"
            elif forecast[-1] < prices[-1] * 0.95:
                trend_direction = "falling"

            df_with_trend["price_trend"] = trend_direction
            return df_with_trend
    except:
        pass
    return df


def show_product(product, col):
    with col:
        # Handle image URL
        img_url = str(safe_get(product, ['Image', 'Product_Image', 'image_url', 'Image Link'], "")).strip()

        # Placeholder fallback
        fallback_img = "https://via.placeholder.com/300x300.png?text=Image+Unavailable"

        if img_url and img_url.startswith("http"):
            try:
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
                }
                response = requests.get(img_url, headers=headers, timeout=5)
                if response.ok:
                    img = Image.open(BytesIO(response.content)).convert("RGB")
                    st.image(img, use_container_width=True)
                else:
                    st.image(fallback_img, use_container_width=True)
            except Exception as e:
                st.image(fallback_img, use_container_width=True)
        else:
            st.image(fallback_img, use_container_width=True)

        # Product Name
        name = str(safe_get(product, ['Product_Name', 'Product Name', 'Title', 'name', 'SKU Name'], "Unknown Product"))
        st.write(f"{name[:60]}" if name else "Unknown Product")

        # Product Price
        price = safe_get(product, ['Price', 'Product Price', 'price', 'Discounted_Price', 'MRP'], 0)
        if isinstance(price, str):
            try:
                price = float(price.replace('₹', '').replace(',', '').strip())
            except:
                price = 0
        st.write(f"Price: ₹{price:,.2f}" if price and not np.isnan(price) else "Price: Not Available")

        # Price Trend
        if "price_trend" in product:
            trend = product["price_trend"]
            trend_symbols = {"rising": "↑", "falling": "↓", "stable": "→"}
            st.write(f"Price trend: {trend.capitalize()} {trend_symbols.get(trend, '')}")

        # Description
        description = safe_get(product, ['Description', 'Product_Description', 'desc'], "")
        if description:
            with st.expander("Description"):
                st.write(description[:200] + "..." if len(description) > 200 else description)

        # Category
        category = safe_get(product, ['Category', 'Product_Category', 'category'], "")
        if category:
            st.write(f"Category: {category}")

        # Festival Date
        if pd.notna(product.get('Festival Date')):
            st.write(f"Date: {product['Festival Date'].strftime('%b %d, %Y')}")


def get_product_recommendations(df, selected_product, n=3):
    if len(df) <= n:
        return df

    price_col = next((col for col in df.columns if 'price' in col.lower()), None)
    if not price_col:
        return df.sample(n)

    try:
        selected_price = selected_product[price_col]
        category_col = next((col for col in df.columns if 'category' in col.lower()), None)

        if category_col and selected_product.get(category_col):
            same_category = df[df[category_col] == selected_product[category_col]]
            if len(same_category) >= n:
                price_diff = abs(same_category[price_col] - selected_price)
                return same_category.iloc[price_diff.argsort()[:n]]

        price_diff = abs(df[price_col] - selected_price)
        return df.iloc[price_diff.argsort()[:n]]
    except:
        return df.sample(min(n, len(df)))


uploaded_files = st.file_uploader("Upload your product files", type=['csv', 'xlsx'], accept_multiple_files=True)

if not uploaded_files:
    st.info("Please upload your product files to get started")
    st.stop()

all_products = pd.concat([load_data(f) for f in uploaded_files], ignore_index=True)

if all_products.empty:
    st.error("No valid products found in the uploaded files")
    st.stop()

st.success(f"Loaded {len(all_products)} products")

selected_date = st.date_input("Select festival date", datetime(2025, 1, 1))
month_fests = FESTIVALS.get(selected_date.month, [])

with st.sidebar:
    st.subheader(f"{selected_date.strftime('%B')} Festivals")
    for fest in month_fests:
        st.write(f"- {fest}")

    use_arima = st.checkbox("Enable price trend analysis", value=True)

if 'Festival' not in all_products.columns or 'Festival Date' not in all_products.columns:
    st.warning("Required columns not found. Make sure your files contain 'Festival' and 'Festival Date' columns")
    st.stop()

selected_date = pd.Timestamp(selected_date)
date_range = all_products[
    (all_products['Festival Date'].notna()) &
    (all_products['Festival Date'] >= selected_date - timedelta(days=15)) &
    (all_products['Festival Date'] <= selected_date + timedelta(days=15))
    ]

if not date_range.empty:
    festival_list = date_range['Festival'].dropna().unique()

    if len(festival_list) > 0:
        selected_fest = st.selectbox("Select festival", festival_list)
        products = date_range[date_range['Festival'] == selected_fest]

        if use_arima:
            products = apply_arima_analysis(products)

        st.subheader(f"Top Products for {selected_fest}")

        sort_by = st.radio("Sort by", ["Default", "Price: Low to High", "Price: High to Low"])

        if sort_by != "Default":
            price_col = next((col for col in products.columns if 'price' in col.lower()), None)
            if price_col:
                if sort_by == "Price: Low to High":
                    products = products.sort_values(price_col)
                else:
                    products = products.sort_values(price_col, ascending=False)

        cols = st.columns(3)
        displayed_products = []

        for i, (_, product) in enumerate(products.head(6).iterrows()):
            show_product(product, cols[i % 3])
            displayed_products.append(product)

        if len(displayed_products) > 0:
            st.subheader("You may also like")
            if len(displayed_products) > 0:
                selected_idx = min(len(displayed_products) - 1, 0)
                recommended = get_product_recommendations(products, displayed_products[selected_idx], n=3)
                rec_cols = st.columns(3)

                for i, (_, rec_product) in enumerate(recommended.iterrows()):
                    if i < 3:
                        show_product(rec_product, rec_cols[i])
    else:
        st.warning("No festivals found for the selected date range")

        st.write("Try these upcoming festivals instead:")
        for fest in month_fests:
            fest_products = all_products[
                all_products['Festival'].str.contains(fest, case=False, na=False)
            ]
            if not fest_products.empty:
                if st.button(f"Show {fest} products"):
                    if use_arima:
                        fest_products = apply_arima_analysis(fest_products)

                    st.subheader(f"Products for {fest}")
                    cols = st.columns(3)
                    for i, (_, product) in enumerate(fest_products.head(9).iterrows()):
                        show_product(product, cols[i % 3])
            else:
                st.write(f"No products available for {fest}")
else:
    st.warning("No products found for selected dates")
    st.write("Try searching for these upcoming festivals:")
    for fest in month_fests:
        fest_products = all_products[
            all_products['Festival'].str.contains(fest, case=False, na=False)
        ]
        if not fest_products.empty:
            if st.button(f"Show {fest} products"):
                if use_arima:
                    fest_products = apply_arima_analysis(fest_products)

                st.subheader(f"Products for {fest}")
                cols = st.columns(3)
                for i, (_, product) in enumerate(fest_products.head(9).iterrows()):
                    show_product(product, cols[i % 3])
        else:
            st.write(f"No products available for {fest}")