import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from PIL import Image
import requests
from io import BytesIO
import numpy as np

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


def load_data(file):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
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


def show_product(product, col):
    with col:
        img_url = str(safe_get(product, ['Image', 'Product_Image', 'image_url'], ""))
        try:
            if img_url.startswith('http'):
                img = Image.open(BytesIO(requests.get(img_url, timeout=5).content))
                st.image(img, use_container_width=True)
            else:
                st.image("https://via.placeholder.com/300x300.png?text=No+Image", use_container_width=True)
        except:
            st.image("https://via.placeholder.com/300x300.png?text=Image+Error", use_container_width=True)

        name = str(safe_get(product, ['Product_Name', 'Product Name', 'Title', 'name'], "Unknown Product"))
        st.write(f"{name[:50]}" if len(name) > 0 else "Unknown Product")

        price = safe_get(product, ['Price', 'Product Price', 'price', 'Discounted_Price'], 0)
        if isinstance(price, str):
            try:
                price = float(price.replace('₹', '').replace(',', '').strip())
            except:
                price = 0
        st.write(f"Price: ₹{price:,.2f}" if price and not np.isnan(price) else "Price: Not Available")

        description = safe_get(product, ['Description', 'Product_Description', 'desc'], "")
        if description:
            with st.expander("Description"):
                st.write(description[:200] + "..." if len(description) > 200 else description)

        category = safe_get(product, ['Category', 'Product_Category', 'category'], "")
        if category:
            st.write(f"Category: {category}")

        if pd.notna(product.get('Festival Date')):
            st.write(f"Date: {product['Festival Date'].strftime('%b %d, %Y')}")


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

        st.subheader(f"Top Products for {selected_fest}")
        cols = st.columns(3)
        for i, (_, product) in enumerate(products.head(12).iterrows()):
            show_product(product, cols[i % 3])
    else:
        st.warning("No festivals found for the selected date range")

        st.write("Try these upcoming festivals instead:")
        for fest in month_fests:
            fest_products = all_products[
                all_products['Festival'].str.contains(fest, case=False, na=False)
            ]
            if not fest_products.empty:
                if st.button(f"Show {fest} products"):
                    st.subheader(f"Products for {fest}")
                    cols = st.columns(3)
                    for i, (_, product) in enumerate(fest_products.head(12).iterrows()):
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
                st.subheader(f"Products for {fest}")
                cols = st.columns(3)
                for i, (_, product) in enumerate(fest_products.head(12).iterrows()):
                    show_product(product, cols[i % 3])
        else:
            st.write(f"No products available for {fest}")