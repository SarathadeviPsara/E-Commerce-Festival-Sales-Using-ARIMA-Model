import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from PIL import Image
import requests
from io import BytesIO
import json
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings("ignore")

# Configure page
st.set_page_config(
    page_title="Festival Deals Finder",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .product-card {
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        height: 100%;
    }
    .price-trend-up {
        color: #f44336;
    }
    .price-trend-down {
        color: #4CAF50;
    }
    .price-trend-neutral {
        color: #2196F3;
    }
    </style>
""", unsafe_allow_html=True)

# Festival data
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


def clean_price(price):
    """Convert price from string to float, handling various formats"""
    if pd.isna(price):
        return 0
    if isinstance(price, (int, float)):
        return float(price)
    try:
        cleaned = str(price).replace('₹', '').replace(',', '').strip()
        return float(cleaned) if cleaned else 0
    except:
        return 0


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

        if 'Price' in df.columns:
            df['Price'] = df['Price'].apply(clean_price)

        return fix_dates(df)
    except Exception as e:
        st.error(f"Error loading {file.name}: {str(e)}")
        return pd.DataFrame()


def extract_image_urls(img_data):
    """Extract all possible image URLs from various formats"""
    urls = []

    if pd.isna(img_data):
        return urls

    # Case 1: Direct URL string
    if isinstance(img_data, str):
        if '|' in img_data:
            urls.extend([u.strip() for u in img_data.split('|') if u.strip().startswith('http')])
        elif img_data.startswith('http'):
            urls.append(img_data.strip())

    # Case 2: JSON string
    elif isinstance(img_data, str) and ('{' in img_data or '[' in img_data):
        try:
            parsed = json.loads(img_data)
            if isinstance(parsed, dict):
                urls.extend(v for v in parsed.values() if isinstance(v, str) and v.startswith('http'))
            elif isinstance(parsed, list):
                urls.extend(i for i in parsed if isinstance(i, str) and i.startswith('http'))
        except:
            pass

    # Case 3: Dictionary format
    elif isinstance(img_data, dict):
        urls.extend(v for v in img_data.values() if isinstance(v, str) and v.startswith('http'))

    # Clean Nykaa URLs
    clean_urls = []
    for url in urls:
        if 'images-static.nykaa.com' in url:
            url = url.split('?')[0].replace('/tr:h-800,w-800,cm-pad_resize', '')
        clean_urls.append(url)

    return clean_urls


def load_image(url):
    """Load image from URL with proper error handling"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            img = Image.open(BytesIO(response.content))
            img.thumbnail((400, 400))
            return img
    except Exception as e:
        st.error(f"Error loading {url[:50]}...: {str(e)}")
    return None


def show_product(product, col):
    with col:
        st.markdown('<div class="product-card">', unsafe_allow_html=True)

        # Image display
        img_urls = extract_image_urls(product.get('Product_Image', ''))
        img_displayed = False

        for url in img_urls[:3]:  # Try first 3 URLs
            img = load_image(url)
            if img:
                st.image(img, use_container_width=True)
                img_displayed = True
                break

        if not img_displayed:
            st.image("https://via.placeholder.com/300?text=No+Image",
                     use_container_width=True)

        # Product info
        name = str(product.get('Product_Name', product.get('Product Name', product.get('Title', "Unknown Product"))))
        st.markdown(
            f"<h4 style='margin-top:0.5rem; margin-bottom:0.5rem;'>{name[:50]}{'...' if len(name) > 50 else ''}</h4>",
            unsafe_allow_html=True)

        price = clean_price(product.get('Price', product.get('Product Price', product.get('price', 0))))
        st.markdown(
            f"<p style='margin-bottom:0.5rem;'><strong>Price:</strong> ₹{price:,.2f if price > 0 else 'Not Available'}</p>",
            unsafe_allow_html=True)

        if "price_trend" in product:
            trend = product["price_trend"]
            trend_class = "price-trend-up" if trend == "rising" else "price-trend-down" if trend == "falling" else "price-trend-neutral"
            arrow = "↑" if trend == "rising" else "↓" if trend == "falling" else "→"
            st.markdown(
                f"<p class='{trend_class}' style='margin-bottom:0.5rem;'><strong>Price trend:</strong> {trend.capitalize()} {arrow}</p>",
                unsafe_allow_html=True)

        if pd.notna(product.get('Festival Date')):
            st.markdown(
                f"<p style='margin-bottom:0.5rem;'><strong>Date:</strong> {product['Festival Date'].strftime('%b %d, %Y')}</p>",
                unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# Main app
st.title("🛍️ Festival Shopping Assistant")

uploaded_files = st.file_uploader("Upload product files", type=['csv', 'xlsx'], accept_multiple_files=True)

if not uploaded_files:
    st.info("Please upload product files to get started")
    st.stop()


@st.cache_data
def load_all_data(files):
    dfs = []
    for file in files:
        try:
            df = load_data(file)
            dfs.append(df)
        except Exception as e:
            st.error(f"Error loading {file.name}: {str(e)}")
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


all_products = load_all_data(uploaded_files)

if all_products.empty:
    st.error("No valid products found")
    st.stop()

st.success(f"Loaded {len(all_products)} products")

# Date selection
selected_date = st.date_input("Select festival date", datetime(2025, 1, 1))
month_fests = FESTIVALS.get(selected_date.month, [])

# Filter products
selected_date = pd.Timestamp(selected_date)
date_range = all_products[
    (all_products['Festival Date'].notna()) &
    (all_products['Festival Date'] >= selected_date - timedelta(days=15)) &
    (all_products['Festival Date'] <= selected_date + timedelta(days=15))
    ]

if not date_range.empty:
    festival_list = date_range['Festival'].dropna().unique()
    selected_fest = st.selectbox("Select festival", festival_list)
    products = date_range[date_range['Festival'] == selected_fest]

    st.subheader(f"🎁 Top Products for {selected_fest}")

    cols = st.columns(3)
    for i, (_, product) in enumerate(products.head(6).iterrows()):
        show_product(product, cols[i % 3])

    st.subheader("✨ You may also like")
    rec_cols = st.columns(3)
    for i, (_, rec_product) in enumerate(products.sample(3).iterrows()):
        show_product(rec_product, rec_cols[i])
else:
    st.warning("No products found for selected dates")