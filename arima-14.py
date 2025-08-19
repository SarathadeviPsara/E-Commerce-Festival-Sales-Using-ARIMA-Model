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
import chardet

# Configuration
warnings.filterwarnings("ignore")
st.set_page_config(
    page_title="Festival Deals Finder",
    page_icon="🛍️",
    layout="wide"
)

# Constants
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

# Helper Functions
def fix_dates(df):
    """Convert Festival Date column to datetime format"""
    if 'Festival Date' in df.columns:
        df['Festival Date'] = pd.to_datetime(df['Festival Date'], errors='coerce')
    return df

def load_data(file):
    """Load data from CSV or Excel file with proper encoding detection"""
    try:
        if file.name.endswith('.csv'):
            # Try utf-8 first
            try:
                df = pd.read_csv(file)
            except UnicodeDecodeError:
                # Detect encoding
                file.seek(0)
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
    """Safely get value from dictionary with multiple possible keys"""
    for key in keys:
        if key in d and pd.notna(d[key]):
            return d[key]
    return default

def apply_arima_analysis(df):
    """Apply ARIMA model for price trend analysis"""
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
    except Exception as e:
        st.warning(f"Price trend analysis failed: {str(e)}")
    return df

def show_product(product, col):
    """Display product card in a column with dataset images"""
    with col:
        # Product card container
        with st.container(border=True):
            # Product Name
            name = str(
                safe_get(product, ['Product_Name', 'Product Name', 'Title', 'name', 'SKU Name'], "Unknown Product"))
            st.subheader(f"{name[:60]}" if name and len(name) > 0 else "Unknown Product", divider="gray")

            # Try to find an image from the dataset
            image_data = None
            image_col_names = ['Image', 'Product_Image', 'image_url', 'Image Link', 'img_url', 'Image URL',
                               'product_image', 'Thumbnail']

            # Find the first valid image column
            for col_name in image_col_names:
                if col_name in product and pd.notna(product[col_name]) and product[col_name]:
                    image_data = product[col_name]
                    break

            # Display colored box with initials
            color = '#' + ''.join([hex(ord(c) % 16)[2:] for c in name[:3]]) + '7af'
            st.markdown(f"""
            <div style="background-color: {color}; height: 100px; width: 100%; 
                        display: flex; align-items: center; justify-content: center; 
                        border-radius: 5px; margin: 10px 0;">
                <span style="color: #fff; font-weight: bold; font-size: 24px;">
                    {name[:2].upper()}
                </span>
            </div>
            """, unsafe_allow_html=True)

            # Show image URL as tooltip if available (for debugging)
            if image_data and isinstance(image_data, str):
                st.caption(f"[Image URL available]", help=image_data[:100])

            # Price display
            price = safe_get(product, ['Price', 'Product Price', 'price', 'Discounted_Price', 'MRP'], 0)
            if isinstance(price, str):
                try:
                    price = float(price.replace('₹', '').replace(',', '').strip())
                except:
                    price = 0

            if price and not np.isnan(price):
                st.markdown(f"**Price:** ₹{price:,.2f}")
            else:
                st.markdown("**Price:** Not Available")

            # Price Trend
            if "price_trend" in product:
                trend = product["price_trend"]
                if trend == "rising":
                    st.markdown("**Price trend:** Rising ↑", help="Prices are predicted to increase")
                elif trend == "falling":
                    st.markdown("**Price trend:** Falling ↓", help="Prices are predicted to decrease")
                else:
                    st.markdown("**Price trend:** Stable →", help="Prices are predicted to remain stable")

            # Festival Date
            if pd.notna(product.get('Festival Date')):
                st.caption(f"**Date:** {product['Festival Date'].strftime('%b %d, %Y')}")

            # Description (collapsible)
            description = safe_get(product, ['Description', 'Product_Description', 'desc'], "")
            if description:
                with st.expander("ℹ️ Description"):
                    st.write(description[:300] + "..." if len(description) > 300 else description)

def examine_dataset(df):
    """Print information about the dataset to help debug image issues"""
    st.subheader("Dataset Information")
    st.write(f"Number of rows: {len(df)}")
    st.write(f"Columns: {', '.join(df.columns)}")

    # Check for image-related columns
    image_cols = [col for col in df.columns if
                  any(img_term in col.lower() for img_term in ['image', 'img', 'picture', 'photo', 'thumbnail'])]
    if image_cols:
        st.write(f"Possible image columns: {', '.join(image_cols)}")

        # Sample some image values
        st.write("Sample image values:")
        for col in image_cols:
            sample_values = df[col].dropna().head(3).tolist()
            st.code(f"{col}: {sample_values}")
    else:
        st.warning("No image-related columns found in the dataset")

    return image_cols

def get_category_icon(category):
    """Generate SVG icon based on product category"""
    # Default colors
    bg_color = "#f0f0f0"
    icon_color = "#3366cc"

    # Customize based on category
    if 'cosmetic' in category or 'makeup' in category or 'beauty' in category:
        icon = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="100" height="100">
                <circle cx="12" cy="12" r="10" fill="{bg}"/>
                <path d="M8,8 L16,8 L16,16 C16,16 12,18 8,16 Z" fill="{color}"/>
                <circle cx="12" cy="6" r="2" fill="{color}"/>
            </svg>""".format(bg=bg_color, color=icon_color)

    elif 'skin' in category or 'cream' in category or 'lotion' in category:
        icon = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="100" height="100">
                <circle cx="12" cy="12" r="10" fill="{bg}"/>
                <rect x="8" y="6" width="8" height="12" rx="2" fill="{color}"/>
                <rect x="10" y="9" width="4" height="2" fill="{bg}"/>
            </svg>""".format(bg=bg_color, color=icon_color)

    elif 'hair' in category or 'shampoo' in category:
        icon = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="100" height="100">
                <circle cx="12" cy="12" r="10" fill="{bg}"/>
                <path d="M9,5 C14,5 14,10 12,13 C10,16 10,19 12,19 L12,5 Z" fill="{color}"/>
            </svg>""".format(bg=bg_color, color=icon_color)

    elif 'clothing' in category or 'apparel' in category or 'wear' in category:
        icon = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="100" height="100">
                <circle cx="12" cy="12" r="10" fill="{bg}"/>
                <path d="M8,6 L10,6 L12,8 L14,6 L16,6 L16,12 L14,14 L14,18 L10,18 L10,14 L8,12 Z" fill="{color}"/>
            </svg>""".format(bg=bg_color, color=icon_color)

    elif 'electronic' in category or 'device' in category or 'gadget' in category:
        icon = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="100" height="100">
                <circle cx="12" cy="12" r="10" fill="{bg}"/>
                <rect x="7" y="6" width="10" height="8" rx="1" fill="{color}"/>
                <rect x="10" y="14" width="4" height="4" fill="{color}"/>
            </svg>""".format(bg=bg_color, color=icon_color)

    else:
        # Default gift icon
        icon = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="100" height="100">
                <circle cx="12" cy="12" r="10" fill="{bg}"/>
                <rect x="6" y="8" width="12" height="2" fill="{color}"/>
                <rect x="6" y="10" width="12" height="6" fill="{color}"/>
                <rect x="11" y="8" width="2" height="8" fill="{bg}"/>
                <path d="M8,7 C8,5 10,5 12,7 C14,5 16,5 16,7 L8,7 Z" fill="{color}"/>
            </svg>""".format(bg=bg_color, color=icon_color)

    # HTML wrapper for SVG
    return f"""
    <div style="text-align: center; margin: 10px auto; width: 100%;">
        {icon}
    </div>
    """

def get_product_recommendations(df, selected_product, n=3):
    """Get similar product recommendations"""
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

def main():
    # UI Layout
    st.title("🎉 Festival Shopping Assistant")
    st.markdown("Find the best deals for upcoming festivals!")

    # File Upload
    uploaded_files = st.file_uploader(
        "Upload your product files (CSV or Excel)",
        type=['csv', 'xlsx'],
        accept_multiple_files=True,
        help="Upload files containing product data with columns like 'Product Name', 'Price', 'Category', etc."
    )

    if not uploaded_files:
        st.info("Please upload your product files to get started")
        return

    # Data Loading
    with st.spinner("Loading and processing data..."):
        all_products = pd.concat([load_data(f) for f in uploaded_files], ignore_index=True)

    if all_products.empty:
        st.error("No valid products found in the uploaded files")
        return

    st.success(f"✅ Loaded {len(all_products)} products")

    # Dataset Examination
    with st.expander("Dataset Information (Click to expand)"):
        image_columns = examine_dataset(all_products)

    # Date Selection
    col1, col2 = st.columns(2)
    with col1:
        selected_date = st.date_input(
            "Select festival date",
            datetime(2025, 1, 1),
            help="Select a date to see festivals around that time"
        )

    with col2:
        use_arima = st.toggle(
            "Enable price trend analysis",
            value=True,
            help="Predict whether prices are likely to rise or fall"
        )

    # Sidebar with festivals
    with st.sidebar:
        st.subheader(f"🗓️ {selected_date.strftime('%B %Y')} Festivals")
        for fest in FESTIVALS.get(selected_date.month, []):
            st.write(f"- {fest}")

        st.divider()
        st.markdown("**Filters**")
        min_price, max_price = st.slider(
            "Price Range",
            0, 10000,
            (0, 10000),
            step=100
        )

        if 'Category' in all_products.columns:
            categories = all_products['Category'].dropna().unique()
            selected_categories = st.multiselect(
                "Select Categories",
                categories,
                default=categories[:3] if len(categories) > 0 else []
            )

    # Data Validation
    required_cols = ['Festival', 'Festival Date']
    missing_cols = [col for col in required_cols if col not in all_products.columns]
    if missing_cols:
        st.warning(f"Missing required columns: {', '.join(missing_cols)}")
        return

    # Filter products by date range
    selected_date = pd.Timestamp(selected_date)
    date_range = all_products[
        (all_products['Festival Date'].notna()) &
        (all_products['Festival Date'] >= selected_date - timedelta(days=15)) &
        (all_products['Festival Date'] <= selected_date + timedelta(days=15))
    ]

    # Apply price filter
    price_col = next((col for col in all_products.columns if 'price' in col.lower()), None)
    if price_col:
        date_range = date_range[
            (date_range[price_col] >= min_price) &
            (date_range[price_col] <= max_price)
        ]

    # Apply category filter
    if 'Category' in all_products.columns and selected_categories:
        date_range = date_range[date_range['Category'].isin(selected_categories)]

    if not date_range.empty:
        festival_list = date_range['Festival'].dropna().unique()

        if len(festival_list) > 0:
            selected_fest = st.selectbox(
                "Select festival",
                festival_list,
                index=0
            )

            products = date_range[date_range['Festival'] == selected_fest]

            if use_arima:
                with st.spinner("Analyzing price trends..."):
                    products = apply_arima_analysis(products)

            st.subheader(f"🎁 Top Products for {selected_fest}")

            # Sorting options
            sort_options = ["Default", "Price: Low to High", "Price: High to Low", "Trend: Rising First",
                          "Trend: Falling First"]
            sort_by = st.radio(
                "Sort by",
                sort_options,
                horizontal=True,
                index=0
            )

            # Apply sorting
            if sort_by != "Default":
                if price_col:
                    if sort_by == "Price: Low to High":
                        products = products.sort_values(price_col)
                    elif sort_by == "Price: High to Low":
                        products = products.sort_values(price_col, ascending=False)
                    elif sort_by == "Trend: Rising First" and "price_trend" in products:
                        products = products.sort_values("price_trend", ascending=False)
                    elif sort_by == "Trend: Falling First" and "price_trend" in products:
                        products = products.sort_values("price_trend", ascending=True)

            # Display products in grid
            cols = st.columns(3)
            displayed_products = []

            for i, (_, product) in enumerate(products.head(9).iterrows()):
                show_product(product, cols[i % 3])
                displayed_products.append(product)

            # Recommendations
            if len(displayed_products) > 0:
                st.subheader("💡 You may also like")
                selected_idx = min(len(displayed_products) - 1, 0)
                recommended = get_product_recommendations(products, displayed_products[selected_idx], n=3)
                rec_cols = st.columns(3)

                for i, (_, rec_product) in enumerate(recommended.iterrows()):
                    if i < 3:
                        show_product(rec_product, rec_cols[i])
        else:
            st.warning("No festivals found for the selected date range")
    else:
        st.warning("No products found for selected dates and filters")

if __name__ == "__main__":
    main()