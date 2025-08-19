import streamlit as st
import pandas as pd
import ast
from datetime import timedelta
from PIL import Image
import requests
from io import BytesIO

# ========== CONSTANTS ==========
INDIAN_FESTIVALS = {
    1: ["New Year", "Makar Sankranti", "Pongal", "Lohri", "Republic Day"],
    2: ["Valentine's Day", "Vasant Panchami", "Maha Shivaratri"],
    3: ["Holi", "Ugadi", "Gudi Padwa", "Hola Mohalla"],
    4: ["Ram Navami", "Mahavir Jayanti", "Good Friday", "Easter", "Baisakhi"],
    5: ["Akshaya Tritiya", "Buddha Purnima", "Eid al-Fitr"],
    6: ["Rath Yatra", "Guru Arjan Dev Martyrdom Day"],
    7: ["Guru Purnima", "Bakrid", "Hariyali Teej"],
    8: ["Raksha Bandhan", "Independence Day", "Janmashtami", "Onam"],
    9: ["Ganesh Chaturthi", "Navratri Begins", "Teacher's Day"],
    10: ["Dussehra", "Navratri", "Durga Puja", "Karva Chauth", "Diwali", "Dhanteras", "Naraka Chaturdashi"],
    11: ["Govardhan Puja", "Bhai Dooj", "Chhath Puja", "Guru Nanak Jayanti"],
    12: ["Christmas", "New Year", "Winter Sale"]
}


# ========== HELPER FUNCTIONS ==========
def get_valid_image_url(raw_url):
    """Extract valid image URL from potentially malformed input"""
    if pd.isna(raw_url):
        return "https://via.placeholder.com/200"
    try:
        if isinstance(raw_url, str) and (raw_url.startswith(('{', '['))):
            parsed = ast.literal_eval(raw_url)
            if isinstance(parsed, dict):
                return next((v for v in parsed.values() if isinstance(v, str)), None)
            elif isinstance(parsed, list):
                return next((item for item in parsed if isinstance(item, str)), None)
        if isinstance(raw_url, str) and raw_url.startswith(('http', 'www')):
            return raw_url.strip()
    except:
        pass
    return "https://via.placeholder.com/200"


def clean_price(price):
    """Clean price values by removing currency symbols and commas"""
    if pd.isna(price):
        return 0.0
    try:
        return float(str(price).replace('₹', '').replace(',', '').strip())
    except:
        return 0.0


def display_product_card(row, col):
    """Display a single product card with error handling"""
    with col:
        try:
            # Display product image
            img_url = get_valid_image_url(row['Image_URL'])
            try:
                response = requests.get(img_url, timeout=5)
                img = Image.open(BytesIO(response.content))
                st.image(img, caption=row['Product_Name'], use_container_width=True)
            except:
                st.image(img_url, caption=row['Product_Name'], use_container_width=True)

            # Display product info
            st.write(f"**🛍 {row['Product_Name']}**")

            # Display cleaned price
            price = clean_price(row.get('Price'))
            st.write(f"**💰 Price:** ₹{price:,.2f}" if price > 0 else "**💰 Price:** N/A")

            st.write(f"**🔧 Category:** {row.get('Category', 'N/A')}")
            st.write(f"**🚻 Gender:** {row.get('Gender', 'Unisex')}")

            if pd.notna(row.get('Festival Date')):
                st.write(f"**📅 Festival Date:** {pd.to_datetime(row['Festival Date']).strftime('%b %d, %Y')}")

        except Exception as e:
            st.error(f"Error displaying product: {str(e)}")


# ========== DATA LOADING FUNCTIONS ==========
def safe_read_csv(path, **kwargs):
    try:
        return pd.read_csv(path, encoding_errors='ignore', **kwargs)
    except Exception as e:
        st.error(f"Error loading {path}: {str(e)}")
        return pd.DataFrame()


def load_fashion_data():
    df = safe_read_csv(r"C:\Users\raajj\Downloads\cleaned_combined_with_sales.csv")
    if not df.empty:
        df = df.rename(columns={
            'sale': 'Sales',
            'Clothing Type': 'Category',
            'Product_Image': 'Image_URL'
        })
        df['Price'] = df['Price'].apply(clean_price)
        if 'Festival Date' in df.columns:
            df['Festival Date'] = pd.to_datetime(df['Festival Date'], errors='coerce')
    return df


def load_beauty_data():
    df = safe_read_csv(r)
    if not df.empty:
        df = df.rename(columns={
            'Sale': 'Sales',
            'Product Category': 'Category',
            'Product Name': 'Product_Name',
            'Product Image Url': 'Image_URL',
            'Product Price': 'Price'
        })
        df['Price'] = df['Price'].apply(clean_price)
        if 'Festival Date' in df.columns:
            df['Festival Date'] = pd.to_datetime(df['Festival Date'], errors='coerce')
    return df


def load_electronics_data():
    try:
        df = pd.read_excel("C:/Users/raajj/Downloads/merged_electronics.xlsx", sheet_name="electronics_amazon")
        df = df.rename(columns={
            'Sale': 'Sales',
            'Festival_Date': 'Festival Date',
            'Festival': 'Seasonal Festival',
            'Title': 'Product_Name',
            'Image': 'Image_URL',
            'Discounted_Price': 'Price'
        })
        df['Price'] = df['Price'].apply(clean_price)
        if 'Festival Date' in df.columns:
            df['Festival Date'] = pd.to_datetime(df['Festival Date'], errors='coerce')
        return df
    except Exception as e:
        st.error(f"Error loading electronics data: {str(e)}")
        return pd.DataFrame()


# ========== MAIN APP ==========
def main():
    st.title("🎉 Indian Festival Sales & Product Recommendation")

    # Load and merge data
    df_fashion = load_fashion_data()
    df_beauty = load_beauty_data()
    df_electronics = load_electronics_data()
    df_all = pd.concat([df_fashion, df_beauty, df_electronics], ignore_index=True)

    if not df_all.empty:
        st.success(f"✅ Loaded {len(df_all)} products from datasets")

        # Date selection with Indian festival calendar
        selected_date = st.date_input(
            "📅 Select Festival Date",
            value=pd.to_datetime("2024-10-20"),  # Default to Diwali period
            help="Try major Indian festival dates like Diwali (Oct-Nov), Holi (March) etc."
        )

        # Show upcoming Indian festivals in sidebar
        current_month = selected_date.month
        with st.sidebar:
            st.markdown(f"### 🪔 {pd.to_datetime(selected_date).strftime('%B')} Festivals")
            for fest in INDIAN_FESTIVALS.get(current_month, []):
                st.write(f"- {fest}")

        selected_date = pd.Timestamp(selected_date)

        # Enhanced Indian festival filtering
        if 'Festival Date' in df_all.columns and 'Seasonal Festival' in df_all.columns:
            df_all['Festival Date'] = pd.to_datetime(df_all['Festival Date'], errors='coerce')

            # 1. Try exact date match
            exact_match = df_all[df_all['Festival Date'] == selected_date]

            # 2. Try flexible matching for Indian festivals (±15 days)
            date_range = (
                    (df_all['Festival Date'] >= selected_date - timedelta(days=15)) &
                    (df_all['Festival Date'] <= selected_date + timedelta(days=15))
            )
            filtered_df = df_all[date_range].copy()

            # 3. Special handling for multi-day festivals
            if selected_date.month == 10:  # Diwali month
                diwali_festivals = ["Diwali", "Dhanteras", "Naraka Chaturdashi",
                                    "Lakshmi Puja", "Govardhan Puja", "Bhai Dooj"]
                diwali_match = df_all[df_all['Seasonal Festival'].isin(diwali_festivals)]
                filtered_df = pd.concat([filtered_df, diwali_match]).drop_duplicates()

            # 4. Match by festival name if date not found
            if filtered_df.empty:
                month_festivals = INDIAN_FESTIVALS.get(selected_date.month, [])
                name_match = df_all[
                    df_all['Seasonal Festival'].str.contains('|'.join(month_festivals), case=False, na=False)]
                filtered_df = name_match.copy()

                if not filtered_df.empty:
                    st.info(f"Showing {selected_date.strftime('%B')} festival products")

        # Display results with Indian festive theme
        if not filtered_df.empty:
            festivals = filtered_df['Seasonal Festival'].dropna().unique()
            selected_festival = st.selectbox("🎊 Select Festival", festivals)

            # Get top products
            festival_products = filtered_df[filtered_df['Seasonal Festival'] == selected_festival]
            festival_products = festival_products.sort_values('Sales', ascending=False).head(12)

            # Festival-specific theming
            festival_theme = {
                "Diwali": "🪔 Diwali Special Offers (Lights, Decor, Gifts)",
                "Holi": "🎨 Holi Color Festival Deals",
                "Navratri": "💃 Navratri Dandiya Specials",
                "Eid": "🌙 Eid Mubarak Collection",
                "Christmas": "🎄 Christmas Gift Ideas",
                "Raksha Bandhan": "🪢 Rakhi Gift Hampers",
                "Dussehra": "🪓 Dussehra Special Discounts"
            }

            st.subheader(festival_theme.get(selected_festival, f"🎁 Top Products for {selected_festival}"))

            # Display products in grid
            cols = st.columns(3)
            for idx, (_, row) in enumerate(festival_products.iterrows()):
                display_product_card(row, cols[idx % 3])

            # Festival shopping guide
            st.markdown("### 🛍️ Festival Shopping Guide")
            if "Diwali" in selected_festival:
                st.write("- Best Deals on: LED Lights, Pooja Items, Sweets")
                st.write("- Top Categories: Home Decor, Kitchen Appliances, Gold Jewelry")
            elif "Holi" in selected_festival:
                st.write("- Must Haves: Organic Colors, Water Guns, White Kurtas")
                st.write("- Special Offers: Sunscreen, Hair Care, Sunglasses")
            elif "Navratri" in selected_festival:
                st.write("- Popular Picks: Chaniya Cholis, Dandiya Sticks, Ethnic Wear")
        else:
            st.warning("⚠ No festivals found. Try these dates for best results:")
            st.write("- Diwali: October 20-25, 2024")
            st.write("- Holi: March 14-15, 2024")
            st.write("- Raksha Bandhan: August 19, 2024")
    else:
        st.error("❌ No data available - please check your input files")


if __name__ == "__main__":
    main()