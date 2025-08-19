import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from PIL import Image
import requests
from io import BytesIO
import json
import ast
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# Set page configuration
st.set_page_config(
    page_title="Festival Deals Finder",
    page_icon="🎉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #FF5722;
        text-align: center;
        margin-bottom: 1rem;
        padding-bottom: 1rem;
        border-bottom: 2px solid #FF9800;
    }
    .card {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 1.5rem;
        background-color: #f9f9f9;
        height: 100%;
        transition: transform 0.3s, box-shadow 0.3s;
    }
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.1);
    }
    .price-tag {
        background-color: #2E7D32;
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 15px;
        font-weight: bold;
        display: inline-block;
        margin-top: 0.5rem;
    }
    .festival-badge {
        background-color: #FF9800;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 10px;
        font-size: 0.8rem;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# Helper functions
def load_sample_data():
    # Create sample data from the provided examples
    data = [
        {
            "Product Id": "b77f3da33be6e65f6183da6ada8c07ca",
            "Product Brand Code": "BZ1000",
            "Retailer": "nykaa.com",
            "Product Category": "Makeup > Face > Contour",
            "Product Brand": "ETUDE HOUSE",
            "Product Name": "ETUDE HOUSE Face Color Shading - 02",
            "Product Price": 600,
            "Product Url": "https://www.nykaa.com/c/p/760922?skuId=760920",
            "Product Description": "Etude House Face Color Shading provides a shading effect...",
            "Product Currency": "IRN",
            "Product Image Url": "https://images-static.nykaa.com/media/catalog/product/tr:h-800,w-800,cm-pad_resize/1/c/1c02e368809587384266.jpg",
            "Product Rating": 4.6,
            "Product Reviews Count": 4,
            "Festival": "Pongal",
            "Festival Date": "14/01/2025",
            "Sale": 40,
            "Description": "The ETUDE HOUSE Face Color Shading - 02 is a must-have..."
        },
        {
            "Product Id": "f54658c5d511195b6621a640fb743b1b",
            "Product Brand Code": "BH5931",
            "Retailer": "nykaa.com",
            "Product Category": "Brand > L'Oreal Paris",
            "Product Brand": "L'Oreal Paris",
            "Product Name": "L'Oreal Paris Glow Mon Amour Highlighting Drops - 02 Loving Peach",
            "Product Price": 454,
            "Product Url": "https://www.nykaa.com/c/p/565974?skuId=565973",
            "Product Description": "It's time to skip the snooze button and get up and glow...",
            "Product Currency": "IRN",
            "Product Image Url": "https://images-static.nykaa.com/media/catalog/product/tr:h-800,w-800,cm-pad_resize/e/c/ec661e13600523560905_1.jpg",
            "Product Rating": 4.3,
            "Product Reviews Count": 147,
            "Festival": "Independence Day",
            "Festival Date": "15/08/2025",
            "Sale": 1470,
            "Description": "The L'Oreal Paris Glow Mon Amour Highlighting Drops..."
        },
        {
            "Product Name": "PACK OF 2 STRIPED POPLIN BOXERS",
            "Link": "https://www.zara.com/in/en/pack-of-2-striped-poplin-boxers-p01063301.html",
            "Product_Image": "[{'https://static.zara.net/photos///2023/I/0/2/p/1063/301/401/2/w/448/1063301401_6_1_1.jpg?ts=1691411229580': 'Image 0 of PACK OF 2 STRIPED POPLIN BOXERS from Zara'}, {'https://static.zara.net/photos///2023/I/0/2/p/1063/301/401/2/w/448/1063301401_6_2_1.jpg?ts=1690363286583': 'Image 1 of PACK OF 2 STRIPED POPLIN BOXERS from Zara'}]",
            "Price": 1990.00,
            "Seasonal Festival": "Ram Navami",
            "Festival Date": "17/04/2024",
            "sale": 2,
            "Description": "PACK OF 2 STRIPED POPLIN BOXERS is a stylish and comfortable accessories...",
            "Clothing Type": "ACCESSORIES",
            "Gender": "MEN"
        },
        {
            "Product Name": "PACK OF 2 STRIPED POPLIN BOXERS",
            "Link": "https://www.zara.com/in/en/pack-of-2-striped-poplin-boxers-p00775304.html",
            "Product_Image": "[{'https://static.zara.net/photos///2023/I/0/2/p/0775/304/555/2/w/448/0775304555_6_1_1.jpg?ts=1685087981331': 'Image 0 of PACK OF 2 STRIPED POPLIN BOXERS from Zara'}, {'https://static.zara.net/photos///2023/I/0/2/p/0775/304/555/2/w/448/0775304555_6_2_1.jpg?ts=1685087980466': 'Image 1 of PACK OF 2 STRIPED POPLIN BOXERS from Zara'}]",
            "Price": 1990.00,
            "Seasonal Festival": "Baisakhi",
            "Festival Date": "13/04/2024",
            "sale": 50,
            "Description": "PACK OF 2 STRIPED POPLIN BOXERS is a stylish and comfortable accessories...",
            "Clothing Type": "ACCESSORIES",
            "Gender": "MEN"
        }
    ]

    df = pd.DataFrame(data)

    # Standardize column names
    df['Festival'] = df.apply(lambda x: x['Seasonal Festival'] if pd.isna(x.get('Festival')) else x['Festival'], axis=1)
    df['Festival Date'] = pd.to_datetime(df['Festival Date'], format='mixed', errors='coerce')
    df['Price'] = df.apply(lambda x: x['Product Price'] if pd.notna(x.get('Product Price')) else x['Price'], axis=1)
    df['Discount'] = df.apply(lambda x: x['Sale'] if pd.notna(x.get('Sale')) else x['sale'], axis=1)

    return df


def get_festival_emoji(festival_name):
    festival_name = str(festival_name).lower()
    if "christmas" in festival_name:
        return "🎄"
    elif "diwali" in festival_name:
        return "🪔"
    elif "holi" in festival_name:
        return "🎨"
    elif "valentine" in festival_name:
        return "❤️"
    elif "new year" in festival_name:
        return "🎊"
    elif "independence" in festival_name:
        return "🏛️"
    elif "eid" in festival_name:
        return "🌙"
    elif "easter" in festival_name:
        return "🐰"
    elif "pongal" in festival_name:
        return "🍲"
    elif "ram navami" in festival_name:
        return "🕉️"
    elif "baisakhi" in festival_name:
        return "🌾"
    else:
        return "🎉"


def show_product(product, col):
    with col:
        with st.container():
            st.markdown('<div class="card">', unsafe_allow_html=True)

            # Handle image display
            img_url = None
            if 'Product Image Url' in product and pd.notna(product['Product Image Url']):
                img_url = product['Product Image Url']
            elif 'Product_Image' in product and pd.notna(product['Product_Image']):
                try:
                    images = ast.literal_eval(product['Product_Image'])
                    if isinstance(images, list) and len(images) > 0:
                        img_url = list(images[0].keys())[0]
                except:
                    pass

            if img_url:
                try:
                    response = requests.get(img_url, timeout=5)
                    img = Image.open(BytesIO(response.content))
                    st.image(img, use_column_width=True)
                except:
                    st.image("https://via.placeholder.com/300x300.png?text=No+Image", use_column_width=True)
            else:
                st.image("https://via.placeholder.com/300x300.png?text=No+Image", use_column_width=True)

            # Product name
            name = product.get('Product Name') or product.get('Product_Name', 'Unknown Product')
            st.markdown(f"<h3>{name}</h3>", unsafe_allow_html=True)

            # Category/Brand
            category = product.get('Product Category') or product.get('Clothing Type', '')
            if category:
                st.markdown(f'<span class="festival-badge">{category}</span>', unsafe_allow_html=True)

            # Rating if available
            rating = product.get('Product Rating')
            if pd.notna(rating):
                st.markdown(f"{'⭐' * int(rating)} {float(rating):.1f}", unsafe_allow_html=True)

            # Price and discount
            price = product.get('Price', 0)
            discount = product.get('Discount', 0)

            if pd.notna(price):
                if pd.notna(discount) and discount > 0:
                    original_price = price * 100 / (100 - discount)
                    st.markdown(
                        f'<div><span style="text-decoration: line-through;">₹{original_price:,.2f}</span> '
                        f'<span class="price-tag">₹{price:,.2f}</span> '
                        f'<span style="color: #C62828; font-weight: bold;">({discount}% OFF)</span></div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(f'<span class="price-tag">₹{price:,.2f}</span>', unsafe_allow_html=True)

            # Festival date
            if pd.notna(product.get('Festival Date')):
                date_str = product['Festival Date'].strftime('%b %d, %Y')
                days_until = (product['Festival Date'] - datetime.now()).days
                if days_until > 0:
                    st.markdown(f'<p>Festival Date: {date_str} (in {days_until} days)</p>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<p>Festival Date: {date_str}</p>', unsafe_allow_html=True)

            # Description expander
            description = product.get('Description') or product.get('Product Description', '')
            if description:
                with st.expander("View Details"):
                    st.write(description[:500] + "..." if len(description) > 500 else description)

            st.markdown('</div>', unsafe_allow_html=True)


def get_product_recommendations(df, selected_product, n=3):
    if len(df) <= n:
        return df

    try:
        # Combine text features for similarity comparison
        text_features = []
        for _, row in df.iterrows():
            name = str(row.get('Product Name', ''))
            desc = str(row.get('Description', '')) or str(row.get('Product Description', ''))
            category = str(row.get('Product Category', '')) or str(row.get('Clothing Type', ''))
            text_features.append(f"{name} {desc} {category}".lower())

        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(text_features)

        # Get selected product text
        selected_name = str(selected_product.get('Product Name', ''))
        selected_desc = str(selected_product.get('Description', '')) or str(
            selected_product.get('Product Description', ''))
        selected_cat = str(selected_product.get('Product Category', '')) or str(
            selected_product.get('Clothing Type', ''))
        selected_text = f"{selected_name} {selected_desc} {selected_cat}".lower()

        # Transform selected product text
        selected_vector = vectorizer.transform([selected_text])

        # Calculate cosine similarity
        cosine_similarities = cosine_similarity(selected_vector, tfidf_matrix).flatten()

        # Get indices of most similar products
        similar_indices = cosine_similarities.argsort()[-n - 1:-1][::-1]

        # Get the similar products
        similar_products = df.iloc[similar_indices]
        return similar_products
    except Exception as e:
        print(f"Recommendation error: {str(e)}")
        return df.sample(min(n, len(df)))


# Main app function
def main():
    st.markdown('<h1 class="main-header">Festival Deals Finder</h1>', unsafe_allow_html=True)

    # Load sample data
    all_products = load_sample_data()

    # Sidebar filters
    with st.sidebar:
        st.markdown("### Filter Options")

        # Date selection
        selected_date = st.date_input(
            "Select festival date range",
            value=datetime.now(),
            min_value=datetime(2024, 1, 1),
            max_value=datetime(2025, 12, 31)
        )

        # Price range
        min_price, max_price = int(all_products['Price'].min()), int(all_products['Price'].max())
        price_range = st.slider(
            "Price range (₹)",
            min_value=min_price,
            max_value=max_price,
            value=(min_price, max_price)
        )

        # Category filter
        categories = all_products['Product Category'].dropna().unique().tolist() + \
                     all_products['Clothing Type'].dropna().unique().tolist()
        categories = [c for c in categories if str(c) != 'nan']
        selected_categories = st.multiselect(
            "Filter by category",
            options=sorted(set(categories)),
            default=[]
        )

    # Filter products by date
    selected_date = pd.Timestamp(selected_date)
    date_range = all_products[
        (all_products['Festival Date'].notna()) &
        (all_products['Festival Date'] >= selected_date - timedelta(days=15)) &
        (all_products['Festival Date'] <= selected_date + timedelta(days=15))
        ]

    # Apply additional filters
    filtered_products = date_range[
        (date_range['Price'] >= price_range[0]) &
        (date_range['Price'] <= price_range[1])
        ]

    if selected_categories:
        filtered_products = filtered_products[
            filtered_products['Product Category'].isin(selected_categories) |
            filtered_products['Clothing Type'].isin(selected_categories)
            ]

    # Get unique festivals
    festival_list = filtered_products['Festival'].dropna().unique()

    if len(festival_list) == 0:
        st.warning("No festivals found for the selected filters")
        st.stop()

    # Display festivals in tabs
    festival_tabs = st.tabs([f"{get_festival_emoji(fest)} {fest}" for fest in festival_list])

    for i, fest_tab in enumerate(festival_tabs):
        with fest_tab:
            selected_fest = festival_list[i]
            products = filtered_products[filtered_products['Festival'] == selected_fest]

            if len(products) == 0:
                st.warning(f"No products found for {selected_fest}")
                continue

            st.markdown(f'<h2 style="font-size: 1.8rem;">Top Products for {selected_fest}</h2>', unsafe_allow_html=True)

            # Display products in a grid
            rows = min(3, (len(products) + 2) // 3)
            for row in range(rows):
                cols = st.columns(3)
                for col_idx in range(3):
                    product_idx = row * 3 + col_idx
                    if product_idx < len(products):
                        product = products.iloc[product_idx]
                        show_product(product, cols[col_idx])

            # Show recommendations
            if len(products) > 1:
                st.markdown(f'<h2 style="font-size: 1.5rem;">You May Also Like</h2>', unsafe_allow_html=True)
                selected_product = products.iloc[0]
                recommended = get_product_recommendations(products, selected_product, n=3)

                rec_cols = st.columns(3)
                for i, (_, rec_product) in enumerate(recommended.iterrows()):
                    if i < 3:
                        show_product(rec_product, rec_cols[i])


if __name__ == "__main__":
    main()