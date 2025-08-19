import pandas as pd
import os
import pickle
from statsmodels.tsa.arima.model import ARIMA

data_folder = r"C:\Users\raajj\Downloads\archive(6)"
orders_file = os.path.join(data_folder, "blinkit_orders.csv")
order_items_file = os.path.join(data_folder, "blinkit_order_items.csv")
product_file = os.path.join(data_folder, "blinkit_products.csv")

model_file = "arima_model.pkl"

orders_df = pd.read_csv(orders_file)
order_items_df = pd.read_csv(order_items_file)
product_df = pd.read_csv(product_file)

orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])
daily_sales = orders_df.groupby(orders_df["order_date"].dt.date)["order_total"].sum().reset_index()
daily_sales.columns = ["date", "total_sales"]
daily_sales["date"] = pd.to_datetime(daily_sales["date"])

if os.path.exists(model_file):
    with open(model_file, "rb") as f:
        model_fit = pickle.load(f)
else:
    model = ARIMA(daily_sales["total_sales"], order=(5, 1, 0))
    model_fit = model.fit()
    with open(model_file, "wb") as f:
        pickle.dump(model_fit, f)

product_mapping = dict(zip(product_df["product_id"], product_df["product_name"]))

# Festival Categories Mapping
festival_categories = {
    1: ["Winter Clothes", "Blankets", "Party Supplies", "New Year Cakes"],
    2: ["Flowers", "Jewelry", "Gift Hampers", "Chocolates"],
    3: ["Colors", "Thandai", "Water Guns", "Sweets"],
    4: ["Prayer Items", "Spiritual Books", "Ram Statues", "Festive Sweets"],
    5: ["Jewelry", "Silk Sarees", "Gold Coins", "Temple Offerings"],
    6: ["Mangoes", "Summer Beverages", "Cooling Drinks", "Ice Cream"],
    7: ["Rakhi", "Gift Hampers", "Chocolate Boxes", "Traditional Outfits"],
    8: ["Laddoos", "Butter", "Krishna Idols", "Traditional Sweets"],
    9: ["Modaks", "Coconut", "Ganesha Idols", "Festive Snacks"],
    10: ["Sweets", "Lights", "Dry Fruits", "Firecrackers", "Festive Wear"],
    11: ["Electronics", "Gadgets", "Home Appliances", "Fashion Deals"],
    12: ["Cakes", "Decorations", "Christmas Trees", "Wine & Cookies"],

    # Additional Indian Festivals
    4: ["Sugarcane", "Turmeric", "Fresh Produce"],
    1: ["Kite-Flying Kits", "Sesame Laddoos", "Tilgul"],
    8: ["Sweet Pongal", "Clay Lamps", "Puja Thali"],
    9: ["Navratri Dresses", "Dandiya Sticks", "Festive Sweets"],
    5: ["Fish Dishes", "Seasonal Fruits"],
    6: ["Sacrificial Meat", "Traditional Outfits"],
}

def predict_sales_and_suggest_products(start_date, end_date):
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    date_range = pd.date_range(start=start_date, end=end_date)
    forecast_steps = len(date_range)
    forecast = model_fit.forecast(steps=forecast_steps)

    festival_month = start_date.month
    suggested_products = festival_categories.get(festival_month, ["General Essentials"])

    product_prices = order_items_df["unit_price"]
    price_range = (product_prices.min(), product_prices.max())

    print("\n**Festival Sales Prediction & Product Recommendations**\n")

    print("**Predicted Sales for Each Day:**")
    for date, sales in zip(date_range.strftime("%Y-%m-%d"), forecast):
        print(f"   - {date}: ₹{sales:,.2f}")

    print("\n**Recommended Products for Festival Sales:**")
    for product in suggested_products:
        print(f"   - {product}")

    print(f"\n**Estimated Price Range:** ₹{price_range[0]:,.2f} - ₹{price_range[1]:,.2f}")

predict_sales_and_suggest_products("2025-10-24", "2025-10-28")
