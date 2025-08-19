import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle  # ✅ Save & Load ARIMA Model
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima

# 🔹 Load Festival Sales Dataset
df = pd.read_csv(r"C:\Users\raajj\Downloads\festival_sales_expanded.csv")

# ✅ Convert Date Column to Datetime
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# ✅ Set Date as Index & Resample to Monthly Sales
df.set_index("Date", inplace=True)
df = df.resample('M').sum()

# 🔹 Festival Dates Mapping (EXPANDED LIST ✅)
festival_dates = {
    "Diwali": ["01-11", "20-10", "08-11"],
    "Christmas": ["25-12", "25-12", "25-12"],
    "Holi": ["25-03", "14-03", "04-03"],
    "Eid": ["10-04", "30-03", "19-03"],
    "Pongal": ["14-01", "14-01", "14-01"],
    "Navratri": ["03-10", "22-09", "10-09"],
    "Raksha Bandhan": ["19-08", "08-08", "26-08"],
    "Ganesh Chaturthi": ["07-09", "27-08", "15-09"],
    "Makar Sankranti": ["15-01", "15-01", "15-01"],
    "Onam": ["15-09", "04-09", "24-08"]
}

# 🔹 Get User Input (Day & Month Only)
user_input = input("Enter a date (DD-MM): ").strip()

# 🔹 Identify the Festival Based on User Input
festival_found = None
for festival, dates in festival_dates.items():
    if user_input in dates:
        festival_found = festival
        break

if not festival_found:
    print("❌ No major festival found on this date.")
    exit()

print(f"\n🎉 **Festival on {user_input}: {festival_found}** 🎉")

# 🚀 Train ARIMA Model for Sales Prediction
print("🔍 Finding the Best ARIMA Parameters...")
model_auto = auto_arima(df["Sales"], seasonal=True, m=12, trace=True, suppress_warnings=True)
order, seasonal_order = model_auto.order, model_auto.seasonal_order
print(f"✅ Best ARIMA Order: {order}, Seasonal Order: {seasonal_order}")

print("🚀 Training ARIMA Model...")
model = ARIMA(df["Sales"], order=order, seasonal_order=seasonal_order)
model_fit = model.fit()

# ✅ Save the Trained Model
model_path = "festival_sales_arima.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model_fit, f)

# 🔄 Load the Saved Model
with open(model_path, "rb") as f:
    loaded_model = pickle.load(f)

# 🔹 Forecast Sales for the Entered Festival Date
forecast_steps = 6  # Predicting next 6 months
forecast = loaded_model.forecast(steps=forecast_steps)
predicted_sales = forecast.iloc[-1]

print(f"📊 **Predicted Sales for {festival_found}: {int(predicted_sales)} units**")

# 🔹 Recommend Top-Selling Products & Prices
festival_sales = df[df["Festival"] == festival_found]
if not festival_sales.empty:
    top_products = festival_sales.groupby("Product")[["Sales", "Price (?)"]].sum().sort_values(by="Sales", ascending=False).head(5)
    print("\n🎁 **Recommended Products & Prices:**")
    for product, row in top_products.iterrows():
        print(f"✅ {product} - Sold {int(row['Sales'])} units | Avg. Price: ₹{int(row['Price (?)'] / row['Sales'])}")
else:
    print("❌ No past sales data available for this festival.")

# 🔹 Plot Predicted Sales
plt.figure(figsize=(10, 5))
plt.plot(df["Sales"], label="Actual Sales", color="blue")
plt.axvline(x=df.index[-1], color="green", linestyle="dashed", label=f"Predicted Sales for {festival_found}")
plt.title("Festival Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales Volume")
plt.legend()
plt.grid()
plt.show()
