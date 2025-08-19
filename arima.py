import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle  # ✅ For saving and loading model
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima

# 🔹 Load dataset
df = pd.read_csv(r"C:\Users\raajj\Downloads\festival_sales_final.csv")

# ✅ Convert Date column to datetime format
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# ✅ Set Date as index and Resample data to Monthly Sales
df.set_index("Date", inplace=True)
df = df.resample('M').sum()

# 🔹 Plot Sales Trend
plt.figure(figsize=(10, 5))
plt.plot(df["Sales"], label="Sales Data")
plt.title("Festival Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales Volume")
plt.legend()
plt.show()

# ✅ Auto ARIMA for best parameters
print("🔍 Finding the best ARIMA parameters...")
model_auto = auto_arima(df["Sales"], seasonal=True, m=12, trace=True, suppress_warnings=True)
order = model_auto.order
seasonal_order = model_auto.seasonal_order
print(f"✅ Best ARIMA Order: {order}, Seasonal Order: {seasonal_order}")

# 🔹 Train ARIMA Model
print("🚀 Training ARIMA Model...")
model = ARIMA(df["Sales"], order=order, seasonal_order=seasonal_order)
model_fit = model.fit()

# ✅ Save the trained model
model_path = "festival_sales_arima.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model_fit, f)
print(f"✅ Model saved successfully at: {model_path}")

# 🔹 Load the saved model
print("🔄 Loading Saved Model...")
with open(model_path, "rb") as f:
    loaded_model = pickle.load(f)
print("✅ Model Loaded Successfully!")

# 🔹 Forecast Future Sales
forecast_steps = 6  # Predict next 6 months
forecast = loaded_model.forecast(steps=forecast_steps)
print("📊 Future Sales Predictions:\n", forecast)

# 🔹 Plot Predictions
plt.figure(figsize=(10, 5))
plt.plot(df["Sales"], label="Actual Sales")
plt.plot(pd.date_range(start=df.index[-1], periods=forecast_steps + 1, freq="M")[1:], forecast,
         label="Predicted Sales", linestyle="dashed", color="red")
plt.title("Festival Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales Volume")
plt.legend()
plt.show()
