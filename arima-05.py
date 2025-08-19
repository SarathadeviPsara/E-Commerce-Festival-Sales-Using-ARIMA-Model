import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# 1. Load Dataset (Replace with your file path)
df = pd.read_csv(r"C:\Users\raajj\Downloads\updated_combined_final (1).csv")  # Ensure columns match your dataset
print(df.head())

# 2. Preprocessing
# Convert 'Festival Date' to datetime
df['Festival Date'] = pd.to_datetime(df['Festival Date'])

# --- CHECK IF 'Quantity' COLUMN EXISTS ---
if 'Quantity' in df.columns:
    df['Sales'] = df['Price'] * df['Quantity']  # Sales = Price × Quantity
else:
    # If no 'Quantity', assume 'Price' column represents total sales per item
    df['Sales'] = df['Price']  # Use 'Price' as proxy for sales

# Group by date for time-series analysis
ts_data = df.groupby('Festival Date')['Sales'].sum().reset_index()
ts_data.set_index('Festival Date', inplace=True)

# 3. EDA - Plot Sales Trends
plt.figure(figsize=(12, 6))
plt.plot(ts_data.index, ts_data['Sales'], label='Actual Sales')
plt.title("Festival Sales Trends")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()

# 4. ARIMA Model Training
# Check Autocorrelation (ACF & PACF plots)
plot_acf(ts_data['Sales'], lags=20)
plot_pacf(ts_data['Sales'], lags=20)
plt.show()

# Split data into train-test (80-20 split)
train_size = int(len(ts_data) * 0.8)
train, test = ts_data[:train_size], ts_data[train_size:]

# Fit ARIMA model (p,d,q) - Adjust based on ACF/PACF
model = ARIMA(train['Sales'], order=(5,1,0))  # Example: ARIMA(5,1,0)
model_fit = model.fit()
print(model_fit.summary())

# Forecast sales
forecast = model_fit.forecast(steps=len(test))
forecast = pd.Series(forecast, index=test.index)

# Plot Forecast vs Actual
plt.figure(figsize=(12, 6))
plt.plot(train.index, train['Sales'], label='Train')
plt.plot(test.index, test['Sales'], label='Actual')
plt.plot(test.index, forecast, label='ARIMA Forecast')
plt.title("ARIMA Sales Prediction")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()

# Calculate RMSE (Model Accuracy)
rmse = np.sqrt(mean_squared_error(test['Sales'], forecast))
print(f"RMSE: {rmse}")

# 5. Inventory Optimization
# Calculate Safety Stock & Reorder Point
avg_daily_sales = ts_data['Sales'].mean()
lead_time_days = 7  # Example: 7 days for restocking
safety_stock = np.ceil(avg_daily_sales * 1.5)  # Buffer for demand variability
reorder_point = np.ceil(avg_daily_sales * lead_time_days + safety_stock)

print(f"Average Daily Sales: {avg_daily_sales}")
print(f"Safety Stock: {safety_stock}")
print(f"Reorder Point: {reorder_point}")

# 6. Future Festival Prediction (Diwali 2024 Example)
future_date = pd.to_datetime("2024-11-12")  # Diwali 2024
future_sales = model_fit.forecast(steps=30)  # Predict next 30 days
print(f"Predicted Sales for Diwali 2024: {future_sales.mean():.2f}")