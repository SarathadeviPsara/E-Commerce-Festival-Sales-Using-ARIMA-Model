import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.preprocessing import MinMaxScaler
import random
from warnings import filterwarnings

filterwarnings('ignore')  # Suppress warnings for cleaner output


# Define clean_data function first
def clean_data(df):
    """Clean and preprocess the data"""
    # If df is a dict of sheets, concatenate them
    if isinstance(df, dict):
        df = pd.concat(df.values(), ignore_index=True)

    # Handle missing values
    df = df.dropna(subset=['Product_name', 'Popularity'])

    # Ensure proper data types
    if 'Festival_Date' in df.columns:
        df['Festival_Date'] = pd.to_datetime(df['Festival_Date'], errors='coerce')

    return df


# Now load and clean data
df = pd.read_excel(r"C:\Users\raajj\Downloads\amazon_modified.xlsx", sheet_name=None)
df = clean_data(df)


# Define other missing functions
def get_festival_recommendations(date_input):
    """Placeholder for recommendation logic"""
    date = pd.to_datetime(date_input)
    # Simple recommendation: top products by popularity near festival dates
    recommendations = df.sort_values('Popularity', ascending=False).head(10)
    return recommendations


def display_recommendations(recommendations):
    """Display product recommendations"""
    print("\nRecommended Products:")
    print(recommendations[['Product_name', 'Popularity']].to_string(index=False))

# Improved sales data simulation with trends and seasonality
def generate_sales_data(df):
    date_range = pd.date_range(start='2023-01-01', end='2023-12-31')
    product_sales = {}

    for idx, row in df.iterrows():
        # Base sales with product-specific characteristics
        base_sales = 50 + (row['Popularity'] * 150)

        # Weekly seasonality (higher on weekends)
        weekday_effect = np.array([1.0 if d.weekday() < 5 else 1.8 for d in date_range])

        # Annual seasonality (higher in holiday months)
        month_effect = np.array([1.2 if m in [11, 12, 1] else 1.0 for m in date_range.month])

        # Festival boost
        festival_boost = np.zeros(len(date_range))
        if pd.notnull(row['Festival_Date']):
            festival_date = row['Festival_Date'].replace(year=2023)
            days_around = 14  # 2 weeks around festival
            for i in range(len(date_range)):
                days_diff = abs((date_range[i] - festival_date).days)
                if days_diff <= days_around:
                    festival_boost[i] = (1 - (days_diff / days_around)) * 300 * row['Popularity']

        # Generate sales with all effects
        sales = (base_sales * weekday_effect * month_effect) + festival_boost

        # Add some random noise (but less than before)
        noise = np.random.normal(0, 20, len(date_range))
        sales = sales + noise

        # Ensure no negative sales
        product_sales[row['Product_name']] = np.maximum(10, sales)

    return pd.DataFrame(product_sales, index=date_range)


sales_df = generate_sales_data(df)


# Robust ARIMA modeling
def train_arima_model(ts_data):
    try:
        # Use auto_arima to find best parameters
        model = auto_arima(ts_data, seasonal=False,
                           suppress_warnings=True,
                           error_action='ignore',
                           max_p=3, max_q=3, max_d=1,
                           stepwise=True)
        return model
    except:
        # Fallback to simple average if ARIMA fails
        return None


def predict_demand(start_date, end_date):
    predictions = {}
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    forecast_days = (end_date - start_date).days + 1

    # Only process top 20 products for demo
    top_products = sales_df.mean().sort_values(ascending=False).head(20).index

    for product in top_products:
        ts_data = sales_df[product].dropna()

        if len(ts_data) < 30:  # Need sufficient data
            continue

        model = train_arima_model(ts_data)

        if model is not None:
            try:
                forecast = model.predict(n_periods=forecast_days)
                predictions[product] = forecast
            except:
                # Fallback to historical average if prediction fails
                predictions[product] = [ts_data.mean()] * forecast_days

    if not predictions:
        # Ultimate fallback - return historical averages
        print("Warning: Using historical averages as fallback")
        avg_demand = sales_df.mean().sort_values(ascending=False).head(10)
        pred_df = pd.DataFrame([avg_demand.values],
                               columns=avg_demand.index,
                               index=[start_date])
    else:
        pred_df = pd.DataFrame(predictions,
                               index=pd.date_range(start_date, end_date))

    return pred_df


# Updated main function with better error handling
def inventory_optimization_system():
    print("Inventory and Supply Chain Optimization for Festival Sales Prediction")
    print("=" * 80)

    while True:
        print("\nOptions:")
        print("1. Get product recommendations for specific dates")
        print("2. Predict demand for a date range")
        print("3. Exit")

        choice = input("Enter your choice (1-3): ")

        if choice == '1':
            date_input = input("Enter date (YYYY-MM-DD): ")
            try:
                recommendations = get_festival_recommendations(date_input)
                display_recommendations(recommendations)
            except Exception as e:
                print(f"Error: {e}. Please enter a valid date.")

        elif choice == '2':
            start_date = input("Enter start date (YYYY-MM-DD): ")
            end_date = input("Enter end date (YYYY-MM-DD): ")
            try:
                predictions = predict_demand(start_date, end_date)
                print("\nPredicted Demand:")

                # Calculate and display average demand
                avg_demand = predictions.mean().sort_values(ascending=False)
                print(avg_demand.head(10))

                # Plot top products
                if len(avg_demand) > 0:
                    top_products = avg_demand.head(5)
                    plt.figure(figsize=(12, 6))
                    top_products.plot(kind='bar')
                    plt.title(f"Top Products by Predicted Demand ({start_date} to {end_date})")
                    plt.ylabel("Average Daily Demand")
                    plt.xticks(rotation=45, ha='right')
                    plt.tight_layout()
                    plt.show()
                else:
                    print("No valid predictions available.")

            except Exception as e:
                print(f"Error: {e}. Please enter valid dates.")

        elif choice == '3':
            print("Exiting the system...")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    inventory_optimization_system()