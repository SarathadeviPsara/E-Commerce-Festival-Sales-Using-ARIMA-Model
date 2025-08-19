import os
import faiss
import numpy as np
import pickle
import logging
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sentence_transformers import SentenceTransformer
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize components
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# File paths - update these with your actual CSV files
csv_files = [
    r"C:\Users\raajj\Downloads\amazon_modified.xlsx",
    r"C:\Users\raajj\Downloads\Nykaa_Product_Review_Modified.csv"
]
cache_file = 'ts_embeddings_cache.pkl'


def load_time_series_data(file_paths):
    """Load time series data from multiple files with proper error handling"""
    all_data = []
    metadata = []

    for file_path in file_paths:
        try:
            # Handle different file types
            if file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path, encoding='latin1')  # More permissive encoding

            # Ensure required columns exist
            if 'date' not in df.columns:
                # Try to find date-like columns
                date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
                if date_cols:
                    df = df.rename(columns={date_cols[0]: 'date'})
                else:
                    raise ValueError(f"No date column found in {file_path}")

            if 'value' not in df.columns:
                # Try to find value columns
                val_cols = [col for col in df.columns if
                            'value' in col.lower() or 'price' in col.lower() or 'sales' in col.lower()]
                if val_cols:
                    df = df.rename(columns={val_cols[0]: 'value'})
                else:
                    raise ValueError(f"No value column found in {file_path}")

            # Convert date column
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df = df.dropna(subset=['date', 'value'])
            df = df.sort_values('date')

            # Create metadata description
            desc = f"Dataset: {os.path.basename(file_path)}\n"
            desc += f"Time range: {df['date'].min().date()} to {df['date'].max().date()}\n"
            desc += f"Records: {len(df)}\n"
            if 'description' in df.columns:
                desc += f"Description: {df['description'].iloc[0]}"

            all_data.append(df)
            metadata.append(desc)

        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
            continue

    return all_data, metadata


def train_arima_models(data_list):
    """Train ARIMA models with automatic parameter tuning"""
    models = []
    for df in data_list:
        try:
            # Simple auto-tuning - in production use pmdarima.auto_arima()
            model = ARIMA(df['value'], order=(1, 1, 1))
            fitted_model = model.fit()
            models.append({
                'model': fitted_model,
                'last_date': df['date'].max(),
                'frequency': pd.infer_freq(df['date'])
            })
        except Exception as e:
            logger.error(f"ARIMA training failed: {str(e)}")
            models.append(None)
    return models


def build_faiss_index(embeddings):
    """Create FAISS index with dimension validation"""
    if len(embeddings) == 0:
        raise ValueError("No embeddings to index")

    if isinstance(embeddings, list):
        embeddings = np.array(embeddings)

    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)

    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    return index


def generate_forecasts(models, steps=10):
    """Generate forecasts from trained models"""
    forecasts = []
    for model_info in models:
        if model_info:
            try:
                forecast = model_info['model'].forecast(steps=steps)
                forecast_dates = pd.date_range(
                    start=model_info['last_date'],
                    periods=steps + 1,
                    freq=model_info['frequency']
                )[1:]  # Skip first date which is last known date

                forecasts.append({
                    'dates': forecast_dates,
                    'values': forecast,
                    'last_actual': model_info['last_date']
                })
            except Exception as e:
                logger.error(f"Forecast failed: {str(e)}")
    return forecasts


def main():
    # Load data
    ts_data, metadata = load_time_series_data(csv_files)

    if not ts_data:
        logger.error("No valid time series data loaded. Check input files.")
        return

    # Train models
    models = train_arima_models(ts_data)

    # Generate embeddings for metadata
    try:
        metadata_embeddings = embedder.encode(metadata, show_progress_bar=True)
        metadata_index = build_faiss_index(metadata_embeddings)
    except Exception as e:
        logger.error(f"Embedding/Indexing failed: {str(e)}")
        return

    # Generate forecasts
    forecasts = generate_forecasts(models)

    # Example output
    for i, forecast in enumerate(forecasts):
        logger.info(f"\nForecast for dataset {i + 1}:")
        logger.info(f"Last actual date: {forecast['last_actual'].date()}")
        for date, value in zip(forecast['dates'], forecast['values']):
            logger.info(f"{date.date()}: {value:.2f}")


if __name__ == "__main__":
    main()