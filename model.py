import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_data(ticker, start_date, end_date):
    """Fetches historical stock data from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    data = stock.history(start=start_date, end=end_date)
    # yfinance sometimes returns a multi-index or timezone aware df, resetting makes it easier to work with
    data.reset_index(inplace=True)
    
    # Ensure Date column is a tz-naive datetime for consistency in plotly
    if 'Date' in data.columns and pd.api.types.is_datetime64_any_dtype(data['Date']):
        data['Date'] = data['Date'].dt.tz_localize(None)
    
    return data

def prepare_data(data):
    """Creates features (Moving Averages, Volatility) for the Machine Learning model."""
    df = data.copy()
    
    # Feature Engineering
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Daily_Return'].rolling(window=10).std()
    
    # Target variable: We want to predict the *next day's* closing price
    df['Target'] = df['Close'].shift(-1)
    
    # Drop rows with NaN values created by rolling windows and shifting
    df = df.dropna()
    
    return df

def train_model(df):
    """Trains a Random Forest Regressor model and evaluates it."""
    features = ['Open', 'High', 'Low', 'Volume', 'MA10', 'MA50', 'Daily_Return', 'Volatility']
    X = df[features]
    y = df['Target']
    
    # Time series split: do not shuffle so we test on the most recent data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluation
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    return model, mae, rmse

def predict_next_day(model, prepared_df):
    """Uses the latest available data to predict the next day's price."""
    features = ['Open', 'High', 'Low', 'Volume', 'MA10', 'MA50', 'Daily_Return', 'Volatility']
    # Extract the very last row of data
    X_latest = prepared_df[features].tail(1)
    
    prediction = model.predict(X_latest)
    return prediction[0]
