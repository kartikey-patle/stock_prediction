# 📈 Stock Price Prediction System

This project is a complete Python course project demonstrating how to build a Machine Learning application from scratch. It fetches real-world financial data, trains a Random Forest predictive model, and presents the results in a beautiful, interactive web interface.

## 🌟 Key Features
*   **Live Data Fetching:** Uses `yfinance` to download the latest stock data directly from Yahoo Finance.
*   **Feature Engineering:** Calculates statistical features automatically (e.g., 10-day & 50-day Moving Averages, Daily Returns, and Volatility).
*   **Machine Learning:** Utilizes Scikit-Learn's `RandomForestRegressor` to predict the closing stock price for the next trading day.
*   **Interactive UI:** Built entirely in Python using `Streamlit`.
*   **Data Visualization:** Interactive financial charts powered by `Plotly`.

## 🚀 Setup Instructions

Follow these steps to run the application on your own machine.

### 1. Requirements
Ensure you have Python 3.8+ installed on your system.

### 2. Install Dependencies
Open your terminal/command prompt, navigate to the `stock_predictor` folder, and run:

```bash
pip install -r requirements.txt
```

*(Note: It is considered best practice to do this inside a Python virtual environment, but it is not strictly required).*

### 3. Run the App
Start the Streamlit development server by running:

```bash
streamlit run app.py
```

### 4. Use the Dashboard
*   Your default web browser should open automatically (usually to `http://localhost:8501`).
*   In the **left sidebar**, type in a stock ticker symbol (e.g., `NVDA`, `MSFT`, `TSLA`, `AAPL`).
*   Adjust the date range if you wish.
*   Click the **Predict** button and watch the model train in real-time!

## 🧠 How it Works

1.  **Data Loading:** The app requests the requested ticker's daily Open, High, Low, Close, and Volume data from Yahoo Finance.
2.  **Preparation (`model.py`):** It computes moving averages and volatility for recent days. We set the ML "target" as the *following day's* closing price.
3.  **Training:** The data is split chronologically. The first 80% trains the Random Forest, and the most recent 20% evaluates its error metrics (MAE and RMSE).
4.  **Prediction:** The model looks at the features from the *very last available day* to predict what the price will be on the *next* trading day.
