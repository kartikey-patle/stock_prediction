import streamlit as st
import datetime
import plotly.graph_objects as go
from model import load_data, prepare_data, train_model, predict_next_day

# Configure the Streamlit page
st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")

st.title("📈 Stock Price Prediction App")
st.markdown("This application predicts the next day's closing price of a stock using a **Random Forest Regression** machine learning model.")

# --- Sidebar Inputs ---
st.sidebar.header("Input Parameters")
ticker = st.sidebar.text_input("Stock Ticker Symbol", "AAPL")
# Default date range: Past 3 years up to today
start_date = st.sidebar.date_input("Start Date", datetime.date.today() - datetime.timedelta(days=365 * 3))
end_date = st.sidebar.date_input("End Date", datetime.date.today())

if st.sidebar.button("Predict"):
    with st.spinner(f"Fetching data for {ticker.upper()}..."):
        # 1. Load Data
        data = load_data(ticker, start_date, end_date)
        
        if data.empty:
            st.error("No data found for the given criteria. Please check the ticker symbol and dates.")
        else:
            st.subheader(f"Historical Price for {ticker.upper()}")
            
            # 2. Plot Historical Data using Plotly
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], mode='lines', name='Close Price', line=dict(color='#00b4d8')))
            # Adding a 50-day Moving Average trace for visual context
            data['MA50'] = data['Close'].rolling(window=50).mean()
            fig.add_trace(go.Scatter(x=data['Date'], y=data['MA50'], mode='lines', name='50-Day MA', line=dict(color='#ff9f1c', dash='dot')))
            
            fig.update_layout(
                title=f'{ticker.upper()} Closing Price History',
                xaxis_title='Date',
                yaxis_title='Price (USD)',
                template='plotly_dark',
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.spinner("Training Machine Learning model..."):
                # 3. Prepare Data
                df = prepare_data(data)
                
                if len(df) < 100:
                    st.warning("Not enough data points after calculating features (Moving Averages). Please select a wider date range (at least a year).")
                else:
                    # 4. Train Model
                    model, mae, rmse = train_model(df)
                    
                    st.sidebar.markdown("---")
                    st.sidebar.subheader("Model Evaluation Metrics")
                    st.sidebar.info(f"**Mean Absolute Error (MAE):** ${mae:.2f}\n\n**Root Mean Squared Error (RMSE):** ${rmse:.2f}")
                    st.sidebar.markdown("*(A lower error indicates better model accuracy on historical test data)*")
                    
                    # 5. Predict Next Day
                    prediction = predict_next_day(model, df)
                    
                    # Display Prediction prominently
                    st.markdown("---")
                    st.subheader("🔮 Next Day Prediction")
                    st.success(f"### The model predicts the next closing price for **{ticker.upper()}** will be: **${prediction:.2f}**")
                    
                    # Show Raw Data Expander
                    with st.expander("View Raw Data (Last 5 Days)"):
                        st.dataframe(data.tail())

else:
    st.info("👈 Enter stock parameters in the sidebar and click **Predict** to get started.")
