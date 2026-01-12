import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophetpip 

# -------------------------------
# Title
# -------------------------------
st.title("Crypto Time Series Forecasting")

# -------------------------------
# Load data
# -------------------------------
data = pd.read_csv("bitcoin_price_data.csv")
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# -------------------------------
# Raw data preview
# -------------------------------
st.subheader("Raw Data")
st.dataframe(data.head())

# -------------------------------
# Date range selector
# -------------------------------
st.subheader("Select Date Range")

start_date = st.date_input("Start Date", data["Date"].min())
end_date = st.date_input("End Date", data["Date"].max())

filtered_data = data[
    (data["Date"] >= pd.to_datetime(start_date)) &
    (data["Date"] <= pd.to_datetime(end_date))
]

# -------------------------------
# Historical price trend
# -------------------------------
st.subheader("Historical Price Trend")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(filtered_data["Date"], filtered_data["Close"], label="Close Price")

ax.set_xlabel("Date")
ax.set_ylabel("Close Price")
ax.set_title("Bitcoin Closing Price")
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)

# -------------------------------
# Prophet Forecast
# -------------------------------
st.subheader("Price Forecast (Prophet)")

forecast_days = st.slider("Forecast days", 7, 90, 30)

if st.button("Run Forecast"):
    prophet_df = filtered_data[["Date", "Close"]]
    prophet_df.columns = ["ds", "y"]

    model = Prophet()
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=forecast_days)
    forecast = model.predict(future)

    # Plot forecast
    fig2 = model.plot(forecast)
    st.pyplot(fig2)

    # Show forecast table
    st.subheader("Forecast Data")
    st.dataframe(
        forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(forecast_days)
    )
