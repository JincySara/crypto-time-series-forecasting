import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Crypto Time Series Forecasting")
data = pd.read_csv("bitcoin_price_data.csv")
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")
st.subheader("Raw Data")
st.dataframe(data.head())


st.subheader("Select Date Range")

start_date = st.date_input("Start Date", data["Date"].min())
end_date = st.date_input("End Date", data["Date"].max())


filtered_data = data[
    (data["Date"] >= pd.to_datetime(start_date)) &
    (data["Date"] <= pd.to_datetime(end_date))
]


st.subheader("Price Trend")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(filtered_data["Date"], filtered_data["Close"], linewidth=2)

ax.set_xlabel("Date")
ax.set_ylabel("Close Price")
ax.set_title("Bitcoin Closing Price Trend")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
