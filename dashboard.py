import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Load dataset
df = pd.read_csv("Engineered_UAC_Data.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Load model
model = joblib.load("RandomForest_UAC.pkl")

st.set_page_config(page_title="UAC Forecast Dashboard", layout="wide")

st.title("📊 UAC Care Forecast Dashboard")

# Sidebar
st.sidebar.header("Forecast Settings")
forecast_days = st.sidebar.slider("Forecast Horizon (Days)", 7, 30, 30)

# KPIs
col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Latest HHS Care", int(df["Children_HHS_Care"].iloc[-1]))
col3.metric("Average HHS Care", round(df["Children_HHS_Care"].mean(), 2))

# Historical Trend
st.subheader("Historical HHS Care Trend")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df["Date"], df["Children_HHS_Care"], color="blue")
ax.set_xlabel("Date")
ax.set_ylabel("Children in HHS Care")
st.pyplot(fig)

# Feature Importance
st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": [
        "Children_Apprehended",
        "Children_CBP_Custody",
        "Children_Transferred",
        "Children_Discharged",
        "Lag_1",
        "Lag_7",
        "Lag_14",
        "RollingMean7",
        "RollingMean14",
        "RollingStd7",
        "RollingStd14",
        "NetPressure",
        "DayOfWeek",
        "Month",
        "Quarter",
        "Year",
        "Weekend"
    ],
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

st.bar_chart(importance.set_index("Feature"))

st.subheader("Dataset Preview")
st.dataframe(df.tail(10))

st.success("Dashboard Loaded Successfully!")
st.pyplot(fig)
# Future Forecast
st.subheader("📈 Future 30-Day Forecast")

forecast = pd.read_csv("Future_30_Day_Forecast.csv")
forecast["Date"] = pd.to_datetime(forecast["Date"])

fig2, ax2 = plt.subplots(figsize=(12,5))

ax2.plot(
    forecast["Date"],
    forecast["Forecast"],
    marker="o",
    color="red",
    linewidth=2
)

ax2.set_xlabel("Date")
ax2.set_ylabel("Forecast HHS Care")
ax2.set_title("30-Day Forecast")

st.pyplot(fig2)

st.subheader("📋 Future Forecast Data")

st.dataframe(forecast)
st.download_button(
    label="📥 Download Forecast",
    data=forecast.to_csv(index=False),
    file_name="Future_30_Day_Forecast.csv",
    mime="text/csv"
)
col4, col5, col6 = st.columns(3)

col4.metric("Maximum HHS Care", int(df["Children_HHS_Care"].max()))
col5.metric("Minimum HHS Care", int(df["Children_HHS_Care"].min()))
col6.metric("Average Daily Discharge",
            round(df["Children_Discharged"].mean(),2))
st.subheader("📊 Dataset Statistics")

st.write(df.describe())

st.markdown("---")

st.header("About this Project")

st.write("""
### UAC Forecasting Dashboard

This dashboard predicts future demand for **Children in HHS Care**
using **Random Forest Regression**.

### Features

✔ Historical Trend

✔ Future 30-Day Forecast

✔ Feature Importance

✔ Dataset Preview

✔ Forecast Download

Developed for the UAC Forecasting Internship Project.
""")
st.sidebar.header("Forecast Settings")
# Date Filter
start_date = st.sidebar.date_input(
    "Start Date",
    value=df["Date"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    value=df["Date"].max().date()
)

df = df[
    (df["Date"] >= pd.to_datetime(start_date)) &
    (df["Date"] <= pd.to_datetime(end_date))
]

ax.plot(df["Date"], df["Children_HHS_Care"], color="blue")
ax.plot(
    df["Date"],
    df["Children_HHS_Care"],
    color="blue",
    linewidth=2
)
st.subheader("📊 Summary")

st.write(f"Records Displayed: {len(df)}")

st.write(f"Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}")
st.markdown("---")

st.caption(
    "Developed using Python, Streamlit, Pandas, Matplotlib and Random Forest Regression."
)

