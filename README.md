# UAC Care Forecast Dashboard

## Project Overview

The UAC Care Forecast Dashboard predicts the future number of Unaccompanied Alien Children (UAC) in HHS Care using Machine Learning.

The project analyzes historical UAC data, performs feature engineering, trains forecasting models, and provides a Streamlit dashboard for visualization and future prediction.

---

## Features

- Historical HHS Care Trend
- Future 30-Day Forecast
- Feature Importance
- Dataset Statistics
- Interactive Dashboard
- Forecast Download
- Random Forest Regression
- Gradient Boosting Comparison
- ARIMA Time Series Forecast

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib
- Statsmodels

---

## Project Structure

```
project/
│
├── dashboard.py
├── Engineered_UAC_Data.csv
├── Future_30_Day_Forecast.csv
├── RandomForest_UAC.pkl
├── requirements.txt
└── README.md
```

---

## Dataset

The dataset contains

- Date
- Children Apprehended
- Children in CBP Custody
- Children Transferred
- Children in HHS Care
- Children Discharged

---

## Machine Learning Models

- Random Forest Regression
- Gradient Boosting Regression
- ARIMA Time Series Forecasting

---

## Dashboard Features

- KPI Cards
- Historical Trend
- Feature Importance
- Dataset Preview
- Future Forecast
- Download Forecast
- Dataset Statistics

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/UAC-Forecast.git
```

Install libraries

```bash
pip install -r requirements.txt
```

Run the dashboard

```bash
streamlit run dashboard.py
```

---

## Results

Random Forest Regression successfully predicts future HHS Care demand with high accuracy.

The dashboard provides an interactive interface for visualization and forecasting.

---

## Author

Padmavathi

Robotics and Artificial Intelligence

Amrita Vishwa Vidyapeetham