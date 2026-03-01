import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

st.set_page_config(page_title="Data Analysis App", layout="wide")

st.title("📊 Data Analysis & Forecasting App")

# ===============================
# Upload File
# ===============================
uploaded_file = st.file_uploader("Upload file Excel", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    
    st.subheader("📄 Preview Data")
    st.dataframe(df)

    # ===============================
    # Select Columns
    # ===============================
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_columns) >= 2:
        x_column = st.selectbox("Pilih kolom X", numeric_columns)
        y_column = st.selectbox("Pilih kolom Y", numeric_columns)

        # ===============================
        # Visualization
        # ===============================
        st.subheader("📈 Visualization")

        fig, ax = plt.subplots()
        ax.scatter(df[x_column], df[y_column])
        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)
        ax.set_title("Scatter Plot")

        st.pyplot(fig)

        # ===============================
        # Linear Regression
        # ===============================
        st.subheader("🤖 Linear Regression (scikit-learn)")

        X = df[[x_column]]
        y = df[y_column]

        model = LinearRegression()
        model.fit(X, y)

        y_pred = model.predict(X)

        st.write("Intercept:", model.intercept_)
        st.write("Coefficient:", model.coef_[0])

        fig2, ax2 = plt.subplots()
        ax2.scatter(X, y)
        ax2.plot(X, y_pred)
        ax2.set_title("Regression Line")

        st.pyplot(fig2)

        # ===============================
        # Forecasting (statsmodels)
        # ===============================
        st.subheader("📊 Forecasting (Time Series)")

        periods = st.slider("Forecast periods", 1, 12, 3)

        ts_model = sm.tsa.ARIMA(y, order=(1,1,1))
        ts_result = ts_model.fit()

        forecast = ts_result.forecast(steps=periods)

        st.write("Forecast Result:")
        st.write(forecast)

    else:
        st.warning("Data harus memiliki minimal 2 kolom numerik.")