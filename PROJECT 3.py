
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Predictor")

st.write(
    "Predict house prices using area, bedrooms, "
    "bathrooms and location score."
)


# ==========================================
# 2. CREATE DATASET
# ==========================================

np.random.seed(42)

number_of_houses = 500

area = np.random.randint(500, 4000, number_of_houses)
bedrooms = np.random.randint(1, 7, number_of_houses)
bathrooms = np.random.randint(1, 5, number_of_houses)
location_score = np.random.randint(1, 11, number_of_houses)

noise = np.random.normal(0, 500000, number_of_houses)

price = (
    area * 5000
    + bedrooms * 500000
    + bathrooms * 300000
    + location_score * 800000
    + noise
)

price = np.maximum(price, 500000)

df = pd.DataFrame({
    "Area": area,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "Location Score": location_score,
    "Price": price
})


# ==========================================
# 3. DISPLAY AND DOWNLOAD DATASET
# ==========================================

st.subheader("📋 House Dataset")

st.write("Total houses:", len(df))

st.dataframe(df.head(10))

csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Dataset",
    data=csv_data,
    file_name="house_data.csv",
    mime="text/csv"
)


# ==========================================
# 4. SELECT INPUTS AND OUTPUT
# ==========================================

X = df[
    ["Area", "Bedrooms", "Bathrooms", "Location Score"]
]

y = df["Price"]


# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

st.subheader("📚 Training and Testing Data")

st.write("Training samples:", len(X_train))
st.write("Testing samples:", len(X_test))


# ==========================================
# 6. MULTIPLE LINEAR REGRESSION
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric("MAE", f"₹{mae:,.0f}")

col2.metric("MSE", f"{mse:,.0f}")

col3, col4 = st.columns(2)

col3.metric("RMSE", f"₹{rmse:,.0f}")

col4.metric("R² Score", f"{r2:.3f}")


st.write("**MAE:** Average absolute prediction error.")

st.write("**MSE:** Average squared prediction error.")

st.write("**RMSE:** Square root of MSE, expressed in the original price unit.")

st.write("**R²:** Measures how much variation the model explains.")


# ==========================================
# 8. COEFFICIENTS AND INTERCEPT
# ==========================================

st.subheader("🧮 Model Coefficients")

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

st.dataframe(coefficients)

st.write("Intercept:", round(model.intercept_, 2))


# ==========================================
# 9. ACTUAL VS PREDICTED GRAPH
# ==========================================


# Graphs side by side
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Actual vs Predicted Prices")

    comparison = pd.DataFrame({
        "Actual Price": y_test.to_numpy(),
        "Predicted Price": y_pred
    })

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.scatter(y_test, y_pred)
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Prices")

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


with col2:
    st.subheader("📈 Area vs House Price")

    simple_model = LinearRegression()
    simple_model.fit(X_train[["Area"]], y_train)

    area_values = pd.DataFrame({
        "Area": np.linspace(
            X_train["Area"].min(),
            X_train["Area"].max(),
            100
        )
    })

    simple_prices = simple_model.predict(area_values)

    fig2, ax2 = plt.subplots(figsize=(5, 3))

    ax2.scatter(X_train["Area"], y_train, s=15)
    ax2.plot(area_values["Area"], simple_prices)

    ax2.set_xlabel("Area (sq. ft.)")
    ax2.set_ylabel("Price")
    ax2.set_title("Area vs House Price")

    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

# ==========================================
# 10. SIMPLE LINEAR REGRESSION
# ==========================================

st.subheader("📉 Simple Linear Regression")

simple_model = LinearRegression()

simple_model.fit(X_train[["Area"]], y_train)

area_values = np.linspace(
    X_train["Area"].min(),
    X_train["Area"].max(),
    100
).reshape(-1, 1)

simple_prices = simple_model.predict(area_values)

fig2, ax2 = plt.subplots()

ax2.scatter(X_train["Area"], y_train)

ax2.plot(area_values.ravel(), simple_prices)

ax2.set_xlabel("Area (sq. ft.)")

ax2.set_ylabel("Price")

ax2.set_title("Area vs House Price")

st.pyplot(fig2)


# ==========================================
# 11. POLYNOMIAL REGRESSION
# ==========================================

st.subheader("〰️ Polynomial Regression")

degree = st.slider(
    "Choose Polynomial Degree",
    min_value=1,
    max_value=5,
    value=2
)

polynomial_model = make_pipeline(
    PolynomialFeatures(
        degree=degree,
        include_bias=False
    ),
    LinearRegression()
)

polynomial_model.fit(X_train[["Area"]], y_train)

poly_pred = polynomial_model.predict(X_test[["Area"]])

poly_mae = mean_absolute_error(y_test, poly_pred)

st.write(
    "Polynomial Regression MAE:",
    f"₹{poly_mae:,.0f}"
)


# ==========================================
# 12. UNDERFITTING AND OVERFITTING
# ==========================================

st.subheader("🔍 Underfitting vs Overfitting")

complexity = st.slider(
    "Select Model Complexity",
    min_value=1,
    max_value=10,
    value=2
)

complex_model = make_pipeline(
    PolynomialFeatures(
        degree=complexity,
        include_bias=False
    ),
    LinearRegression()
)

complex_model.fit(X_train[["Area"]], y_train)

train_pred = complex_model.predict(X_train[["Area"]])

test_pred = complex_model.predict(X_test[["Area"]])

train_mae = mean_absolute_error(y_train, train_pred)

test_mae = mean_absolute_error(y_test, test_pred)

col1, col2 = st.columns(2)

col1.metric("Training MAE", f"₹{train_mae:,.0f}")

col2.metric("Testing MAE", f"₹{test_mae:,.0f}")

st.write(
    "High training and testing errors can indicate underfitting. "
    "A much lower training error than testing error can indicate "
    "overfitting."
)


# ==========================================
# 13. USER INPUTS
# ==========================================

st.subheader("🎯 Predict Your House Price")

area_input = st.slider(
    "House Area (sq. ft.)",
    min_value=500,
    max_value=4000,
    value=1500,
    step=100
)

bedrooms_input = st.slider(
    "Bedrooms",
    min_value=1,
    max_value=6,
    value=3
)

bathrooms_input = st.slider(
    "Bathrooms",
    min_value=1,
    max_value=4,
    value=2
)

location_input = st.slider(
    "Location Score",
    min_value=1,
    max_value=10,
    value=7
)


# ==========================================
# 14. MAKE PREDICTION
# ==========================================

if st.button("Predict House Price"):

    input_data = pd.DataFrame({
        "Area": [area_input],
        "Bedrooms": [bedrooms_input],
        "Bathrooms": [bathrooms_input],
        "Location Score": [location_input]
    })

    predicted_price = model.predict(input_data)[0]

    predicted_price = max(0, predicted_price)

    st.success(
        f"Estimated House Price: ₹{predicted_price:,.0f}"
    )

    st.caption(
        "This is a demonstration using synthetic data. "
        "It is not a real property valuation."
    )


# ==========================================
# 15. END OF APP
# ==========================================

st.write("---")

st.caption(
    "🏠 House Price Predictor | "
    "Built using Python, Pandas, Scikit-learn and Streamlit"
)