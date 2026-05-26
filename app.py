import streamlit as st
import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import fetch_california_housing

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="KNN Regression App",
    layout="wide"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>

h1 {
    text-align: center;
    color: #2c3e50;
    font-size: 45px !important;
}

.stButton > button {
    width: 100%;
    height: 50px;
    font-size: 20px !important;
    border-radius: 10px;
}

div[data-baseweb="input"] input {
    font-size: 18px !important;
}

[data-testid="stDataFrame"] {
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Title
# =========================
st.title("KNN Regressor Using Preloaded Dataset")

st.write("""
This application uses the inbuilt Diabetes Dataset from Scikit-learn
to perform K-Nearest Neighbors Regression.
""")

# =========================
# Load Dataset
# =========================

data = fetch_california_housing()
X = data.data
y = data.target

df = pd.DataFrame(X, columns=data.feature_names)
df["target"] = y

# =========================
# Sidebar
# =========================
st.sidebar.header("Model Settings")

k_value = st.sidebar.slider(
    "Select K Value",
    min_value=1,
    max_value=20,
    value=5
)
# =========================
# Show Dataset
# =========================
if st.checkbox("Show Dataset"):

    st.subheader("Dataset Preview")

    st.dataframe(df.head(15))

# =========================
# Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Feature Scaling
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# KNN Model
# =========================
model = KNeighborsRegressor(
    n_neighbors=k_value
)

model.fit(X_train_scaled, y_train)

# =========================
# Prediction
# =========================
y_pred = model.predict(X_test_scaled)

# =========================
# Metrics
# =========================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Mean Squared Error", f"{mse:.2f}")

with col2:
    st.metric("R2 Score", f"{r2:.2f}")

# =========================
# Prediction Table
# =========================
results = pd.DataFrame({
    "Actual Value": y_test,
    "Predicted Value": y_pred
})

st.subheader("Predictions")

st.dataframe(results.head(20))

# =========================
# Footer
# =========================
st.markdown("""
---
### Built with Streamlit & Scikit-learn
""")