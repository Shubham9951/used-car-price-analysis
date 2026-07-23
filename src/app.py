import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# PAGE CONFIG
st.set_page_config(page_title="Used Car Price Dashboard", layout="wide")

# LOAD DATA
@st.cache_data
def load_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(BASE_DIR, "..", "data", "car_data.csv")

    df = pd.read_csv(file_path)

    # Remove unwanted index column
    if df.columns[0].startswith('Unnamed'):
        df = df.iloc[:, 1:]

    return df

# DATA CLEANING + FEATURE ENGINEERING
df = load_data()
df.drop_duplicates(inplace=True)

# TITLE
st.title("🚗 Used Car Price Analysis Dashboard")

# SIDEBAR FILTERS
st.sidebar.header("🔍 Filter Options")

# Filter by Age
age = st.sidebar.slider(
    "Select Maximum Vehicle Age",
    int(df['vehicle_age'].min()),
    int(df['vehicle_age'].max()),
    int(df['vehicle_age'].max())
)

fuel = st.sidebar.multiselect(
    "Fuel Type",
    options=df['fuel_type'].unique(),
    default=df['fuel_type'].unique()
)

transmission = st.sidebar.multiselect(
    "Transmission",
    options=df['transmission_type'].unique(),
    default=df['transmission_type'].unique()
)

seller = st.sidebar.multiselect(
    "Seller Type",
    options=df['seller_type'].unique(),
    default=df['seller_type'].unique()
)

# APPLY FILTERS
filtered_df = df[
    (df['vehicle_age'] <= age) &
    (df['fuel_type'].isin(fuel)) &
    (df['transmission_type'].isin(transmission)) &
    (df['seller_type'].isin(seller))
]

# SHOW DATA
st.subheader("📊 Filtered Data")
st.dataframe(filtered_df)

# METRICS
st.subheader("📈 Key Metrics")

col1, col2, col3 = st.columns(3)

if len(filtered_df) > 0:
    col1.metric("💰 Avg Price", f"₹ {int(filtered_df['selling_price'].mean())}")
    col2.metric("🚗 Total Cars", len(filtered_df))
    col3.metric("📅 Avg Age", round(filtered_df['vehicle_age'].mean(), 1))
else:
    st.warning("No data available")

# VISUALIZATIONS
st.subheader("📊 Analysis")

col_a, col_b = st.columns(2)

with col_a:
    # 1. Mileage vs Price
    fig1, ax1 = plt.subplots()
    sns.scatterplot(x='km_driven', y='selling_price', data=filtered_df, ax=ax1)
    ax1.set_title("Mileage vs Price")
    st.pyplot(fig1)

    # 2. Fuel Type Impact
    fig2, ax2 = plt.subplots()
    sns.boxplot(x='fuel_type', y='selling_price', data=filtered_df, ax=ax2)
    ax2.set_title("Fuel Type vs Price")
    st.pyplot(fig2)

with col_b:
    # 3. Transmission Impact
    fig3, ax3 = plt.subplots()
    sns.boxplot(x='transmission_type', y='selling_price', data=filtered_df, ax=ax3)
    ax3.set_title("Transmission vs Price")
    st.pyplot(fig3)

    # 4. Seller Type Impact
    fig4, ax4 = plt.subplots()
    sns.barplot(x='seller_type', y='selling_price', data=filtered_df, ax=ax4)
    ax4.set_title("Seller Type vs Price")
    st.pyplot(fig4)

# 5. Brand Analysis (Top 10)
st.subheader("🏷️ Top Brands Analysis")

if len(filtered_df) > 0:
    top_brands = filtered_df['brand'].value_counts().head(10).index
    brand_df = filtered_df[filtered_df['brand'].isin(top_brands)]

    fig5, ax5 = plt.subplots(figsize=(10, 5))
    sns.barplot(x='brand', y='selling_price', data=brand_df, ax=ax5)
    ax5.set_title("Top Brands vs Price")
    ax5.tick_params(axis='x', rotation=45)
    st.pyplot(fig5)

# PRICE PREDICTION
st.subheader("🤖 Predict Car Price")

# Simple preprocessing for prediction
features = ['vehicle_age', 'km_driven', 'fuel_type', 'transmission_type', 'seller_type']
target = 'selling_price'

# Prepare model data
df_model = df[features + [target]].copy()
df_model = pd.get_dummies(df_model, columns=['fuel_type', 'transmission_type', 'seller_type'], drop_first=True)

X = df_model.drop(target, axis=1)
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# User input for prediction
col_p1, col_p2 = st.columns(2)
with col_p1:
    input_age = st.number_input("Vehicle Age", 0, 30, 5)
    input_km = st.number_input("KM Driven", 0, 500000, 50000)
with col_p2:
    input_fuel = st.selectbox("Fuel", df['fuel_type'].unique())
    input_trans = st.selectbox("Transmission", df['transmission_type'].unique())
    input_seller = st.selectbox("Seller Type", df['seller_type'].unique())

# Create input dataframe for prediction
input_dict = {
    'vehicle_age': input_age,
    'km_driven': input_km,
    'fuel_type': input_fuel,
    'transmission_type': input_trans,
    'seller_type': input_seller
}

input_df = pd.DataFrame([input_dict])
input_df = pd.get_dummies(input_df, columns=['fuel_type', 'transmission_type', 'seller_type'])

# Reindex to match training columns
input_df = input_df.reindex(columns=X.columns, fill_value=0)

# Prediction
if st.button("Predict Price"):
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Price: ₹ {int(max(0, prediction))}")