import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------
# Helper function to load dataset
# ---------------------------
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, encoding="latin-1")

    # Look for dataset inside data/ folder
    data_path = os.path.join(os.path.dirname(__file__), "data", "Zomato-data.csv")
    if os.path.exists(data_path):
        return pd.read_csv(data_path, encoding="latin-1")

    # If no dataset found, return sample
    st.warning("No dataset found. Using sample data.")
    return pd.DataFrame({
        "Restaurant": ["A", "B", "C", "D"],
        "Rating": [4.2, 3.5, 4.8, 2.9],
        "Cost": [500, 300, 800, 200]
    })

# ---------------------------
# Streamlit App
# ---------------------------
st.set_page_config(page_title="Zomato Clustering App", layout="wide")
st.title("🍴 Zomato Restaurant Clustering & Recommendation")

# File uploader
uploaded_file = st.file_uploader("Upload Zomato CSV", type=["csv"])
df = load_data(uploaded_file)

st.subheader("📊 Dataset Preview")
st.write(df.head())

# ---------------------------
# Data Cleaning (basic)
# ---------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) < 2:
    st.error("Dataset must have at least two numeric columns (e.g., Rating, Cost).")
    st.stop()

# Fill missing values
df = df.fillna(df.mean(numeric_only=True))

# ---------------------------
# Clustering
# ---------------------------
st.subheader("🔍 Clustering Restaurants")

x = df[numeric_cols].values
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

k = st.slider("Select number of clusters (K)", 2, 10, 3)
kmeans = KMeans(n_clusters=k, random_state=42)
df["Cluster"] = kmeans.fit_predict(x_scaled)

st.write(df.head())

# ---------------------------
# Visualization
# ---------------------------
st.subheader("📈 Cluster Visualization")

fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(
    x=df[numeric_cols[0]],
    y=df[numeric_cols[1]],
    hue=df["Cluster"],
    palette="Set2",
    ax=ax
)
plt.title("Restaurant Clusters")
st.pyplot(fig)

# ---------------------------
# Recommendation
# ---------------------------
st.subheader("⭐ Restaurant Recommendations")

if "Restaurant" in df.columns:
    selected = st.selectbox("Choose a restaurant", df["Restaurant"].unique())
    cluster_id = df.loc[df["Restaurant"] == selected, "Cluster"].values[0]
    recommendations = df[df["Cluster"] == cluster_id]["Restaurant"].tolist()

    st.write(f"✅ Restaurants similar to **{selected}**:")
    st.write(recommendations)
else:
    st.info("No 'Restaurant' column found in dataset to give recommendations.")
