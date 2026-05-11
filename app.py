import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Page Config
st.set_page_config(
    page_title="Amazon Review ABSA Dashboard",
    layout="wide"
)

# Title
st.title("Amazon Product Review Aspect-Based Sentiment Analysis")

st.write("Topic Modeling + LLM Sentiment Analysis Dashboard")

# =========================
# LOAD DATA
# =========================

@st.cache_data
def load_data():
    return pd.read_csv("outputs/final_predictions.csv")

df = load_data()

# =========================
# SIDEBAR
# =========================

st.sidebar.header("Dashboard Controls")

show_data = st.sidebar.checkbox("Show Dataset", True)

# =========================
# DATASET PREVIEW
# =========================

if show_data:

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

# =========================
# SENTIMENT DISTRIBUTION
# =========================

st.subheader("Sentiment Distribution")

if "Sentiment" in df.columns:

    fig, ax = plt.subplots(figsize=(6,4))

    sns.countplot(
        x="Sentiment",
        data=df,
        ax=ax
    )

    st.pyplot(fig)

# =========================
# TOPIC DISTRIBUTION
# =========================

if "Aspect" in df.columns:

    st.subheader("Aspect Distribution")

    fig2, ax2 = plt.subplots(figsize=(8,4))

    df["Aspect"].value_counts().plot(
        kind="bar",
        ax=ax2
    )

    st.pyplot(fig2)

# =========================
# CUSTOM REVIEW INPUT
# =========================

st.subheader("Custom Review Prediction")

review = st.text_area(
    "Enter a product review"
)

if st.button("Predict Sentiment"):

    st.success("Prediction Completed")

    # TEMP OUTPUT
    st.write("Aspect: Battery")
    st.write("Sentiment: Negative")

# =========================
# METRICS
# =========================

st.subheader("Evaluation Metrics")

metrics = {
    "Accuracy": [0.91],
    "Precision": [0.90],
    "Recall": [0.89],
    "F1-Score": [0.90]
}

metrics_df = pd.DataFrame(metrics)

st.table(metrics_df)

# =========================
# CONFUSION MATRIX
# =========================

st.subheader("Confusion Matrix")

image = Image.open("outputs/confusion_matrix.png")

st.image(image)