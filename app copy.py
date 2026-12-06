import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 Customer Transaction Fraud Detection")
st.subheader("AI-Based Fraud Detection Dashboard")

st.write(
    "This application analyses customer transactions "
    "and identifies suspicious activity."
)

st.success("Application setup successful!")

st.header("📊 Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload Credit Card CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write(df.shape)

    st.subheader("Transaction Statistics")

    fraud_count = (df["Class"] == 1).sum()
    normal_count = (df["Class"] == 0).sum()

    col1, col2 = st.columns(2)

    col1.metric("Normal Transactions", normal_count)
    col2.metric("Fraudulent Transactions", fraud_count)

    st.bar_chart(df["Class"].value_counts())

    st.header("🤖 Machine Learning Fraud Detection")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

if st.button("Train Fraud Detection Model"):
        st.session_state["model"] = None
        model = RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

        with st.spinner("Training model... Please wait."):

         model.fit(X_train, y_train)

         st.session_state["model"] = model

         predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        st.success("Model training completed!")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        c2.metric("Precision", f"{precision * 100:.2f}%")
        c3.metric("Fraud Recall", f"{recall * 100:.2f}%")
        c4.metric("F1 Score", f"{f1 * 100:.2f}%")

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_test, predictions)
        st.write(cm)

        st.subheader("Classification Report")

        st.text(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )
        st.header("🔎 Test a Transaction")
st.header("🔎 Test a Transaction")
if "model" in st.session_state and st.session_state["model"] is not None:

        st.write("Select a transaction to test.")

        transaction_index = st.number_input(
            "Select transaction row",
            min_value=0,
            max_value=len(X_test) - 1,
            value=0,
            step=1
        )

        if st.button("Predict Transaction"):
            sample = X_test.iloc[[int(transaction_index)]]

            result = st.session_state["model"].predict(sample)[0]

            if result == 1:
                st.error("⚠️ Potential Fraudulent Transaction")
            else:
                st.success("✅ Likely Normal Transaction")

else:
        st.warning("Please train the model first.")