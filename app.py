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
    page_title="Safe Banking AI",
    page_icon="🔐",
    layout="wide"
)

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

if "model" not in st.session_state:
    st.session_state.model = None

if "metrics" not in st.session_state:
    st.session_state.metrics = None

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Styling - ORIGINAL DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #071426;
    color: white;
}
h1, h2, h3 {
    color: #60A5FA !important;
}
[data-testid="stSidebar"] {
    background-color: #10233D;
}
.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
}
.metric-card {
    background-color: #142B49;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🔐 Safe Banking AI")
st.caption("AI-powered Credit Card Fraud Detection System")

# Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Fraud Prediction",
        "Fraud Records",
        "Model Performance"
    ]
)

# Dataset
uploaded_file = st.sidebar.file_uploader(
    "Upload Credit Card CSV",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("creditcard.csv")

    if "Class" not in df.columns:
        st.error("Dataset must contain a 'Class' column.")
        st.stop()

except FileNotFoundError:
    st.error("creditcard.csv not found. Keep it in the same folder as app.py.")
    st.stop()
except Exception as e:
    st.error(f"Could not read dataset: {e}")
    st.stop()

# Data preparation
X = df.drop("Class", axis=1)
X = X.select_dtypes(include=[np.number])
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

y = df["Class"]

if y.isna().any():
    st.error("Class column contains missing labels.")
    st.stop()

try:
    y = y.astype(int)
except Exception:
    st.error("Class column must contain 0 (Normal) and 1 (Fraud).")
    st.stop()

if not set(y.unique()).issubset({0, 1}):
    st.error("Class column must contain only 0 (Normal) and 1 (Fraud).")
    st.stop()

if len(y.unique()) < 2:
    st.error("Dataset must contain both normal and fraud transactions.")
    st.stop()

if y.value_counts().min() < 2:
    st.error("Each class needs at least two records.")
    st.stop()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Dashboard
if page == "Dashboard":

    st.header("Banking Security Dashboard")

    total = len(df)
    normal = int((y == 0).sum())
    fraud = int((y == 1).sum())

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Normal Transactions", f"{normal:,}")
    c3.metric("Fraud Transactions", f"{fraud:,}")

    st.subheader("Transaction Distribution")

    chart_data = pd.DataFrame({
        "Transaction Type": ["Normal", "Fraud"],
        "Count": [normal, fraud]
    })

    st.bar_chart(chart_data.set_index("Transaction Type"))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# Fraud Prediction
elif page == "Fraud Prediction":

    st.header("Fraud Prediction")

    if st.button("Train AI Model"):

        with st.spinner("Training Random Forest model..."):

            model = RandomForestClassifier(
                n_estimators=50,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            st.session_state.model = model

            st.session_state.metrics = {
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1 Score": f1_score(
                    y_test, predictions, zero_division=0
                )
            }

        st.success("Model Trained Successfully!")

    if st.session_state.model is not None:

        st.subheader("Select Transaction")

        st.info(
            "Enter the transaction number from your uploaded dataset. "
            "Transaction numbers start from 1."
        )

        transaction_index = st.number_input(
            "Transaction Number",
            min_value=1,
            max_value=len(df),
            value=1,
            step=1
        )

        if st.button("Predict Transaction"):

            # Convert transaction number into dataset row
            row_index = int(transaction_index) - 1

            row = X.iloc[[row_index]]

            prediction = int(
                st.session_state.model.predict(row)[0]
            )

            probabilities = (
                st.session_state.model.predict_proba(row)[0]
            )

            fraud_class_index = list(
                st.session_state.model.classes_
            ).index(1)

            fraud_probability = float(
                probabilities[fraud_class_index]
            ) * 100

            actual = int(y.iloc[row_index])

            predicted_text = (
                "FRAUD" if prediction == 1 else "NORMAL"
            )

            actual_text = (
                "FRAUD" if actual == 1 else "NORMAL"
            )

            is_correct = prediction == actual

            st.divider()

            st.subheader(
                f"Transaction Number: {int(transaction_index)}"
            )

            if prediction == 1:
                st.error("🚨 FRAUD DETECTED")
            else:
                st.success("✅ NOT FRAUD - NORMAL TRANSACTION")

            st.metric(
                "Fraud Probability",
                f"{fraud_probability:.2f}%"
            )

            if fraud_probability >= 70:
                risk = "High"
            elif fraud_probability >= 30:
                risk = "Medium"
            else:
                risk = "Low"

            st.write("Risk Level:", risk)

            st.progress(
                min(max(fraud_probability / 100, 0.0), 1.0)
            )

            st.divider()

            st.subheader("Actual Answer Verification")

            col1, col2 = st.columns(2)

            col1.metric("AI Prediction", predicted_text)
            col2.metric("Actual Dataset Answer", actual_text)

            if is_correct:
                st.success(
                    "Correct Prediction! AI matched the actual answer."
                )
            else:
                st.warning(
                    "Incorrect Prediction. AI did not match the actual answer."
                )

            st.session_state.last_result = {
                "Transaction Number": int(transaction_index),
                "AI Prediction": predicted_text,
                "Actual Answer": actual_text,
                "Fraud Probability": round(fraud_probability, 2),
                "Risk Level": risk,
                "Correct Prediction": "Yes" if is_correct else "No"
            }

        if st.session_state.last_result is not None:

            if st.button("Save Transaction Result"):

                st.session_state.history.append(
                    st.session_state.last_result.copy()
                )

                st.success("Transaction result saved!")

        if st.session_state.history:

            st.subheader("Transaction History")

            history_df = pd.DataFrame(
                st.session_state.history
            )

            st.dataframe(
                history_df,
                use_container_width=True
            )

            csv = history_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download History CSV",
                csv,
                "safe_banking_history.csv",
                "text/csv"
            )

    else:
        st.info("Click 'Train AI Model' to begin.")

# NEW: FRAUD RECORDS SECTION
elif page == "Fraud Records":

    st.header("🚨 Fraud Records Database")

    st.caption(
        "All transactions marked as fraud in the uploaded dataset."
    )

    fraud_records = df.loc[y == 1].copy()

    fraud_records.insert(
        0,
        "Transaction Number",
        np.flatnonzero(y.to_numpy() == 1) + 1
    )

    c1, c2 = st.columns(2)

    c1.metric("Total Fraud Records", len(fraud_records))
    c2.metric("Normal Records", int((y == 0).sum()))

    st.divider()

    if len(fraud_records) > 0:

        st.error(
            f"🚨 {len(fraud_records)} fraud transactions found in the dataset."
        )

        st.subheader("Complete Fraud Transaction List")

        st.dataframe(
            fraud_records,
            use_container_width=True
        )

        st.download_button(
            "Download All Fraud Records",
            fraud_records.to_csv(index=False).encode("utf-8"),
            "fraud_records.csv",
            "text/csv"
        )

        st.subheader("Search Fraud Transaction Number")

        search_number = st.number_input(
            "Enter Transaction Number",
            min_value=1,
            max_value=len(df),
            value=1,
            step=1
        )

        if st.button("Check Fraud Record"):

            selected_row = int(search_number) - 1

            if int(y.iloc[selected_row]) == 1:

                st.error(
                    f"🚨 TRANSACTION {int(search_number)} IS FRAUD"
                )

                st.dataframe(
                    df.iloc[[selected_row]],
                    use_container_width=True
                )

            else:

                st.success(
                    f"Transaction {int(search_number)} is NOT marked as fraud."
                )

    else:
        st.success("No fraud records found in this dataset.")

# Model Performance
elif page == "Model Performance":

    st.header("Model Performance")

    if st.session_state.model is None:
        st.info("Go to Fraud Prediction and train the model first.")

    else:

        metrics = st.session_state.metrics

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{metrics['Accuracy']*100:.2f}%")
        c2.metric("Precision", f"{metrics['Precision']*100:.2f}%")
        c3.metric("Recall", f"{metrics['Recall']*100:.2f}%")
        c4.metric("F1 Score", f"{metrics['F1 Score']*100:.2f}%")

        predictions = st.session_state.model.predict(X_test)

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_test, predictions)

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Normal", "Actual Fraud"],
            columns=["Predicted Normal", "Predicted Fraud"]
        )

        st.dataframe(cm_df, use_container_width=True)

        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Fraud"],
            output_dict=True,
            zero_division=0
        )

        st.dataframe(
            pd.DataFrame(report).transpose(),
            use_container_width=True
        )

st.sidebar.divider()
st.sidebar.caption("Safe Banking AI | Educational Prototype")