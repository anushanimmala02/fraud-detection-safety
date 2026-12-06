import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("Loading dataset...")

df = pd.read_csv("creditcard.csv")

if "Class" not in df.columns:
    raise ValueError("Dataset must contain a Class column.")

X = df.drop("Class", axis=1)
X = X.select_dtypes(include=[np.number])
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

y = df["Class"].astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Class must contain only 0 and 1.")

print("Preparing training and testing data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nMODEL PERFORMANCE")

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions, zero_division=0))
print("Recall:", recall_score(y_test, predictions, zero_division=0))
print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

model_data = {
    "model": model,
    "features": list(X.columns)
}

joblib.dump(model_data, "model.pkl")

print("\nModel successfully saved as model.pkl")