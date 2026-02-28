import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
import joblib


# ----------------------
# Load Data
# ----------------------
import os
data_path = os.path.join(os.path.dirname(__file__), "../data/synthetic_upi_fraud_dataset.csv")
df = pd.read_csv(data_path)

df = df.drop(columns=["transaction_id", "sender_id", "receiver_id"])

df = pd.get_dummies(df, columns=["transaction_type", "device_type"], drop_first=True)

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]


# ----------------------
# Train Test Split
# ----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ----------------------
# Scaling
# ----------------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ----------------------
# Handle Imbalance
# ----------------------
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_scaled, y_train
)


# ----------------------
# Train Models
# ----------------------

print("Training Logistic Regression...")
lr = LogisticRegression()
lr.fit(X_train_resampled, y_train_resampled)

print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_resampled, y_train_resampled)


# ----------------------
# Evaluation
# ----------------------

def evaluate_model(model, name):
    y_pred = model.predict(X_test_scaled)
    print(f"\n{name} Results")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:,1]))


evaluate_model(lr, "Logistic Regression")
evaluate_model(rf, "Random Forest")


# ----------------------
# Save Best Model
# ----------------------
models_dir = os.path.join(os.path.dirname(__file__), "../models")
os.makedirs(models_dir, exist_ok=True)
joblib.dump(rf, os.path.join(models_dir, "best_model.pkl"))
joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))

print("Model Saved Successfully!")