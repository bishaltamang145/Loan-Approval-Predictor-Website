"""
Trains the same Decision Tree model used in Loan_approval_model.ipynb
and saves it (plus the label encoders) to disk so the Streamlit app
can load it instantly without retraining every time.

Run this once: python train_and_save_model.py
"""

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# 1. Load data
df = pd.read_csv("loan_approval_dataset.csv")

# 2. Clean data (same as notebook)
df.columns = df.columns.str.strip()
text_columns = df.select_dtypes(include="object").columns
for col in text_columns:
    df[col] = df[col].str.strip()
df = df.drop(columns=["loan_id"])

# 3. Encode categorical columns
encoders = {}
categorical_cols = ["education", "self_employed"]
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

target_encoder = LabelEncoder()
df["loan_status"] = target_encoder.fit_transform(df["loan_status"])

# 4. Split
X = df.drop(columns=["loan_status"])
y = df["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train model (same hyperparameters as the notebook)
model = DecisionTreeClassifier(max_depth=4, criterion="gini", random_state=42)
model.fit(X_train, y_train)

# 6. Save everything the Streamlit app needs
artifact = {
    "model": model,
    "encoders": encoders,
    "target_encoder": target_encoder,
    "feature_columns": list(X.columns),  # exact column order model expects
}

with open("loan_model.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("Saved loan_model.pkl")
print("Feature columns (order matters):", list(X.columns))
