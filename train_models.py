# train_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

os.makedirs("models", exist_ok=True)

def encode_object_columns(df):
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype('category').cat.codes
    return df

def train_and_save(dataset_path, target_col, model_name):
    print(f"🔄 Training {model_name}...")
    df = pd.read_csv(dataset_path)
    df = df.dropna()
    df = encode_object_columns(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    joblib.dump(model, f"models/{model_name}_best.pkl")
    joblib.dump(scaler, f"models/{model_name}_scaler.pkl")

    print(f"✅ Saved {model_name}_best.pkl and {model_name}_scaler.pkl  |  acc={acc:.3f}")

# ---- Main: change paths/targets if your CSV columns differ ----
train_and_save("data/heart.csv", "target", "heart")
train_and_save("data/diabetes.csv", "Outcome", "diabetes")
train_and_save("data/indian_liver_patient.csv", "Dataset", "liver")
train_and_save("data/updated_ckd_dataset_with_stages.csv", "ckd_pred", "kidney")


print("🎉 All models trained.")
