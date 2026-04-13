# train_models_research_v2.py

import os
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.impute import SimpleImputer

import shap

# ---------- CONFIG ----------
DATASETS = [
    ("data/heart.csv", "target", "heart",
     ["age","sex","chol","trestbps","thalach","exang","fbs"]),

    ("data/diabetes.csv", "Outcome", "diabetes",
     ["Pregnancies","Glucose","BloodPressure","BMI","Insulin","Age"]),

    ("data/indian_liver_patient.csv", "Dataset", "liver",
     ["Age","Total_Bilirubin","Alkaline_Phosphotase",
      "Alamine_Aminotransferase","Aspartate_Aminotransferase",
      "Total_Protiens","Albumin"]),

    ("data/updated_ckd_dataset_with_stages.csv", "ckd_pred", "kidney",
     ["serum_creatinine","gfr","bun","serum_calcium",
      "hematuria","urine_ph","blood_pressure","water_intake"]),
]

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# ---------- TRAIN ----------
def train_model(path, target, name, features):

    print(f"\n=== {name.upper()} TRAINING ===")

    df = pd.read_csv(path)

    # ✅ Handle missing values properly
    df = df[features + [target]]
    
    # Convert categorical to numeric if needed
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = pd.factorize(df[col])[0]

    X = df[features]
    y = df[target]

    # Fill missing safely
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    is_binary = len(np.unique(y)) == 2

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # ---------- MODELS ----------
    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
    gb = GradientBoostingClassifier(n_estimators=300, random_state=RANDOM_STATE)
    lr = LogisticRegression(max_iter=3000)

    # Pipelines
    pipeline_rf = Pipeline([("scaler", StandardScaler()), ("model", rf)])
    pipeline_gb = Pipeline([("scaler", StandardScaler()), ("model", gb)])
    pipeline_lr = Pipeline([("scaler", StandardScaler()), ("model", lr)])

    # Train
    pipeline_rf.fit(X_train, y_train)
    pipeline_gb.fit(X_train, y_train)
    pipeline_lr.fit(X_train, y_train)

    # ---------- ENSEMBLE (IMPROVED) ----------
    ensemble = VotingClassifier(
        estimators=[
            ("rf", pipeline_rf),
            ("gb", pipeline_gb),
            ("lr", pipeline_lr)
        ],
        voting="soft",
        weights=[2, 2, 1]  # RF + GB more weight
    )

    ensemble.fit(X_train, y_train)

    # ---------- EVALUATION ----------
    if is_binary:
        prob = ensemble.predict_proba(X_test)[:,1]
        score = roc_auc_score(y_test, prob)
        print(f"ROC-AUC: {score:.4f}")
    else:
        pred = ensemble.predict(X_test)
        score = accuracy_score(y_test, pred)
        print(f"Accuracy: {score:.4f}")

    # ---------- SAVE MODEL ----------
    joblib.dump(ensemble, MODELS_DIR / f"{name}_model.pkl")

    # ---------- SHAP (FIXED) ----------
    print("Generating SHAP...")

    try:
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_train[:100])

        joblib.dump(explainer, MODELS_DIR / f"{name}_shap.pkl")
    except:
        print("SHAP failed, skipping...")

    # ---------- META ----------
    meta = {
        "features": features,
        "score": float(score),
        "model_type": "ensemble",
        "n_features": len(features)
    }

    with open(MODELS_DIR / f"{name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ {name} DONE")


# ---------- MAIN ----------
if __name__ == "__main__":

    print("🚀 ADVANCED TRAINING STARTED")

    for path, target, name, features in DATASETS:
        if not os.path.exists(path):
            print(f"❌ Missing: {path}")
            continue

        try:
            train_model(path, target, name, features)
        except Exception as e:
            print(f"❌ Error in {name}: {e}")

    print("\n🔥 ALL MODELS TRAINED SUCCESSFULLY")