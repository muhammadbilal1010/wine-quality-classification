"""Wine Classification."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
from xgboost import XGBClassifier

def compare_models(X, y, target_names=None):
    """Train/test split (stratified), scale where needed, compare classifiers."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), X_train_s, X_test_s),
        "Random Forest": (RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1), X_train, X_test),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05,
                    max_depth=4, subsample=0.9, colsample_bytree=0.9,
                    random_state=42, eval_metric="logloss"), X_train, X_test),
        "MLP Neural Network": (MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=1000,
            random_state=42), X_train_s, X_test_s),
    }
    rows, predictions = [], {}
    for name, (model, Xtr, Xte) in models.items():
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        predictions[name] = pred
        rows.append({"Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (weighted)": precision_score(y_test, pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y_test, pred, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0)})
    results = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    print(results.to_markdown(index=False, floatfmt=".4f"))
    best = results.iloc[0]["Model"]
    print(f"\nBest model by accuracy: {best}")
    print("\nClassification report (best model):")
    print(classification_report(y_test, predictions[best], target_names=target_names, zero_division=0))
    print("Confusion matrix (best model):")
    print(confusion_matrix(y_test, predictions[best]))
    return results

if __name__ == "__main__":
    from sklearn.datasets import load_wine
    data = load_wine(as_frame=True)
    print(f"Dataset shape: {data.data.shape}")
    compare_models(data.data, data.target, target_names=list(data.target_names))
