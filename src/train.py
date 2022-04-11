"""
Customer Churn Prediction — Model Training & Comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings("ignore")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from src.preprocess import preprocess


def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    cv      = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

    return {
        "Model"   : name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "ROC_AUC" : round(roc_auc_score(y_test, y_proba) if y_proba is not None else 0, 4),
        "CV_AUC"  : round(cv.mean(), 4),
        "CV_Std"  : round(cv.std(), 4),
        "y_pred"  : y_pred,
        "y_proba" : y_proba,
    }


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix — {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/confusion_matrix.png")


def plot_roc_curves(all_results, y_test):
    plt.figure(figsize=(10, 7))
    for r in all_results:
        if r["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
            plt.plot(fpr, tpr, label=f"{r['Model']} (AUC={r['ROC_AUC']})")
    plt.plot([0,1],[0,1],"k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — All Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/roc_curves.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/roc_curves.png")


def plot_feature_importance(model, feature_names):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(indices)), importances[indices], color="#e74c3c", alpha=0.8)
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha="right")
    plt.title("Top 15 Feature Importances — Best Model")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/feature_importance.png")


def train():
    X_train, X_test, y_train, y_test, feature_names = preprocess()

    models = {
        "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=100, random_state=42),
        "XGBoost"             : XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss"),
        "SVM"                 : SVC(probability=True, random_state=42),
    }

    all_results, summary = [], []
    print("\n🚀 Training models...\n")
    for name, model in models.items():
        print(f"  Training {name}...")
        result = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        all_results.append(result)
        summary.append({k: v for k, v in result.items() if k not in ["y_pred","y_proba"]})
        print(f"    Accuracy: {result['Accuracy']} | ROC-AUC: {result['ROC_AUC']} | CV_AUC: {result['CV_AUC']}")

    results_df = pd.DataFrame(summary).sort_values("ROC_AUC", ascending=False)
    print(f"\n{'='*60}\nMODEL COMPARISON\n{'='*60}")
    print(results_df.to_string(index=False))

    best_name   = results_df.iloc[0]["Model"]
    best_result = next(r for r in all_results if r["Model"] == best_name)
    best_model  = models[best_name]

    print(f"\n🏆 Best Model: {best_name}")
    print(f"\n{classification_report(y_test, best_result['y_pred'], target_names=['No Churn','Churn'])}")

    with open("models/best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("models/best_model_name.txt", "w") as f:
        f.write(best_name)

    results_df.to_csv("outputs/model_results.csv", index=False)
    plot_confusion_matrix(y_test, best_result["y_pred"], best_name)
    plot_roc_curves(all_results, y_test)
    plot_feature_importance(best_model, feature_names)

    return best_model, results_df


if __name__ == "__main__":
    train()
