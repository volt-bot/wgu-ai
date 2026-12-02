import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent / "resources" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

SEED = 42
DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]


def load_and_prepare(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    y = (df["Attrition"].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=["Attrition"])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, numeric_cols),
            ("cat", cat_transformer, categorical_cols),
        ]
    )
    return X, y, preprocessor


def evaluate_model(name: str, model: Pipeline, X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print(f"\n=== {name} ===")
    print(f"5-Fold CV F1 (train): {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
    print(f"Accuracy:  {accuracy_score(y_test, preds):.4f}")
    print(f"Precision: {precision_score(y_test, preds, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, preds, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, preds, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, probs):.4f}")
    print("Confusion Matrix [TN FP; FN TP]:")
    print(confusion_matrix(y_test, preds))
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["No", "Yes"], zero_division=0))
    return probs


def main():
    parser = argparse.ArgumentParser(description="Employee Attrition Classifier")
    parser.add_argument(
        "--csv",
        default=str(CSV_PATH),
        help="Path to CSV",
    )
    args = parser.parse_args()

    X, y, preprocessor = load_and_prepare(args.csv)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    lr_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )

    rf_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=SEED,
                ),
            ),
        ]
    )

    evaluate_model("Logistic Regression (Benchmark)", lr_pipe, X_train, y_train, X_test, y_test)
    rf_probs = evaluate_model("Random Forest Classifier", rf_pipe, X_train, y_train, X_test, y_test)

    # top 15 feature importances from random forest
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    top_idx = np.argsort(importances)[::-1][:15]

    print("\n     Top 15 Attrition Drivers (Random Forest)")
    for rank, idx in enumerate(top_idx, start=1):
        print(f"{rank:2d}. {feature_names[idx]}: {importances[idx]:.4f}")

    # sample calibrated risk scores for first 10 test employees
    print("\n=== Sample Test Risk Scores (First 10 Records) ===")
    for i in range(min(10, len(rf_probs))):
        actual = "Yes" if y_test.iloc[i] == 1 else "No"
        pred = "Yes" if rf_probs[i] >= 0.5 else "No"
        print(f"Row {i:2d} | Risk Prob: {rf_probs[i]:.3f} | Pred: {pred:3s} | Actual: {actual:3s}")


if __name__ == "__main__":
    main()