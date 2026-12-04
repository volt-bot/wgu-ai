import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def train_and_cv(name: str, model: Pipeline, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    model.fit(X_train, y_train)
    print(f"\n {name} ")
    print(f"5-Fold CV F1 (train): {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
    return model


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

    train_and_cv("Logistic Regression (Benchmark)", lr_pipe, X_train, y_train)
    train_and_cv("Random Forest Classifier", rf_pipe, X_train, y_train)


if __name__ == "__main__":
    main()