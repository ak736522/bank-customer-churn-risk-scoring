import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

from prep import add_features, load_and_clean_data, split_features_target


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
    ])


def train_and_evaluate(csv_path: str = "European_Bank.csv"):
    raw_df = load_and_clean_data(csv_path)
    clean_df = add_features(raw_df)
    X, y, num_cols, cat_cols = split_features_target(clean_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = build_preprocessor(num_cols, cat_cols)

    candidate_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fitted_pipes = {}
    metrics_list = []

    for name, estimator in candidate_models.items():
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "f1"])

        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        metrics_list.append({
            "Model": name,
            "5-Fold CV AUC": round(cv_res["test_roc_auc"].mean(), 4),
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds), 4),
            "Recall": round(recall_score(y_test, preds), 4),
            "F1": round(f1_score(y_test, preds), 4),
            "Test ROC-AUC": round(roc_auc_score(y_test, probs), 4),
        })

    leaderboard = pd.DataFrame(metrics_list).sort_values("Test ROC-AUC", ascending=False).reset_index(drop=True)
    top_model_name = leaderboard.loc[0, "Model"]
    top_pipe = fitted_pipes[top_model_name]

    all_probs = top_pipe.predict_proba(X)[:, 1]
    scored_df = raw_df.copy()
    scored_df["Churn_Probability"] = np.round(all_probs, 4)
    scored_df["Risk_Tier"] = pd.cut(
        scored_df["Churn_Probability"],
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    scored_df["Churn_Flag_045"] = (scored_df["Churn_Probability"] >= 0.45).astype(int)

    scored_df.to_csv("Scored_Bank_Customers.csv", index=False)
    joblib.dump(top_pipe, "churn_model_pipeline.joblib")
    return leaderboard, top_model_name


if __name__ == "__main__":
    board, best_name = train_and_evaluate()
    print(board.to_string(index=False))
    print(f"Saved best model ({best_name}) to churn_model_pipeline.joblib and Scored_Bank_Customers.csv")
