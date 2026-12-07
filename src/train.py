import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
)
from xgboost import XGBClassifier

# 1. Load data
df = pd.read_csv("data/projects.csv")
print("Rows:", len(df), "| Delay rate:", round(df["delayed"].mean(), 3))
print("Missing values:", int(df.isna().sum().sum()))

# 2. Prepare features
y = df["delayed"]
X = df.drop(columns=["project_id", "state", "latitude", "longitude", "delayed"])
X = pd.get_dummies(X, columns=["project_type", "district"]).astype(float)

# Time-style split: train on oldest 80%, test on newest 20%
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
id_train, id_test = df["project_id"].iloc[:split], df["project_id"].iloc[split:]

# 4. Baseline: logistic regression
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train)
lr_proba = logreg.predict_proba(X_test)[:, 1]

# 5. XGBoost
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
)
xgb.fit(X_train, y_train)
xgb_proba = xgb.predict_proba(X_test)[:, 1]

# 6. Compare models
def report(name, proba):
    pred = (proba >= 0.5).astype(int)
    print(f"\n=== {name} ===")
    print("AUC-ROC:", round(roc_auc_score(y_test, proba), 3))
    print("PR-AUC :", round(average_precision_score(y_test, proba), 3))
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, digits=3))

report("Logistic Regression", lr_proba)
report("XGBoost", xgb_proba)

# 7. Convert probability to risk score and category
out = pd.DataFrame({
    "project_id": id_test.values,
    "delay_probability": xgb_proba.round(3),
    "risk_score": (xgb_proba * 100).round(1),
    "actual_delayed": y_test.values,
})
out["risk_category"] = pd.cut(
    out["risk_score"], bins=[-0.1, 25, 50, 75, 100],
    labels=["Low", "Medium", "High", "Critical"],
)
print("\nRisk category counts:")
print(out["risk_category"].value_counts())
print(out.sort_values("risk_score", ascending=False).head(10))

# 8. Top features
imp = pd.Series(xgb.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features:")
print(imp.head(10))

# 9. Save model and outputs
Path("models").mkdir(exist_ok=True)
joblib.dump(xgb, "models/xgb_model.pkl")
joblib.dump(list(X.columns), "models/feature_columns.pkl")
out.to_csv("data/predictions.csv", index=False)
print("\nSaved models/xgb_model.pkl and data/predictions.csv")