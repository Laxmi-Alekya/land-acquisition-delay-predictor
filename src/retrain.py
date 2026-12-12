import sys
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

DATA = "data/projects.csv"
MODEL = "models/xgb_model.pkl"
COLS = "models/feature_columns.pkl"
LOG = "models/retrain_log.csv"
VERSIONS = Path("models/versions")


def add_new_rows(n):
    """Demo helper: simulate n newly reported projects and append them to the data."""
    import data_gen
    data_gen.rng = np.random.default_rng(int(datetime.now().timestamp()) % 100000)
    new = data_gen.generate(n)
    old = pd.read_csv(DATA)
    new["project_id"] = [f"LA-{len(old) + i + 1:04d}" for i in range(n)]
    pd.concat([old, new], ignore_index=True).to_csv(DATA, index=False)
    print(f"Added {n} new projects. Total now: {len(old) + n}")


def build_features(df):
    X = df.drop(columns=["project_id", "state", "latitude", "longitude", "delayed"])
    return pd.get_dummies(X, columns=["project_type", "district"]).astype(float)


def evaluate(model, X, y):
    p = model.predict_proba(X)[:, 1]
    return roc_auc_score(y, p), average_precision_score(y, p)


def retrain():
    df = pd.read_csv(DATA)
    X, y = build_features(df), df["delayed"]

    # Time-style split: newest 20% of rows are the test set (never used for training)
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Challenger: new model trained on all current data
    challenger = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    )
    challenger.fit(X_train, y_train)
    new_auc, new_pr = evaluate(challenger, X_test, y_test)

    # Champion: the model currently in use
    if Path(MODEL).exists():
        champion = joblib.load(MODEL)
        champ_cols = joblib.load(COLS)
        old_auc, old_pr = evaluate(champion, X_test.reindex(columns=champ_cols, fill_value=0), y_test)
    else:
        old_auc, old_pr = 0.0, 0.0

    promote = new_auc >= old_auc

    # Always keep a versioned copy of the challenger
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    VERSIONS.mkdir(parents=True, exist_ok=True)
    joblib.dump(challenger, VERSIONS / f"xgb_{version}.pkl")
    joblib.dump(list(X.columns), VERSIONS / f"cols_{version}.pkl")

    if promote:
        Path(MODEL).parent.mkdir(exist_ok=True)
        shutil.copy(VERSIONS / f"xgb_{version}.pkl", MODEL)
        shutil.copy(VERSIONS / f"cols_{version}.pkl", COLS)

    # Log the run
    row = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "version": version,
        "rows": len(df),
        "champion_auc": round(old_auc, 4),
        "challenger_auc": round(new_auc, 4),
        "promoted": promote,
    }])
    row.to_csv(LOG, mode="a", header=not Path(LOG).exists(), index=False)

    print(f"Rows used        : {len(df)}")
    print(f"Champion AUC     : {old_auc:.4f}  (PR-AUC {old_pr:.4f})")
    print(f"Challenger AUC   : {new_auc:.4f}  (PR-AUC {new_pr:.4f})")
    if promote:
        print(f"RESULT: challenger promoted. New live model is version {version}.")
        print("Next: run  python src/explain.py  and restart the API.")
    else:
        print("RESULT: challenger NOT promoted. The current model stays live.")
    return promote


if __name__ == "__main__":
    if "--add-new" in sys.argv:
        n = int(sys.argv[sys.argv.index("--add-new") + 1])
        add_new_rows(n)
    retrain()