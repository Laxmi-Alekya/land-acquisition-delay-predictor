import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load data and model
df = pd.read_csv("data/projects.csv")
model = joblib.load("models/xgb_model.pkl")
cols = joblib.load("models/feature_columns.pkl")

# 2. Rebuild features exactly as in train.py
X = df.drop(columns=["project_id", "state", "latitude", "longitude", "delayed"])
X = pd.get_dummies(X, columns=["project_type", "district"]).astype(float)
X = X.reindex(columns=cols, fill_value=0)

# 3. Predictions for every project
proba = model.predict_proba(X)[:, 1]

# 4. SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# 5. Global importance plots
Path("outputs").mkdir(exist_ok=True)
shap.summary_plot(shap_values, X, show=False, max_display=15)
plt.tight_layout()
plt.savefig("outputs/shap_summary.png", dpi=150)
plt.close()

shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=15)
plt.tight_layout()
plt.savefig("outputs/shap_bar.png", dpi=150)
plt.close()

# 6. Top 5 risk-increasing drivers per project
def readable(name):
    return name.replace("_", " ").replace("project type ", "type: ").replace("district ", "district: ")

rows = []
for i in range(len(X)):
    order = np.argsort(-shap_values[i])[:5]   # biggest push towards delay
    drivers = [
        f"{readable(cols[j])} = {X.iloc[i, j]:g} (+{shap_values[i][j]:.2f})"
        for j in order if shap_values[i][j] > 0
    ]
    rows.append({
        "project_id": df.loc[i, "project_id"],
        "district": df.loc[i, "district"],
        "delay_probability": round(float(proba[i]), 3),
        "risk_score": round(float(proba[i]) * 100, 1),
        "top_drivers": " | ".join(drivers),
    })

out = pd.DataFrame(rows)
out["risk_category"] = pd.cut(
    out["risk_score"], bins=[-0.1, 25, 50, 75, 100],
    labels=["Low", "Medium", "High", "Critical"],
)
out.to_csv("data/explanations.csv", index=False)

print("Saved data/explanations.csv and outputs/shap_*.png")
top = out.sort_values("risk_score", ascending=False).head(3)
for _, r in top.iterrows():
    print(f"\n{r['project_id']} ({r['district']}) risk {r['risk_score']} [{r['risk_category']}]")
    for d in r["top_drivers"].split(" | "):
        print("  -", d)