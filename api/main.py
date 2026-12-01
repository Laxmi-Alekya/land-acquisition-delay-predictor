import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Land Acquisition Delay Predictor")

model = joblib.load("models/xgb_model.pkl")
cols = joblib.load("models/feature_columns.pkl")
explainer = shap.TreeExplainer(model)


class Project(BaseModel):
    project_type: str = "Highway"
    district: str = "Rangareddy"
    land_area_ha: float = 50
    affected_families: int = 150
    days_since_notification: int = 300
    approvals_pending: int = 2
    approval_delay_days: int = 30
    compensation_disbursed_pct: float = 50
    avg_payment_delay_days: int = 40
    court_cases: int = 1
    possession_pct: float = 50
    rr_completion_pct: float = 40
    objections_count: int = 10
    dept_response_days: int = 12
    district_past_delay_rate: float = 0.4


# Simple rule-based recommendations, keyed by feature name
RECOMMENDATIONS = {
    "court_cases": "Escalate legal disputes to the government pleader and request fast-track hearings.",
    "approvals_pending": "Convene an inter-departmental meeting and set deadlines for pending approvals.",
    "approval_delay_days": "Escalate delayed approvals to the District Collector.",
    "compensation_disbursed_pct": "Release pending compensation funds and prioritise payments.",
    "avg_payment_delay_days": "Streamline the payment process and clear the pending payment queue.",
    "rr_completion_pct": "Accelerate rehabilitation and resettlement work and assign a dedicated officer.",
    "possession_pct": "Take possession in cleared parcels first and resolve blocked parcels separately.",
    "objections_count": "Hold public hearings and resolve objections in batches.",
    "dept_response_days": "Set response-time targets for departments and track them weekly.",
    "days_since_notification": "Review the project timeline and fix milestone dates for the remaining stages.",
    "district_past_delay_rate": "Assign extra monitoring for this district based on its delay history.",
    "land_area_ha": "Split acquisition into phases to reduce complexity.",
    "affected_families": "Set up a local help desk to speed up family-level documentation.",
}


def category(score):
    if score < 25:
        return "Low"
    if score < 50:
        return "Medium"
    if score < 75:
        return "High"
    return "Critical"


@app.get("/")
def home():
    return {"message": "API is running. Open /docs to test it."}


@app.post("/predict")
def predict(p: Project):
    X = pd.DataFrame([p.model_dump()])
    X = pd.get_dummies(X, columns=["project_type", "district"]).astype(float)
    X = X.reindex(columns=cols, fill_value=0)

    proba = float(model.predict_proba(X)[0, 1])
    score = round(proba * 100, 1)

    sv = explainer.shap_values(X)[0]
    order = np.argsort(-sv)[:5]

    drivers, recs = [], []
    for j in order:
        if sv[j] <= 0:
            continue
        name = cols[j]
        drivers.append({
            "feature": name,
            "value": float(X.iloc[0, j]),
            "impact": round(float(sv[j]), 3),
        })
        if name in RECOMMENDATIONS and RECOMMENDATIONS[name] not in recs:
            recs.append(RECOMMENDATIONS[name])

    return {
        "delay_probability": round(proba, 3),
        "risk_score": score,
        "risk_category": category(score),
        "top_drivers": drivers,
        "recommendations": recs,
    }