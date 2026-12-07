import pandas as pd
from pathlib import Path

THRESHOLD = 85  # risk score at or above this triggers an alert

proj = pd.read_csv("data/projects.csv")
expl = pd.read_csv("data/explanations.csv")
expl["top_drivers"] = expl["top_drivers"].fillna("")
df = proj.merge(
    expl[["project_id", "risk_score", "risk_category", "top_drivers"]],
    on="project_id",
)


def reasons(r):
    out = []
    if r["risk_score"] >= THRESHOLD:
        out.append(f"Risk score {r['risk_score']:.0f} crossed {THRESHOLD}")
    if r["approvals_pending"] >= 5:
        out.append(f"{r['approvals_pending']} approvals pending")
    if r["court_cases"] >= 4:
        out.append(f"{r['court_cases']} court cases")
    if r["compensation_disbursed_pct"] < 25 and r["days_since_notification"] > 400:
        out.append("Low compensation after 400+ days")
    return "; ".join(out)


df["alert_reasons"] = df.apply(reasons, axis=1)
alerts = df[df["alert_reasons"] != ""].copy()


def severity(r):
    if r["risk_score"] >= 90:
        return "Urgent"
    if r["risk_score"] >= THRESHOLD:
        return "High"
    return "Watch"


alerts["severity"] = alerts.apply(severity, axis=1)
alerts = alerts.sort_values("risk_score", ascending=False)

Path("data").mkdir(exist_ok=True)
alerts[
    ["project_id", "district", "project_type", "risk_score",
     "severity", "alert_reasons", "top_drivers"]
].to_csv("data/alerts.csv", index=False)

print("Alerts generated:", len(alerts))
print(alerts["severity"].value_counts())