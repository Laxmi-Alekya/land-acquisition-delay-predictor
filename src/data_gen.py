import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 4000  # number of projects

# district: (latitude, longitude, historical delay rate)
DISTRICTS = {
    "Hyderabad": (17.385, 78.487, 0.30),
    "Rangareddy": (17.25, 78.10, 0.35),
    "Medchal-Malkajgiri": (17.63, 78.48, 0.33),
    "Sangareddy": (17.62, 78.08, 0.40),
    "Warangal": (17.97, 79.59, 0.45),
    "Karimnagar": (18.44, 79.13, 0.38),
    "Nizamabad": (18.67, 78.09, 0.42),
    "Khammam": (17.25, 80.15, 0.50),
    "Nalgonda": (17.05, 79.27, 0.48),
    "Mahbubnagar": (16.74, 77.98, 0.52),
    "Adilabad": (19.66, 78.53, 0.55),
    "Medak": (18.05, 78.26, 0.44),
}

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def generate(n=N):
    names = list(DISTRICTS.keys())
    district = rng.choice(names, n)
    lat = np.array([DISTRICTS[d][0] for d in district]) + rng.normal(0, 0.12, n)
    lon = np.array([DISTRICTS[d][1] for d in district]) + rng.normal(0, 0.12, n)
    past_rate = np.clip(
        np.array([DISTRICTS[d][2] for d in district]) + rng.normal(0, 0.04, n), 0.05, 0.9
    )

    project_type = rng.choice(
        ["Highway", "Railway", "Irrigation", "Power", "Industrial"],
        n, p=[0.35, 0.15, 0.25, 0.10, 0.15],
    )
    land_area = np.round(rng.lognormal(3.8, 0.8, n), 1)  # hectares
    families = np.maximum(5, (land_area * rng.uniform(1.5, 5, n)).astype(int))
    days_since_notif = rng.integers(30, 900, n)

    approvals_pending = np.clip(rng.poisson(2, n), 0, 8)
    approval_delay = np.clip(
        approvals_pending * rng.gamma(2, 10, n) + rng.normal(0, 8, n), 0, 400
    ).astype(int)

    comp_pct = np.clip(rng.beta(2, 2, n) * 100, 0, 100)
    pay_delay = np.clip(rng.gamma(2, 25, n) * (1.2 - comp_pct / 150), 0, 365).astype(int)
    court_cases = rng.poisson(0.5 + land_area / 120, n)
    possession_pct = np.clip(comp_pct * 0.7 + rng.normal(15, 15, n), 0, 100)
    rr_pct = np.clip(rng.beta(2, 3, n) * 100, 0, 100)
    objections = rng.poisson(families / 15, n)
    dept_response = np.clip(rng.gamma(2, 6, n), 1, 90).astype(int)

    # hidden rule that decides delay (the model must discover this)
    logit = (
        -2.8
        + 0.30 * approvals_pending
        + 0.008 * approval_delay
        - 0.025 * (comp_pct - 50)
        + 0.006 * pay_delay
        + 0.35 * court_cases
        - 0.015 * (rr_pct - 40)
        - 0.012 * (possession_pct - 50)
        + 0.01 * dept_response
        + 0.03 * objections
        + 3.0 * (past_rate - 0.4)
        + 0.002 * (days_since_notif - 300)
        + 0.003 * land_area
        + rng.normal(0, 0.6, n)  # random noise
    )
    delayed = (rng.random(n) < sigmoid(logit)).astype(int)

    df = pd.DataFrame({
        "project_id": [f"LA-{i+1:04d}" for i in range(n)],
        "project_type": project_type,
        "state": "Telangana",
        "district": district,
        "land_area_ha": land_area,
        "affected_families": families,
        "days_since_notification": days_since_notif,
        "approvals_pending": approvals_pending,
        "approval_delay_days": approval_delay,
        "compensation_disbursed_pct": comp_pct.round(1),
        "avg_payment_delay_days": pay_delay,
        "court_cases": court_cases,
        "possession_pct": possession_pct.round(1),
        "rr_completion_pct": rr_pct.round(1),
        "objections_count": objections,
        "dept_response_days": dept_response,
        "district_past_delay_rate": past_rate.round(2),
        "latitude": lat.round(5),
        "longitude": lon.round(5),
        "delayed": delayed,
    })
    return df

if __name__ == "__main__":
    df = generate()
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/projects.csv", index=False)
    print("Saved data/projects.csv with", len(df), "rows")
    print("Delay rate:", round(df["delayed"].mean(), 3))
    print(df.head())