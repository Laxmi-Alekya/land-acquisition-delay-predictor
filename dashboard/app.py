import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Land Acquisition Risk Dashboard", layout="wide")

CATEGORY_ORDER = ["Low", "Medium", "High", "Critical"]
COLORS = {"Low": "#2e9e5b", "Medium": "#f2c037", "High": "#f28c28", "Critical": "#d62f2f"}


@st.cache_data
def load():
    proj = pd.read_csv("data/projects.csv")
    expl = pd.read_csv("data/explanations.csv")
    expl["top_drivers"] = expl["top_drivers"].fillna("")
    df = proj.merge(
        expl[["project_id", "delay_probability", "risk_score", "risk_category", "top_drivers"]],
        on="project_id",
    )
    df["risk_category"] = pd.Categorical(df["risk_category"], CATEGORY_ORDER, ordered=True)
    return df


df = load()

st.title("Land Acquisition Delay Risk Dashboard")
st.caption("AI-based early warning for projects at risk of delay (synthetic data).")

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
districts = st.sidebar.multiselect("District", sorted(df["district"].unique()))
types = st.sidebar.multiselect("Project type", sorted(df["project_type"].unique()))
cats = st.sidebar.multiselect("Risk category", CATEGORY_ORDER)

f = df.copy()
if districts:
    f = f[f["district"].isin(districts)]
if types:
    f = f[f["project_type"].isin(types)]
if cats:
    f = f[f["risk_category"].isin(cats)]

if f.empty:
    st.warning("No projects match the filters.")
    st.stop()

# ---------- KPIs ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Projects", f"{len(f):,}")
c2.metric("Average risk score", f"{f['risk_score'].mean():.1f}")
c3.metric("High + Critical", f"{f['risk_category'].isin(['High', 'Critical']).sum():,}")
c4.metric("Avg pending approvals", f"{f['approvals_pending'].mean():.1f}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Map", "High-risk projects", "District trends", "Project detail", "Predict new project", "Alerts"]
)

# ---------- Tab 1: GIS map ----------
with tab1:
    st.subheader("Projects on map, coloured by risk")
    fig = px.scatter_map(
        f,
        lat="latitude",
        lon="longitude",
        color="risk_category",
        color_discrete_map=COLORS,
        category_orders={"risk_category": CATEGORY_ORDER},
        hover_name="project_id",
        hover_data={"district": True, "project_type": True, "risk_score": True,
                    "latitude": False, "longitude": False},
        zoom=6.2,
        height=620,
    )
    fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))

# ---------- Tab 2: High-risk list ----------
with tab2:
    st.subheader("Top projects by risk (prioritisation view)")
    n = st.slider("Number of projects", 10, 100, 25)
    top = f.sort_values("risk_score", ascending=False).head(n)
    st.dataframe(
        top[["project_id", "district", "project_type", "risk_score",
             "risk_category", "top_drivers"]],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download as CSV", top.to_csv(index=False), "high_risk_projects.csv", "text/csv"
    )

# ---------- Tab 3: District trends ----------
with tab3:
    st.subheader("District-wise delay risk")
    g = (
        f.groupby("district")
        .agg(avg_risk=("risk_score", "mean"), projects=("project_id", "count"))
        .reset_index()
        .sort_values("avg_risk", ascending=False)
    )
    st.plotly_chart(
        px.bar(g, x="district", y="avg_risk", color="avg_risk",
               color_continuous_scale="RdYlGn_r", hover_data=["projects"],
               labels={"avg_risk": "Average risk score"}),
        use_container_width=True,
    )

    mix = f.groupby(["district", "risk_category"], observed=True).size().reset_index(name="count")
    st.plotly_chart(
        px.bar(mix, x="district", y="count", color="risk_category",
               color_discrete_map=COLORS, category_orders={"risk_category": CATEGORY_ORDER},
               title="Risk category mix by district"),
        use_container_width=True,
    )

    by_type = f.groupby("project_type")["risk_score"].mean().reset_index()
    st.plotly_chart(
        px.bar(by_type, x="project_type", y="risk_score",
               title="Average risk by project type"),
        use_container_width=True,
    )

# ---------- Tab 4: Project detail ----------
with tab4:
    st.subheader("Project detail")
    pid = st.selectbox(
        "Select project",
        f.sort_values("risk_score", ascending=False)["project_id"].tolist(),
    )
    r = f[f["project_id"] == pid].iloc[0]

    a, b, c = st.columns(3)
    a.metric("Risk score", f"{r['risk_score']:.1f}")
    b.metric("Category", str(r["risk_category"]))
    c.metric("Delay probability", f"{r['delay_probability']:.0%}")

    st.markdown(f"**{r['project_type']}** project in **{r['district']}**")
    st.markdown("**Top delay drivers**")
    if r["top_drivers"]:
        for d in r["top_drivers"].split(" | "):
            st.write("- " + d)
    else:
        st.write("No major risk drivers.")

    st.markdown("**Key figures**")
    st.table(
        r[[
            "land_area_ha", "affected_families", "approvals_pending",
            "compensation_disbursed_pct", "court_cases", "rr_completion_pct",
            "possession_pct", "objections_count",
        ]].astype(str).to_frame("value")
    )
# ---------- Tab 5: Predict a new project ----------
import requests

API_URL = "http://127.0.0.1:8000/predict"

with tab5:
    st.subheader("Predict delay risk for a new project")
    st.caption("Enter project details. The AI model (via the API) returns a risk score, drivers and recommendations.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        project_type = c1.selectbox("Project type", sorted(df["project_type"].unique()))
        district = c2.selectbox("District", sorted(df["district"].unique()))
        land_area = c3.number_input("Land area (ha)", 1.0, 2000.0, 50.0)

        families = c1.number_input("Affected families", 1, 20000, 150)
        days_notif = c2.number_input("Days since notification", 0, 3000, 300)
        approvals = c3.number_input("Approvals pending", 0, 20, 2)

        appr_delay = c1.number_input("Approval delay (days)", 0, 1000, 30)
        comp_pct = c2.slider("Compensation disbursed (%)", 0, 100, 50)
        pay_delay = c3.number_input("Avg payment delay (days)", 0, 1000, 40)

        court = c1.number_input("Court cases", 0, 50, 1)
        possession = c2.slider("Possession (%)", 0, 100, 50)
        rr = c3.slider("R&R completion (%)", 0, 100, 40)

        objections = c1.number_input("Objections filed", 0, 1000, 10)
        dept_resp = c2.number_input("Dept response time (days)", 1, 200, 12)
        past_rate = float(df.loc[df["district"] == district, "district_past_delay_rate"].mean())
        c3.metric("District past delay rate", f"{past_rate:.2f}")

        submitted = st.form_submit_button("Predict risk")

    if submitted:
        payload = {
            "project_type": project_type,
            "district": district,
            "land_area_ha": land_area,
            "affected_families": int(families),
            "days_since_notification": int(days_notif),
            "approvals_pending": int(approvals),
            "approval_delay_days": int(appr_delay),
            "compensation_disbursed_pct": float(comp_pct),
            "avg_payment_delay_days": int(pay_delay),
            "court_cases": int(court),
            "possession_pct": float(possession),
            "rr_completion_pct": float(rr),
            "objections_count": int(objections),
            "dept_response_days": int(dept_resp),
            "district_past_delay_rate": round(past_rate, 2),
        }
        try:
            res = requests.post(API_URL, json=payload, timeout=10)
            res.raise_for_status()
            out = res.json()

            a, b, c = st.columns(3)
            a.metric("Risk score", out["risk_score"])
            b.metric("Category", out["risk_category"])
            c.metric("Delay probability", f"{out['delay_probability']:.0%}")

            st.markdown("**Top delay drivers**")
            if out["top_drivers"]:
                for d in out["top_drivers"]:
                    st.write(f"- {d['feature'].replace('_', ' ')} = {d['value']:g} (impact +{d['impact']})")
            else:
                st.write("No major risk drivers.")

            st.markdown("**Recommended actions**")
            if out["recommendations"]:
                for r in out["recommendations"]:
                    st.write("- " + r)
            else:
                st.write("No action needed right now.")
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the API. Start it with: uvicorn api.main:app --reload")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
# ---------- Tab 6: Alerts ----------
with tab6:
    st.subheader("Active alerts")
    try:
        al = pd.read_csv("data/alerts.csv")
    except FileNotFoundError:
        st.warning("Run: python src/alerts.py")
        st.stop()

    if districts:
        al = al[al["district"].isin(districts)]

    x1, x2, x3 = st.columns(3)
    x1.metric("Total alerts", len(al))
    x2.metric("Urgent", int((al["severity"] == "Urgent").sum()))
    x3.metric("High", int((al["severity"] == "High").sum()))

    sev = st.multiselect("Severity", ["Urgent", "High", "Watch"], default=["Urgent", "High"])
    shown = al[al["severity"].isin(sev)]
    st.dataframe(
        shown[["project_id", "district", "project_type", "risk_score",
               "severity", "alert_reasons"]],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button("Download alerts CSV", shown.to_csv(index=False),
                       "alerts.csv", "text/csv")