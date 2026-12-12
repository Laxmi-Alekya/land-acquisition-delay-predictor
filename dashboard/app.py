import sys
sys.path.insert(0, ".")

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from src import audit, auth

st.set_page_config(page_title="Land Acquisition Risk Dashboard", layout="wide")

CATEGORY_ORDER = ["Low", "Medium", "High", "Critical"]
COLORS = {"Low": "#2e9e5b", "Medium": "#f2c037", "High": "#f28c28", "Critical": "#d62f2f"}
API_URL = "http://127.0.0.1:8000/predict"

ALL_TABS = ["Map", "High-risk projects", "District trends", "Project detail",
            "Predict new project", "Alerts"]
ROLE_TABS = {
    "Admin": ALL_TABS + ["Audit log"],
    "Collector": ALL_TABS,
    "Viewer": ["Map", "High-risk projects", "District trends"],
}


# ---------- Login ----------
def login_screen():
    st.title("Land Acquisition Delay Risk Dashboard")
    st.subheader("Sign in")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        if st.session_state.get("fails", 0) >= 5:
            st.error("Too many failed attempts. Restart the app to try again.")
            return
        u = auth.verify(username, password)
        if u:
            st.session_state["user"] = u
            st.session_state["fails"] = 0
            audit.log(u["username"], u["role"], "login")
            st.rerun()
        else:
            st.session_state["fails"] = st.session_state.get("fails", 0) + 1
            audit.log(username or "-", "-", "login_failed")
            st.error("Wrong username or password.")


user = st.session_state.get("user")
if not user:
    login_screen()
    st.stop()

uname, role = user["username"], user["role"]


# ---------- Data ----------
@st.cache_data
def load():
    proj = pd.read_csv("data/projects.csv")
    expl = pd.read_csv("data/explanations.csv")
    expl["top_drivers"] = expl["top_drivers"].fillna("")
    d = proj.merge(
        expl[["project_id", "delay_probability", "risk_score", "risk_category", "top_drivers"]],
        on="project_id",
    )
    d["risk_category"] = pd.Categorical(d["risk_category"], CATEGORY_ORDER, ordered=True)
    return d


df = load()
if role == "Collector":
    df = df[df["district"] == user["district"]]   # collectors only see their district

st.title("Land Acquisition Delay Risk Dashboard")
st.caption("AI-based early warning for projects at risk of delay (synthetic data).")

# ---------- Sidebar ----------
info = f"**{user['name']}**  \nRole: {role}"
if user["district"]:
    info += f"  \nDistrict: {user['district']}"
st.sidebar.markdown(info)
if st.sidebar.button("Sign out"):
    audit.log(uname, role, "logout")
    st.session_state.clear()
    st.rerun()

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

names = ROLE_TABS[role]
tabs = dict(zip(names, st.tabs(names)))

# ---------- Map ----------
if "Map" in tabs:
    with tabs["Map"]:
        st.subheader("Projects on map, coloured by risk")
        fig = px.scatter_map(
            f, lat="latitude", lon="longitude", color="risk_category",
            color_discrete_map=COLORS,
            category_orders={"risk_category": CATEGORY_ORDER},
            hover_name="project_id",
            hover_data={"district": True, "project_type": True, "risk_score": True,
                        "latitude": False, "longitude": False},
            zoom=6.2, height=620,
        )
        fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)

# ---------- High-risk list ----------
if "High-risk projects" in tabs:
    with tabs["High-risk projects"]:
        st.subheader("Top projects by risk (prioritisation view)")
        n = st.slider("Number of projects", 10, 100, 25)
        top = f.sort_values("risk_score", ascending=False).head(n)
        st.dataframe(
            top[["project_id", "district", "project_type", "risk_score",
                 "risk_category", "top_drivers"]],
            use_container_width=True, hide_index=True,
        )
        if st.download_button("Download as CSV", top.to_csv(index=False),
                              "high_risk_projects.csv", "text/csv"):
            audit.log(uname, role, "download_high_risk")

# ---------- District trends ----------
if "District trends" in tabs:
    with tabs["District trends"]:
        st.subheader("District-wise delay risk")
        g = (f.groupby("district")
             .agg(avg_risk=("risk_score", "mean"), projects=("project_id", "count"))
             .reset_index().sort_values("avg_risk", ascending=False))
        st.plotly_chart(
            px.bar(g, x="district", y="avg_risk", color="avg_risk",
                   color_continuous_scale="RdYlGn_r", hover_data=["projects"],
                   labels={"avg_risk": "Average risk score"}),
            use_container_width=True,
        )
        mix = f.groupby(["district", "risk_category"], observed=True).size().reset_index(name="count")
        st.plotly_chart(
            px.bar(mix, x="district", y="count", color="risk_category",
                   color_discrete_map=COLORS,
                   category_orders={"risk_category": CATEGORY_ORDER},
                   title="Risk category mix by district"),
            use_container_width=True,
        )
        by_type = f.groupby("project_type")["risk_score"].mean().reset_index()
        st.plotly_chart(
            px.bar(by_type, x="project_type", y="risk_score",
                   title="Average risk by project type"),
            use_container_width=True,
        )

# ---------- Project detail ----------
if "Project detail" in tabs:
    with tabs["Project detail"]:
        st.subheader("Project detail")
        pid = st.selectbox(
            "Select project",
            f.sort_values("risk_score", ascending=False)["project_id"].tolist(),
        )
        if st.session_state.get("last_viewed") != pid:   # log only when selection changes
            audit.log(uname, role, "view_project", pid)
            st.session_state["last_viewed"] = pid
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
            r[["land_area_ha", "affected_families", "approvals_pending",
               "compensation_disbursed_pct", "court_cases", "rr_completion_pct",
               "possession_pct", "objections_count"]].astype(str).to_frame("value")
        )

# ---------- Predict new project ----------
if "Predict new project" in tabs:
    with tabs["Predict new project"]:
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
                "project_type": project_type, "district": district,
                "land_area_ha": land_area, "affected_families": int(families),
                "days_since_notification": int(days_notif),
                "approvals_pending": int(approvals),
                "approval_delay_days": int(appr_delay),
                "compensation_disbursed_pct": float(comp_pct),
                "avg_payment_delay_days": int(pay_delay),
                "court_cases": int(court), "possession_pct": float(possession),
                "rr_completion_pct": float(rr), "objections_count": int(objections),
                "dept_response_days": int(dept_resp),
                "district_past_delay_rate": round(past_rate, 2),
            }
            try:
                res = requests.post(API_URL, json=payload, timeout=10)
                res.raise_for_status()
                out = res.json()
                audit.log(uname, role, "predict",
                          f"{project_type}/{district} score={out['risk_score']}")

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
                    for rec in out["recommendations"]:
                        st.write("- " + rec)
                else:
                    st.write("No action needed right now.")
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the API. Start it with: uvicorn api.main:app --reload")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ---------- Alerts ----------
if "Alerts" in tabs:
    with tabs["Alerts"]:
        st.subheader("Active alerts")
        try:
            al = pd.read_csv("data/alerts.csv")
        except FileNotFoundError:
            al = None
            st.warning("Run: python src/alerts.py")

        if al is not None:
            if role == "Collector":
                al = al[al["district"] == user["district"]]
            if districts:
                al = al[al["district"].isin(districts)]

            x1, x2, x3 = st.columns(3)
            x1.metric("Total alerts", len(al))
            x2.metric("Urgent", int((al["severity"] == "Urgent").sum()))
            x3.metric("High", int((al["severity"] == "High").sum()))

            sev = st.multiselect("Severity", ["Urgent", "High", "Watch"],
                                 default=["Urgent", "High"])
            shown = al[al["severity"].isin(sev)]
            st.dataframe(
                shown[["project_id", "district", "project_type", "risk_score",
                       "severity", "alert_reasons"]],
                use_container_width=True, hide_index=True,
            )
            st.download_button("Download alerts CSV", shown.to_csv(index=False),
                               "alerts.csv", "text/csv")

            if role == "Admin":   # only admins can send email
                st.markdown("---")
                st.markdown("**Email notification**")
                send_sev = st.multiselect("Include severity", ["Urgent", "High", "Watch"],
                                          default=["Urgent"], key="email_sev")
                if st.button("Send alert email now"):
                    from src.notify import send_alert_digest
                    ok, msg = send_alert_digest(severities=tuple(send_sev))
                    audit.log(uname, role, "send_email",
                              f"{'ok' if ok else 'failed'}: {','.join(send_sev)}")
                    (st.success if ok else st.error)(msg)

# ---------- Audit log (Admin only) ----------
if "Audit log" in tabs:
    with tabs["Audit log"]:
        st.subheader("Audit log")
        try:
            log = pd.read_csv("data/audit_log.csv").iloc[::-1]
        except FileNotFoundError:
            log = pd.DataFrame(columns=audit.FIELDS)

        l1, l2 = st.columns(2)
        who = l1.multiselect("User", sorted(log["username"].unique()))
        what = l2.multiselect("Action", sorted(log["action"].unique()))
        if who:
            log = log[log["username"].isin(who)]
        if what:
            log = log[log["action"].isin(what)]

        st.metric("Events", len(log))
        st.dataframe(log, use_container_width=True, hide_index=True)
        st.download_button("Download audit log", log.to_csv(index=False),
                           "audit_log.csv", "text/csv")