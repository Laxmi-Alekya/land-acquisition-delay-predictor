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

tab1, tab2, tab3, tab4 = st.tabs(
    ["Map", "High-risk projects", "District trends", "Project detail"]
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