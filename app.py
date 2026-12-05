import html
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.recommender import build_tfidf_index, load_schemes, recommend

ROOT = Path(__file__).parent
DATA = ROOT / "data"
REAL_CSV = DATA / "real_schemes.csv"

st.set_page_config(
    page_title="SchemeWise AI — Welfare Scheme Discovery",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Clean layout & spacing */
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1260px;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #2563eb 100%);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    color: #f8fafc;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.12);
    position: relative;
    overflow: hidden;
}
.hero-accent {
    height: 4px;
    width: 110px;
    border-radius: 999px;
    background: linear-gradient(90deg, #ff9933 0%, #ffffff 50%, #138808 100%);
    margin-bottom: 0.85rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    color: #ffffff;
}
.hero-subtitle {
    font-size: 1rem;
    color: #dbeafe;
    margin: 0 0 1rem 0;
    line-height: 1.5;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #f8fafc;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}

/* KPI Cards */
.kpi-card {
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.75;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.78rem;
    opacity: 0.7;
    margin-top: 0.2rem;
}

/* Badges & Chips */
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
    margin: 0.4rem 0 0.75rem 0;
    align-items: center;
}
.badge {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.3;
}
.badge-central { background: rgba(37, 99, 235, 0.14); color: #3b82f6; border: 1px solid rgba(59, 130, 246, 0.35); }
.badge-state { background: rgba(13, 148, 136, 0.14); color: #14b8a6; border: 1px solid rgba(20, 184, 166, 0.35); }
.badge-neutral { background: rgba(148, 163, 184, 0.14); border: 1px solid rgba(148, 163, 184, 0.28); }
.badge-match { background: rgba(16, 185, 129, 0.14); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.35); }
.badge-verify { background: rgba(245, 158, 11, 0.14); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.35); }
.badge-mismatch { background: rgba(244, 63, 94, 0.14); color: #f43f5e; border: 1px solid rgba(244, 63, 94, 0.35); }

/* Score box */
.score-box {
    text-align: right;
    padding: 0.45rem 0.75rem;
    border-radius: 12px;
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.2);
}
.score-num {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.1;
}
.score-caption {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.7;
}
.score-bar-bg {
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.22);
    margin-top: 0.4rem;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Benefits callout */
.benefits-box {
    background: rgba(37, 99, 235, 0.06);
    border-left: 3px solid #3b82f6;
    border-radius: 0 10px 10px 0;
    padding: 0.65rem 0.9rem;
    margin: 0.5rem 0 0.65rem 0;
    font-size: 0.92rem;
    line-height: 1.48;
}
.criteria-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
    font-size: 0.85rem;
    margin: 0.35rem 0 0.6rem 0;
}
.criteria-item {
    padding: 0.25rem 0.6rem;
    border-radius: 8px;
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.18);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading MyScheme dataset...")
def cached_load(path_str: str, mtime: float) -> pd.DataFrame:
    return load_schemes(path_str)


@st.cache_resource(show_spinner="Building search index...")
def cached_index(path_str: str, mtime: float):
    df = cached_load(path_str, mtime)
    return build_tfidf_index(df)


def apply_preset(preset: dict):
    for key, val in preset.items():
        st.session_state[key] = val


with st.sidebar:
    st.markdown("### 🗂️ Dataset Configuration")
    custom_path = st.text_input("Dataset CSV path", str(REAL_CSV))
    if st.button("Reload dataset", type="secondary", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()

    st.divider()
    st.markdown("### ℹ️ About SchemeWise AI")
    st.caption(
        "Powered by the **gov-myscheme-dataset-main** collection (Central & State/UT schemes). "
        "Eligibility matching combines transparent rule checks with TF-IDF similarity."
    )
    st.info(
        "Match scores are explainable ranking indicators, not official eligibility decisions. "
        "Always verify requirements on the official scheme portal before applying."
    )

path_obj = Path(custom_path)
if not path_obj.is_absolute():
    path_obj = ROOT / path_obj

schemes = pd.DataFrame()
tfidf_index = None
try:
    mtime = path_obj.stat().st_mtime if path_obj.exists() else 0.0
    schemes = cached_load(str(path_obj), mtime)
    tfidf_index = cached_index(str(path_obj), mtime)
except Exception as exc:
    st.error(f"Could not load dataset from `{path_obj}`: {exc}")

if schemes.empty:
    st.warning("No scheme records loaded. Run `python -m src.ingest_myscheme` or provide a valid CSV path in the sidebar.")
    st.stop()

total_schemes = len(schemes)
central_count = int((schemes["scheme_type"].str.lower() == "central").sum())
state_schemes_count = int((schemes["scheme_type"].str.lower() == "state").sum())
states_covered = int(schemes.loc[schemes["scheme_type"].str.lower() == "state", "state"].nunique())
sectors_count = int(schemes["category"].replace("", pd.NA).dropna().nunique())

# Hero Header
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-accent"></div>
        <div class="hero-title">🇮🇳 SchemeWise AI</div>
        <div class="hero-subtitle">
            Intelligent Government Welfare Scheme Discovery &amp; Explainable Eligibility Matching
        </div>
        <div class="hero-pills">
            <span class="hero-pill">📚 {total_schemes:,} Official Schemes</span>
            <span class="hero-pill">🏛️ {central_count:,} Central &amp; {state_schemes_count:,} State/UT</span>
            <span class="hero-pill">🗺️ {states_covered} States &amp; UTs</span>
            <span class="hero-pill">🏷️ {sectors_count} Welfare Sectors</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Total Schemes</div>'
    f'<div class="kpi-value">{total_schemes:,}</div>'
    f'<div class="kpi-sub">Verified MyScheme records</div></div>',
    unsafe_allow_html=True,
)
k2.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Central Schemes</div>'
    f'<div class="kpi-value">{central_count:,}</div>'
    f'<div class="kpi-sub">Applicable across India</div></div>',
    unsafe_allow_html=True,
)
k3.markdown(
    f'<div class="kpi-card"><div class="kpi-label">State / UT Schemes</div>'
    f'<div class="kpi-value">{state_schemes_count:,}</div>'
    f'<div class="kpi-sub">Regional welfare programs</div></div>',
    unsafe_allow_html=True,
)
k4.markdown(
    f'<div class="kpi-card"><div class="kpi-label">States / UTs Covered</div>'
    f'<div class="kpi-value">{states_covered}</div>'
    f'<div class="kpi-sub">Across {sectors_count} sectors</div></div>',
    unsafe_allow_html=True,
)

st.write("")

# Prepare option lists
available_states = sorted(
    s for s in schemes["state"].dropna().astype(str).unique()
    if s and s.lower() not in {"all india", "all states"}
)
if not available_states:
    available_states = ["Tamil Nadu"]
default_state = "Tamil Nadu" if "Tamil Nadu" in available_states else available_states[0]

gender_opts = ["Prefer not to say", "Female", "Male", "Other"]
caste_opts = ["Prefer not to say", "General", "OBC", "SC", "ST", "EWS", "Minority", "Other"]
occ_opts = [
    "Not specified", "Student", "Farmer", "Business owner",
    "Self-employed", "Salaried", "Unemployed", "Worker", "Other",
]
edu_opts = ["Not specified", "School", "Undergraduate", "Postgraduate", "Vocational", "Other"]
type_opts = ["Both", "Central", "State"]
cat_opts = ["All"] + sorted(c for c in schemes["category"].dropna().astype(str).unique() if c)
mode_opts = ["All", "Online", "Offline"]

# Initialize session defaults once
st.session_state.setdefault("p_age", 21)
st.session_state.setdefault("p_state", default_state)
st.session_state.setdefault("p_income", 200000)
st.session_state.setdefault("p_gender", "Prefer not to say")
st.session_state.setdefault("p_caste", "Prefer not to say")
st.session_state.setdefault("p_occ", "Not specified")
st.session_state.setdefault("p_edu", "Not specified")
st.session_state.setdefault("p_type", "Both")
st.session_state.setdefault("p_query", "")
st.session_state.setdefault("p_cat", "All")
st.session_state.setdefault("p_mode", "All")

# Quick Example Presets
st.markdown("##### ⚡ Quick Sample Profiles")
pr1, pr2, pr3, pr4 = st.columns(4)
with pr1:
    if st.button("🎓 SC Student (Gujarat)", width="stretch"):
        apply_preset({
            "p_age": 22, "p_state": "Gujarat" if "Gujarat" in available_states else default_state,
            "p_income": 250000, "p_gender": "Male", "p_caste": "SC",
            "p_occ": "Student", "p_edu": "Postgraduate", "p_query": "scholarship fellowship",
            "p_cat": "All", "p_type": "Both",
        })
        st.rerun()
with pr2:
    if st.button("🌾 Small Farmer (Maharashtra)", width="stretch"):
        apply_preset({
            "p_age": 38, "p_state": "Maharashtra" if "Maharashtra" in available_states else default_state,
            "p_income": 120000, "p_gender": "Male", "p_caste": "General",
            "p_occ": "Farmer", "p_edu": "School", "p_query": "kisan crop insurance",
            "p_cat": "All", "p_type": "Both",
        })
        st.rerun()
with pr3:
    if st.button("👩 Women & Widow Support", width="stretch"):
        apply_preset({
            "p_age": 52, "p_state": "Kerala" if "Kerala" in available_states else default_state,
            "p_income": 80000, "p_gender": "Female", "p_caste": "Prefer not to say",
            "p_occ": "Not specified", "p_edu": "Not specified", "p_query": "widow pension assistance",
            "p_cat": "All", "p_type": "Both",
        })
        st.rerun()
with pr4:
    if st.button("💼 MSME / Entrepreneur", width="stretch"):
        apply_preset({
            "p_age": 29, "p_state": default_state,
            "p_income": 400000, "p_gender": "Prefer not to say", "p_caste": "Prefer not to say",
            "p_occ": "Business owner", "p_edu": "Undergraduate", "p_query": "startup loan subsidy msme",
            "p_cat": "All", "p_type": "Both",
        })
        st.rerun()

# Profile & Filter Form Card
with st.container(border=True):
    st.markdown("#### 🧾 Citizen Profile & Search Preferences")
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", min_value=0, max_value=120, key="p_age")
        state = st.selectbox("State / UT", available_states, key="p_state")
        income = st.number_input("Annual family income (₹)", min_value=0, step=10000, key="p_income")
        gender = st.selectbox("Gender", gender_opts, key="p_gender")
    with right:
        caste = st.selectbox("Category", caste_opts, key="p_caste")
        occupation = st.selectbox("Occupation", occ_opts, key="p_occ")
        education = st.selectbox("Education", edu_opts, key="p_edu")
        scheme_type = st.selectbox("Scheme type", type_opts, key="p_type")

    f1, f2, f3, f4 = st.columns([2.2, 1.5, 1.1, 1.0])
    with f1:
        query = st.text_input(
            "Keyword / need (optional)",
            key="p_query",
            placeholder="e.g. scholarship, housing, pension, health, startup",
        )
    with f2:
        selected_category = st.selectbox("Sector / Category", cat_opts, key="p_cat")
    with f3:
        selected_mode = st.selectbox("Application mode", mode_opts, key="p_mode")
    with f4:
        top_n = st.slider("Results to show", min_value=5, max_value=50, value=15, step=5)

    search_clicked = st.button("🔍 Find matching schemes", type="primary", width="stretch")

if search_clicked:
    profile = {
        "age": age,
        "state": state,
        "annual_income": income,
        "gender": gender,
        "caste_category": caste,
        "occupation": occupation,
        "education": education,
    }
    st.session_state.results = recommend(
        schemes,
        profile,
        scheme_type=scheme_type,
        query=query,
        category=selected_category,
        application_mode=selected_mode,
        tfidf_index=tfidf_index,
    )

results = st.session_state.get("results")

tab_matches, tab_insights, tab_browse = st.tabs(
    [
        f"🎯 Matched Schemes ({len(results) if results is not None else 0})",
        "📊 Visual Insights",
        f"📚 Browse All Schemes ({total_schemes:,})",
    ]
)

with tab_matches:
    if results is None:
        st.info(
            "Select a **Quick Sample Profile** above or fill in your citizen profile and click "
            "**🔍 Find matching schemes** to get ranked, explainable recommendations."
        )
    elif results.empty:
        st.warning("No schemes matched the selected filters. Try broadening the sector, application mode, or keyword.")
    else:
        shown = min(top_n, len(results))
        st.subheader(f"Top {shown} of {len(results)} applicable schemes")
        st.caption(
            "Scores combine structured rule checks with TF-IDF relevance. Always confirm final eligibility on the official portal."
        )

        for idx, row in results.head(top_n).iterrows():
            score_val = float(row["match_score"])
            if score_val >= 70:
                score_color = "#10b981"
            elif score_val >= 45:
                score_color = "#3b82f6"
            else:
                score_color = "#f59e0b"

            is_central = str(row["scheme_type"]).lower() == "central"
            type_cls = "badge-central" if is_central else "badge-state"

            status_str = str(row["status"])
            if status_str.startswith("Potential match"):
                status_cls = "badge-match"
            elif status_str.startswith("Needs verification"):
                status_cls = "badge-verify"
            else:
                status_cls = "badge-mismatch"

            s_name = html.escape(str(row["scheme_name"]))
            s_type = html.escape(str(row["scheme_type"]))
            s_state = html.escape(str(row["state"]))
            s_cat = html.escape(str(row.get("category", "")))
            s_min = html.escape(str(row.get("ministry", "")))
            s_mode = html.escape(str(row.get("application_mode", "")))
            s_status = html.escape(status_str)

            benefits_raw = str(row.get("benefits", "") or "Not provided")
            benefits_short = html.escape(
                benefits_raw[:420] + ("..." if len(benefits_raw) > 420 else "")
            )
            matched_txt = html.escape(row["matched"] or "None recorded")
            mismatch_txt = html.escape(row["not_matched"] or "None")
            unknown_txt = html.escape(row["unknown"] or "None")

            with st.container(border=True):
                title_col, score_col = st.columns([4.3, 1.0])
                with title_col:
                    st.markdown(f"#### {idx + 1}. {s_name}")
                    mode_badge = f'<span class="badge badge-neutral">🖥️ {s_mode}</span>' if s_mode else ""
                    min_badge = f'<span class="badge badge-neutral">🏢 {s_min}</span>' if s_min else ""
                    st.markdown(
                        f"""
                        <div class="badge-row">
                            <span class="badge {type_cls}">{s_type}</span>
                            <span class="badge badge-neutral">📍 {s_state}</span>
                            <span class="badge badge-neutral">🏷️ {s_cat}</span>
                            {mode_badge}
                            {min_badge}
                            <span class="badge {status_cls}">{s_status}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with score_col:
                    st.markdown(
                        f"""
                        <div class="score-box">
                            <div class="score-num" style="color: {score_color};">{score_val:.0f}<span style="font-size:0.85rem;opacity:0.65;">/100</span></div>
                            <div class="score-caption">Match Score</div>
                            <div class="score-bar-bg">
                                <div class="score-bar-fill" style="width: {min(100, max(4, score_val)):.0f}%; background: {score_color};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f'<div class="benefits-box"><strong>Benefits:</strong> {benefits_short}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="criteria-grid">
                        <span class="criteria-item">✅ <strong>Matched:</strong> {matched_txt}</span>
                        <span class="criteria-item">❌ <strong>Not matched:</strong> {mismatch_txt}</span>
                        <span class="criteria-item">❔ <strong>Needs verification:</strong> {unknown_txt}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                elig_txt = str(row.get("eligibility_text", "") or "")
                st.caption(
                    f"**Eligibility summary:** {elig_txt[:360]}{'...' if len(elig_txt) > 360 else ''}"
                )

                with st.expander("📄 Full details, documents required & application steps"):
                    if row.get("description"):
                        st.markdown(f"**Overview:** {row['description']}")
                    if elig_txt:
                        st.markdown(f"**Complete Eligibility Criteria:** {elig_txt}")
                    if row.get("exclusions"):
                        st.markdown(f"**Exclusions / Ineligibility:** {row['exclusions']}")
                    if row.get("documents_required"):
                        st.markdown(f"**Documents Required:** {row['documents_required']}")
                    if row.get("application_process"):
                        st.markdown(f"**Application Process:** {row['application_process']}")

                b1, b2, b3 = st.columns([1.4, 1.4, 3.2])
                official_url = str(row.get("official_url", "")).strip()
                source_url = str(row.get("source_url", "")).strip()
                if official_url.startswith("http"):
                    b1.link_button("Open official portal ↗", official_url, width="stretch")
                if source_url.startswith("http") and source_url != official_url:
                    b2.link_button("View on MyScheme ↗", source_url, width="stretch")
                if pd.notna(row.get("last_verified")) and str(row.get("last_verified")).strip():
                    b3.caption(f"Last verified: {row['last_verified']}")

with tab_insights:
    if results is not None and not results.empty:
        st.markdown("#### 🎯 Top Recommended Schemes Breakdown")
        top_chart = px.bar(
            results.head(10).iloc[::-1],
            x="match_score",
            y="scheme_name",
            orientation="h",
            range_x=[0, 105],
            color="scheme_type",
            color_discrete_map={"Central": "#2563eb", "State": "#14b8a6"},
            title="Top 10 Scheme Match Scores",
        )
        top_chart.update_layout(
            yaxis_title="",
            xaxis_title="Match Score (0–100)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(top_chart, width="stretch")
        st.divider()

    st.markdown("#### 📊 Dataset Distribution Across India")
    ch1, ch2 = st.columns(2)
    with ch1:
        cat_counts = (
            schemes.groupby(["category", "scheme_type"]).size().reset_index(name="count")
        )
        cat_chart = px.bar(
            cat_counts,
            x="count",
            y="category",
            color="scheme_type",
            orientation="h",
            color_discrete_map={"Central": "#2563eb", "State": "#14b8a6"},
            title="Schemes by Welfare Sector & Level",
        )
        cat_chart.update_layout(
            yaxis_title="",
            xaxis_title="Number of Schemes",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(cat_chart, width="stretch")

    with ch2:
        top_states = (
            schemes[schemes["scheme_type"].str.lower() == "state"]["state"]
            .value_counts()
            .head(15)
            .reset_index()
        )
        top_states.columns = ["state", "count"]
        state_chart = px.bar(
            top_states.iloc[::-1],
            x="count",
            y="state",
            orientation="h",
            title="Top 15 States / UTs by Scheme Count",
            color="count",
            color_continuous_scale="Teal",
        )
        state_chart.update_layout(
            yaxis_title="",
            xaxis_title="Number of State Schemes",
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(state_chart, width="stretch")

with tab_browse:
    st.markdown("#### 📚 Search & Explore All Loaded Schemes")
    bs1, bs2, bs3 = st.columns([2, 1.2, 1.2])
    with bs1:
        table_search = st.text_input(
            "Search by name, tags, or eligibility",
            key="browse_filter",
            placeholder="Type any keyword...",
        )
    with bs2:
        browse_state = st.selectbox("Filter by State / Level", ["All"] + sorted(schemes["state"].unique()))
    with bs3:
        browse_cat = st.selectbox("Filter by Sector", cat_opts, key="browse_cat")

    view_cols = [
        c for c in [
            "scheme_id", "scheme_name", "scheme_type", "state", "category",
            "ministry", "application_mode", "min_age", "max_age", "income_limit",
            "gender", "caste_category", "occupation", "education", "official_url",
        ] if c in schemes.columns
    ]
    mask = pd.Series(True, index=schemes.index)
    if table_search.strip():
        q = table_search.strip()
        mask &= (
            schemes["scheme_name"].astype(str).str.contains(q, case=False, na=False)
            | schemes["eligibility_text"].astype(str).str.contains(q, case=False, na=False)
            | schemes["category"].astype(str).str.contains(q, case=False, na=False)
        )
    if browse_state != "All":
        mask &= schemes["state"].astype(str) == browse_state
    if browse_cat != "All":
        mask &= schemes["category"].astype(str) == browse_cat

    filtered_table = schemes.loc[mask, view_cols]
    st.caption(f"Showing {len(filtered_table):,} of {total_schemes:,} schemes")
    st.dataframe(filtered_table, width="stretch", height=480)
