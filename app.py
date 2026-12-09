"""
app.py  -  Decision Support System (Streamlit interface)

Install the required libraries: pip install -r requirements.txt

Run:   streamlit run app.py

Connects the two techniques:
    decision_analysis.py  (Technique 1: Payoff Table, Maximax, Maximin, EMV, Minimax Regret)
    monte_carlo.py        (Technique 2: Monte Carlo Simulation)

Structure (5 tabs):
    1. Problem Definition        (section A)
    2. Data Input                (section B)  <- every number can be edited
    3. Decision Analysis         (section C, technique 1)
    4. Monte Carlo Simulation    (section C, technique 2)
    5. Results & Recommendation  (section D)
    
"""

import html

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import decision_analysis as da
import monte_carlo as mc

st.set_page_config(page_title="Branch Location DSS", page_icon="📊", layout="wide")

PALETTE = ["#3B82F6", "#14B8A6", "#F59E0B", "#A855F7", "#EF4444", "#64748B", "#22C55E", "#EC4899"]
SCALE = alt.Scale(range=PALETTE)

st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
footer, #MainMenu, .stDeployButton, [data-testid="stDeployButton"] {visibility: hidden; display: none;}

/* ---------- hero banner ---------- */
.hero {background: linear-gradient(120deg, #1F3864 0%, #2F5496 55%, #0E9F9A 100%);
       border-radius: 18px; padding: 1.6rem 2rem 1.3rem 2rem; margin-bottom: 1rem;
       box-shadow: 0 8px 24px rgba(31,56,100,.35);}
.hero .tag {display: inline-block; font-size: .72rem; letter-spacing: .14em; font-weight: 700;
            color: #bfe9e6; background: rgba(255,255,255,.12); padding: 3px 12px; border-radius: 999px;}
.hero h1 {color: #fff !important; font-size: 2rem; line-height: 1.2; margin: .6rem 0 .3rem 0; padding: 0;}
.hero p {color: rgba(255,255,255,.9); margin: 0 0 .8rem 0; font-size: 1.02rem;}
.hero .chips span {display: inline-block; background: rgba(255,255,255,.16); color: #fff;
                   padding: 3px 12px; margin: 0 6px 6px 0; border-radius: 999px; font-size: .8rem;}

/* ---------- cards ---------- */
.card {background: rgba(128,128,128,0.10); border-left: 5px solid #3B82F6;
       padding: .75rem 1rem; border-radius: 12px; margin-bottom: .7rem;
       transition: transform .15s ease, box-shadow .15s ease;}
.card:hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,.18);}
.card .t {font-size: .74rem; opacity: .7; text-transform: uppercase; letter-spacing: .06em;}
.card .v {font-size: 1.12rem; font-weight: 700; margin: .1rem 0;}
.card .s {font-size: .84rem; opacity: .7;}

/* ---------- recommendation banner ---------- */
.rec {background: linear-gradient(120deg, #047857 0%, #0E9F9A 100%); color: #fff;
      border-radius: 16px; padding: 1.2rem 1.6rem; margin: .4rem 0 1rem 0;
      box-shadow: 0 8px 24px rgba(4,120,87,.35);}
.rec .l {font-size: .75rem; letter-spacing: .16em; font-weight: 700; opacity: .85;}
.rec .n {font-size: 1.9rem; font-weight: 800; margin: .15rem 0;}
.rec .u {font-size: .95rem; opacity: .92;}

/* ---------- tabs, buttons, sidebar ---------- */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {background: rgba(128,128,128,.10); border-radius: 10px 10px 0 0;
                              padding: 10px 18px; font-weight: 600;}
.stTabs [aria-selected="true"] {background: rgba(59,130,246,.22);}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 600;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.25);}
h2, h3 {letter-spacing: -.01em;}

@media (max-width: 700px) {
  .hero {padding: 1.1rem 1.1rem .9rem 1.1rem;}
  .hero h1 {font-size: 1.35rem;}
  .rec .n {font-size: 1.35rem;}
}
</style>
""",
    unsafe_allow_html=True,
)


def show_chart(chart):
    """Draw an Altair chart with a consistent, clean style."""
    chart = (chart.configure_view(strokeWidth=0)
                  .configure_axis(gridOpacity=0.15, labelFontSize=12, titleFontSize=12)
                  .configure_legend(orient="bottom", labelFontSize=12))
    st.altair_chart(chart)


def heat(df: pd.DataFrame, only_red: bool = False) -> pd.DataFrame:
    """Cell background colours: green = positive, red = negative (intensity ~ size)."""
    arr = df.to_numpy(float)
    m = np.nanmax(np.abs(arr)) or 1.0

    def cell(v):
        a = min(abs(v) / m, 1.0) * 0.55
        rgb = "239,68,68" if (only_red or v < 0) else "34,197,94"
        return f"background-color: rgba({rgb},{a:.2f})"

    return pd.DataFrame([[cell(v) for v in row] for row in arr], index=df.index, columns=df.columns)


def highlight_best(sty, df: pd.DataFrame):
    """Mark the winning cell of each criterion column."""
    green = "rgba(34,197,94,0.40)"
    up = [c for c in ["Maximax", "Maximin", "EMV"] if c in df.columns]
    if up:
        sty = sty.highlight_max(subset=up, color=green)
    if "Max Regret" in df.columns:
        sty = sty.highlight_min(subset=["Max Regret"], color=green)
    return sty


def risk_level(p: float):
    """(label, colour) from the probability of loss."""
    if p < 0.05:
        return "Low", "#16a34a"
    if p < 0.20:
        return "Medium", "#d97706"
    return "High", "#dc2626"


def badge(text: str, color: str) -> str:
    return (f'<span style="background:{color};color:#fff;padding:2px 11px;border-radius:999px;'
            f'font-size:.78rem;font-weight:700">{html.escape(text)}</span>')

# ----------------------------------------------------------------------------
# Default example data (Moka House). Everything here can be edited in the UI.
# ----------------------------------------------------------------------------
DEFAULT_COMPANY_TEXT = (
    "Moka House is a hypothetical mid-sized cafe chain with four branches in Cairo "
    "that plans to expand into Alexandria. All figures are team estimates based on "
    "local rent listings and market benchmarks."
)
DEFAULT_PROBLEM_TEXT = (
    "Moka House plans to open its first branch in Alexandria with a limited budget. "
    "Demand is uncertain and is affected by economic conditions and inflation. A large "
    "branch in a prime area can bring high revenue, but its rent and fixed costs are very "
    "high; a smaller or takeaway branch costs less to run but has lower profit potential."
)
DEFAULT_OBJECTIVE = (
    "Choose the branch option that maximizes expected annual profit while keeping "
    "financial risk at a reasonable level."
)

ALT_COLS = ["Alternative", "Initial investment", "Life (years)", "Fixed costs per year",
            "Variable cost (%)", "Quality (1-10)"]
MC_COLS = ["Revenue min", "Revenue most likely", "Revenue max",
           "Fixed cost SD (%)", "Variable cost +/- (pts)"]


def default_alternatives() -> pd.DataFrame:
    fin, _, _ = da.moka_house_example()
    return pd.DataFrame({
        "Alternative": list(fin.index),
        "Initial investment": fin["investment"].to_numpy(float),
        "Life (years)": fin["life_years"].to_numpy(float),
        "Fixed costs per year": fin["fixed_costs"].to_numpy(float),
        "Variable cost (%)": np.round(fin["variable_cost_pct"].to_numpy(float) * 100, 6),
        "Quality (1-10)": [9.0, 7.0, 6.0],
    })


def default_scenarios() -> pd.DataFrame:
    _, _, probs = da.moka_house_example()
    return pd.DataFrame({"Scenario": list(probs.index),
                         "Probability (%)": np.round(probs.to_numpy(float) * 100, 6)})


def default_revenue() -> pd.DataFrame:
    _, revenue, _ = da.moka_house_example()
    return revenue.astype(float)


def default_mc_table() -> pd.DataFrame:
    p = mc.moka_house_params()
    return pd.DataFrame({
        "Revenue min": p["rev_min"], "Revenue most likely": p["rev_mode"],
        "Revenue max": p["rev_max"], "Fixed cost SD (%)": p["fixed_sd_pct"] * 100,
        "Variable cost +/- (pts)": p["var_range"] * 100,
    }).astype(float)


def init_state():
    ss = st.session_state
    ss.setdefault("rv", 0)  # reset counter: new value -> editors reload their defaults
    if "revenue" not in ss:
        ss["revenue"] = default_revenue()
    if "mc_table" not in ss:
        ss["mc_table"] = default_mc_table()
    ss.setdefault("mc_version", 0)


init_state()
rv = st.session_state["rv"]

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def card(title, value, sub="", accent="#3B82F6"):
    st.markdown(
        f'<div class="card" style="border-left-color:{accent}"><div class="t">{html.escape(str(title))}</div>'
        f'<div class="v">{html.escape(str(value))}</div>'
        f'<div class="s">{html.escape(str(sub))}</div></div>',
        unsafe_allow_html=True,
    )


def style_money(df: pd.DataFrame, fmt="{:,.0f}", color_negative=True):
    sty = df.style.format(fmt)
    if color_negative:
        def neg(v):
            return "color: #d62728; font-weight: 600" if isinstance(v, (int, float, np.number)) and v < 0 else ""
        sty = sty.map(neg) if hasattr(sty, "map") else sty.applymap(neg)
    return sty


def clean_table(df: pd.DataFrame, name_col: str) -> pd.DataFrame:
    """Drop empty rows (e.g. a row the user just added) and tidy the names."""
    df = df.copy()
    df = df[df[name_col].notna()]
    df[name_col] = df[name_col].astype(str).str.strip()
    df = df[df[name_col] != ""]
    return df.reset_index(drop=True)


def derive_mc_table(names, revenue: pd.DataFrame, probs: pd.Series) -> pd.DataFrame:
    """Reasonable Monte Carlo ranges built from the revenue table."""
    most_likely = probs.idxmax()
    out = pd.DataFrame(index=list(names))
    out["Revenue min"] = revenue.min(axis=1) * 0.85
    out["Revenue most likely"] = revenue[most_likely]
    out["Revenue max"] = revenue.max(axis=1) * 1.10
    out["Fixed cost SD (%)"] = 8.0
    out["Variable cost +/- (pts)"] = 5.0
    return out.astype(float)


def build_mc_params(fin: pd.DataFrame, mc_table: pd.DataFrame) -> pd.DataFrame:
    p = pd.DataFrame(index=fin.index)
    p["rev_min"] = mc_table["Revenue min"]
    p["rev_mode"] = mc_table["Revenue most likely"]
    p["rev_max"] = mc_table["Revenue max"]
    p["fixed_mean"] = fin["fixed_costs"]
    p["fixed_sd_pct"] = mc_table["Fixed cost SD (%)"] / 100
    p["var_base"] = fin["variable_cost_pct"]
    p["var_range"] = mc_table["Variable cost +/- (pts)"] / 100
    p["depreciation"] = fin["investment"] / fin["life_years"]
    return p


def winners_text(names) -> str:
    return " / ".join(names)


def norm_score(s: pd.Series, higher_better: bool = True) -> pd.Series:
    """Min-Max normalization scaled to 0-100."""
    s = s.astype(float)
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or np.isclose(hi, lo):
        return pd.Series(100.0, index=s.index)
    return ((s - lo) / (hi - lo) * 100.0) if higher_better else ((hi - s) / (hi - lo) * 100.0)


def compute_weighted_scores(fin: pd.DataFrame, emv: pd.Series, summ: pd.DataFrame,
                            payback: pd.Series, quality: pd.Series, weights: dict) -> pd.DataFrame:
    """Compute normalized multi-criteria scores (0-100) and final weighted ranking."""
    w_sum = sum(weights.values()) or 1.0
    w = {k: v / w_sum for k, v in weights.items()}

    total_cost = fin["investment"] + fin["fixed_costs"]
    pb_filled = payback.fillna(payback.max() * 1.5 if payback.notna().any() else 10.0)

    df = pd.DataFrame({
        "Profit Score": norm_score(emv, True),
        "Risk Score": norm_score(summ["P(Loss)"], False),
        "Cost Score": norm_score(total_cost, False),
        "Time Score": norm_score(pb_filled, False),
        "Quality Score": norm_score(quality.fillna(5.0), True),
    }, index=fin.index)

    df["Weighted Score"] = (
        df["Profit Score"] * w["Profit"]
        + df["Risk Score"] * w["Risk"]
        + df["Cost Score"] * w["Cost"]
        + df["Time Score"] * w["Time"]
        + df["Quality Score"] * w["Quality"]
    )
    return df.sort_values("Weighted Score", ascending=False)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
n_iter = int(st.session_state.get(f"iter_{rv}", 1000))   # الـ widget نفسه جوه تاب Monte Carlo
st.sidebar.title("⚙️ Settings")
company = st.sidebar.text_input("Company name", value="Moka House", key=f"company_{rv}")
unit = st.sidebar.text_input("Currency / unit", value="EGP thousands per year", key=f"unit_{rv}")

if st.sidebar.button("↺ Reset to the example data"):
    st.session_state["rv"] = rv + 1
    for k in ["revenue", "mc_table"]:
        st.session_state.pop(k, None)
    init_state()
    st.rerun()
st.sidebar.markdown("---")
st.sidebar.caption("Decision Support System project 2026-2027. Results support a decision; "
                   "they do not guarantee outcomes.")

st.markdown(
    f"""
<div class="hero">
  <span class="tag">DECISION SUPPORT SYSTEM</span>
  <h1>{html.escape(company)}: where should we open the Alexandria branch?</h1>
  <p>Compare branch options under uncertainty with <b>Decision Analysis</b> and <b>Monte Carlo Simulation</b>.</p>
  <div class="chips"><span>Payoff Table</span><span>EMV</span><span>Minimax Regret</span>
  <span>Monte Carlo</span><span>Sensitivity</span><span>Weighted Criteria</span></div>
</div>
""",
    unsafe_allow_html=True,
)
kpi_slot = st.container()  # filled with live KPIs once the results are computed

tab_problem, tab_input, tab_da, tab_mc, tab_result = st.tabs([
    "PROBLEM DEFINITION", " DATA INPUT ", " DECISION ANALYSIS",
    " MONTE CARLO", " RESULTS & RECOMMENDATION ",
])

# ============================================================================
# TAB 2: DATA INPUT  (filled first, because the other tabs use its output)
# ============================================================================
errors = []
ctx = None

with tab_input:
    st.subheader("B. Data Input")
    st.caption("Everything here is editable. Use the table's bottom row to add alternatives or "
               "scenarios, and select a row and press Delete to remove one. "
               "The other tabs update automatically.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Alternatives** (cost & quality inputs)")
        alts_raw = st.data_editor(
            default_alternatives(), key=f"alts_{rv}", num_rows="dynamic", hide_index=True,
            column_config={
                "Alternative": st.column_config.TextColumn("Alternative", required=True),
                "Initial investment": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
                "Life (years)": st.column_config.NumberColumn(min_value=1.0, format="%.0f"),
                "Fixed costs per year": st.column_config.NumberColumn(
                    min_value=0.0, format="%.0f", help="Rent + salaries + utilities"),
                "Variable cost (%)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=100.0, format="%.1f",
                    help="Percentage of revenue (ingredients, packaging, delivery commissions)"),
                "Quality (1-10)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=10.0, format="%.0f",
                    help="Location appeal / brand visibility (used in weighted score)"),
            },
        )
    with right:
        st.markdown("**Market scenarios** (probabilities)")
        scen_raw = st.data_editor(
            default_scenarios(), key=f"scen_{rv}", num_rows="dynamic", hide_index=True,
            column_config={
                "Scenario": st.column_config.TextColumn("Scenario", required=True),
                "Probability (%)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=100.0, format="%.1f"),
            },
        )

    alts = clean_table(alts_raw, "Alternative")
    scen = clean_table(scen_raw, "Scenario")

    # ---- validation of the two tables ----
    if len(alts) < 2:
        errors.append("Add at least 2 alternatives.")
    if alts["Alternative"].duplicated().any():
        errors.append("Alternative names must be unique.")
    if alts[["Initial investment", "Life (years)", "Fixed costs per year", "Variable cost (%)"]].isnull().any().any():
        errors.append("Fill every cell in the alternatives table (Quality is optional).")
    if len(scen) < 2:
        errors.append("Add at least 2 scenarios.")
    if scen["Scenario"].duplicated().any():
        errors.append("Scenario names must be unique.")
    if scen["Probability (%)"].isnull().any():
        errors.append("Fill every scenario probability.")
    else:
        total = float(scen["Probability (%)"].sum())
        if abs(total - 100) <= 0.001:
            with right:
                st.success(f"Probabilities sum to {total:.1f}% ✔")
        else:
            errors.append(f"Scenario probabilities must sum to 100% (now {total:.1f}%).")

    # ---- revenue table + Monte Carlo ranges (only when the structure is valid) ----
    if not errors:
        names = list(alts["Alternative"])
        scen_names = list(scen["Scenario"])
        probs = pd.Series(scen["Probability (%)"].to_numpy(float) / 100, index=scen_names)
        probs = probs / probs.sum()

        fin = pd.DataFrame({
            "investment": alts["Initial investment"].to_numpy(float),
            "life_years": alts["Life (years)"].to_numpy(float),
            "fixed_costs": alts["Fixed costs per year"].to_numpy(float),
            "variable_cost_pct": alts["Variable cost (%)"].to_numpy(float) / 100,
        }, index=names)
        quality = pd.Series(alts["Quality (1-10)"].to_numpy(float), index=names)

        if (fin["life_years"] <= 0).any():
            errors.append("Life (years) must be greater than 0.")

        # Revenue table: rows = alternatives, columns = scenarios
        prev = st.session_state["revenue"]
        if prev.shape == (len(names), len(scen_names)):
            base = prev.copy()                       # same size: keep values even if names changed
            base.index, base.columns = names, scen_names
        else:
            base = prev.reindex(index=names, columns=scen_names).fillna(0.0)
        base = base.astype(float)

        st.markdown(f"**Revenue per scenario** ({unit})")
        sig = abs(hash((tuple(names), tuple(scen_names))))
        revenue = st.data_editor(base, key=f"rev_{rv}_{sig}")
        revenue = revenue.astype(float)
        st.session_state["revenue"] = revenue
        if revenue.isnull().any().any():
            errors.append("Fill every cell in the revenue table.")
        elif (revenue < 0).any().any():
            errors.append("Revenue cannot be negative.")

        # Monte Carlo ranges
        st.markdown("**Monte Carlo ranges** (used only by technique 2)")
        prev_mc = st.session_state["mc_table"]
        if len(prev_mc) == len(names):
            mc_base = prev_mc.copy()
            mc_base.index = names
        else:
            mc_base = derive_mc_table(names, revenue.fillna(0.0), probs)
        mc_base = mc_base.astype(float)

        mc_key = f"mc_{rv}_{st.session_state['mc_version']}_{abs(hash(tuple(names)))}"
        mc_table = st.data_editor(
            mc_base, key=mc_key,
            column_config={
                "Revenue min": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
                "Revenue most likely": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
                "Revenue max": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
                "Fixed cost SD (%)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=100.0, format="%.1f",
                    help="Standard deviation of fixed costs as % of their mean (rent / inflation)"),
                "Variable cost +/- (pts)": st.column_config.NumberColumn(
                    min_value=0.0, max_value=50.0, format="%.1f",
                    help="Variable cost % fluctuates uniformly within +/- this many points"),
            },
        )
        mc_table = mc_table.astype(float)
        st.session_state["mc_table"] = mc_table
        if st.button("Re-derive Monte Carlo ranges from the revenue table"):
            st.session_state["mc_table"] = derive_mc_table(names, revenue.fillna(0.0), probs)
            st.session_state["mc_version"] += 1
            st.rerun()

        if not errors:
            mc_params = build_mc_params(fin, mc_table)
            errors.extend(mc.validate_params(mc_params, n_iter))
            payoff = da.build_payoff_table(fin, revenue)
            errors.extend(da.validate_inputs(payoff, probs))
            if not errors:
                ctx = {"fin": fin, "revenue": revenue, "probs": probs, "payoff": payoff,
                       "mc_params": mc_params, "quality": quality, "names": names}

    if errors:
        for e in errors:
            st.error(e)
    else:
        st.success("Inputs are valid. Open the next tabs to see the results.")

NEED_FIX = "Fix the inputs in the **✏️ Data Input** tab first."

# ============================================================================
# TAB 1: PROBLEM DEFINITION
# ============================================================================
with tab_problem:
    st.subheader("A. Problem Definition")
    st.markdown("**Company**")
    st.text_area("company_text", value=DEFAULT_COMPANY_TEXT, key=f"ctext_{rv}",
                 label_visibility="collapsed", height=90)
    st.markdown("**Business problem**")
    st.text_area("problem_text", value=DEFAULT_PROBLEM_TEXT, key=f"ptext_{rv}",
                 label_visibility="collapsed", height=120)
    st.markdown("**Objective**")
    st.text_area("objective_text", value=DEFAULT_OBJECTIVE, key=f"otext_{rv}",
                 label_visibility="collapsed", height=70)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Available alternatives**")
        if ctx is None:
            st.info(NEED_FIX)
        else:
            show = ctx["fin"].rename(columns={
                "investment": "Initial investment", "life_years": "Life (years)",
                "fixed_costs": "Fixed costs / year", "variable_cost_pct": "Variable cost"})
            st.dataframe(show.style.format({"Initial investment": "{:,.0f}", "Life (years)": "{:.0f}",
                                            "Fixed costs / year": "{:,.0f}", "Variable cost": "{:.0%}"}))
    with c2:
        st.markdown("**Market scenarios (states of nature)**")
        if ctx is None:
            st.info(NEED_FIX)
        else:
            st.dataframe(ctx["probs"].rename("Probability").to_frame().style.format("{:.0%}"))

    with st.expander("How to use this system"):
        st.markdown(
            "1. **Data Input**: edit alternatives, scenario probabilities, revenues and the Monte Carlo ranges.\n"
            "2. **Decision Analysis**: payoff table, Maximax, Maximin, Minimax Regret, EMV and a sensitivity slider.\n"
            "3. **Monte Carlo**: thousands of random trials showing the profit distribution and the risk of loss.\n"
            "4. **Results & Recommendation**: both techniques compared, with a weighted multi-criteria recommendation.\n\n"
            "The tool works for any decision problem: change the names and numbers, "
            "add or remove alternatives and scenarios, and adjust criteria weights in the sidebar."
        )

# ============================================================================
# TAB 3: DECISION ANALYSIS (technique 1)
# ============================================================================
da_res = None
with tab_da:
    st.subheader("C1. Decision Analysis under Uncertainty & Risk")
    if ctx is None:
        st.warning(NEED_FIX)
    else:
        payoff, probs, fin = ctx["payoff"], ctx["probs"], ctx["fin"]
        da_res = da.analyze(payoff, probs)

        st.markdown(f"**Payoff table**: annual profit ({unit})")
        st.caption("Profit = Revenue × (1 − Variable cost %) − Fixed costs − Annual depreciation")
        shown = payoff.copy()
        shown.loc["Probability"] = probs
        st.dataframe(shown.style.format("{:,.0f}", subset=pd.IndexSlice[payoff.index, :])
                          .format("{:.0%}", subset=pd.IndexSlice[["Probability"], :])
                          .apply(heat, axis=None, subset=pd.IndexSlice[payoff.index, :]))

        st.markdown("**Best alternative by each criterion**")
        cols = st.columns(4)
        for col, (crit, w) in zip(cols, da_res["best"].items()):
            with col:
                val = da_res["best_value"][crit]
                sub = f"Max regret = {val:,.0f}" if crit == "Minimax Regret" else f"Value = {val:,.0f}"
                card(crit, winners_text(w), sub)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Criteria summary**")
            st.dataframe(highlight_best(style_money(da_res["summary"]), da_res["summary"]))
        with c2:
            st.markdown("**Regret (opportunity loss) table**")
            st.dataframe(da_res["regret"].style.format("{:,.0f}").apply(lambda d: heat(d, only_red=True), axis=None))

        emv_df = pd.DataFrame({"Alternative": da_res["summary"].index,
                               "EMV": da_res["summary"]["EMV"].to_numpy()})
        long = (payoff.rename_axis("Alternative").reset_index()
                .melt(id_vars="Alternative", var_name="Scenario", value_name="Profit"))
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Expected Monetary Value (EMV)**")
            chart = alt.Chart(emv_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("Alternative:N", axis=alt.Axis(labelAngle=0, labelLimit=140), title=None),
                y=alt.Y("EMV:Q", title="EMV"),
                color=alt.Color("Alternative:N", scale=SCALE, legend=None),
                tooltip=["Alternative", alt.Tooltip("EMV:Q", format=",.0f")],
            ).properties(width="container", height=300)
            labels = alt.Chart(emv_df).mark_text(dy=-8, fontWeight="bold").encode(
                x="Alternative:N", y="EMV:Q", text=alt.Text("EMV:Q", format=",.0f"))
            show_chart(alt.layer(chart, labels).properties(width="container", height=300))
        with g2:
            st.markdown("**Profit by scenario**")
            chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("Alternative:N", axis=None),
                y=alt.Y("Profit:Q"),
                color=alt.Color("Alternative:N", scale=SCALE),
                column=alt.Column("Scenario:N"),
                tooltip=["Alternative", "Scenario", alt.Tooltip("Profit:Q", format=",.0f")],
            ).properties(width=90, height=300)
            show_chart(chart)

        st.markdown("**Payback period**")
        payback = da.payback_period(fin, da_res["summary"]["EMV"])
        pb = pd.DataFrame({
            "Initial investment": fin["investment"],
            "Expected annual profit (EMV)": da_res["summary"]["EMV"],
            "Payback (years)": payback.map(lambda v: "Never" if pd.isna(v) else f"{v:.1f}"),
        })
        st.dataframe(pb.style.format({"Initial investment": "{:,.0f}",
                                      "Expected annual profit (EMV)": "{:,.0f}"}))
        st.caption("Payback = Investment ÷ (Expected annual profit + Annual depreciation). "
                   "Depreciation is added back because it is not a cash outflow.")

        # ---- sensitivity analysis ----
        st.markdown("### Sensitivity analysis")
        s1, s2 = st.columns([1, 2])
        with s1:
            scen_pick = st.selectbox("Scenario to change", list(probs.index), key=f"sens_scn_{rv}")
            current = int(round(probs[scen_pick] * 100))
            p_pct = st.slider(f"Probability of '{scen_pick}' (%)", 0, 100, current, key=f"sens_p_{rv}_{scen_pick}")
        sens = da.sensitivity_emv(payoff, probs, scen_pick, steps=101)
        pcol = sens.columns[0]
        sens = sens.rename(columns={pcol: "Probability"})
        row = sens.iloc[p_pct]
        with s1:
            st.caption("The other scenarios keep their relative proportions.")
            card("Best alternative (EMV)", row["Best"], f"at P({scen_pick}) = {p_pct}%")
            bps = da.breakpoints(sens)
            if bps:
                st.markdown("**The best alternative changes at:**")
                for pval, who in bps:
                    st.markdown(f"- {pval:.0%}: **{who}** becomes best")
            else:
                st.markdown("The best alternative does not change for any probability.")
        with s2:
            long_s = sens.melt(id_vars=["Probability", "Best"], var_name="Alternative", value_name="EMV")
            line = alt.Chart(long_s).mark_line().encode(
                x=alt.X("Probability:Q", axis=alt.Axis(format="%"), title=f"Probability of '{scen_pick}'"),
                y=alt.Y("EMV:Q", title="EMV"),
                color=alt.Color("Alternative:N", scale=SCALE),
                tooltip=["Alternative", alt.Tooltip("Probability:Q", format=".0%"),
                         alt.Tooltip("EMV:Q", format=",.0f")],
            )
            rule = alt.Chart(pd.DataFrame({"Probability": [p_pct / 100]})).mark_rule(
                color="gray", strokeDash=[5, 5]).encode(x="Probability:Q")
            show_chart(alt.layer(line, rule).properties(width="container", height=320))

        with st.expander("How the algorithms work"):
            st.markdown(
                "- **Maximax (optimistic):** take the best payoff of every alternative, choose the largest.\n"
                "- **Maximin (pessimistic):** take the worst payoff of every alternative, choose the largest of those.\n"
                "- **EMV:** Σ (probability × payoff) for each alternative, choose the largest.\n"
                "- **Minimax Regret:** regret = best payoff in the scenario − this payoff. "
                "Take each alternative's largest regret, choose the smallest.\n"
                "- **Sensitivity:** change one scenario's probability from 0% to 100% and recompute the EMV."
            )

# ============================================================================
# TAB 4: MONTE CARLO (technique 2)
# ============================================================================
mc_res = None
with tab_mc:
    st.subheader("C2. Monte Carlo Simulation")
    with st.container(border=True):
        st.markdown("**Simulation settings**")
        n_iter = int(st.number_input("Number of iterations", min_value=100, max_value=200000,
                                     value=1000, step=100, key=f"iter_{rv}"))
        seed = int(st.number_input("Random seed", min_value=0, max_value=999999,
                                   value=42, step=1, key=f"seed_{rv}"))
        st.caption("Same seed = same results every run.")
    if ctx is None:
        st.warning(NEED_FIX)
    else:
        mc_res = mc.run(ctx["mc_params"], n_iter=n_iter, seed=seed)
        profits, summ = mc_res["profits"], mc_res["summary"]
        st.caption(f"{n_iter:,} random trials per alternative (seed {seed}). Each trial draws revenue, "
                   "fixed costs and variable-cost % from probability distributions.")

        st.markdown("**Best alternative by each measure**")
        items = list(mc_res["best"].items())
        cols = st.columns(len(items))
        for col, (label, w) in zip(cols, items):
            with col:
                card(label, winners_text(w))

        st.markdown(f"**Simulation statistics** ({unit})")
        fmt = {c: "{:,.0f}" for c in summ.columns}
        fmt["P(Loss)"] = "{:.1%}"
        st.dataframe(summ.style.format(fmt))
        badges = "  &nbsp;·&nbsp;  ".join(
            f"{html.escape(str(n))} {badge(*risk_level(p))}" for n, p in summ["P(Loss)"].items())
        st.markdown("**Risk level** (by probability of loss: below 5% low, below 20% medium): " + badges,
                    unsafe_allow_html=True)

        long_p = profits.melt(var_name="Alternative", value_name="Profit")
        st.markdown("**Profit distribution (histogram)**")
        mode = st.radio("Histogram layout", ["Overlay", "Separate"], horizontal=True, key=f"hist_{rv}")
        zero = alt.Chart(pd.DataFrame({"Profit": [0]})).mark_rule(
            color="red", strokeDash=[5, 5]).encode(x="Profit:Q")
        if mode == "Overlay":
            hist = alt.Chart(long_p).mark_bar(opacity=0.55).encode(
                x=alt.X("Profit:Q", bin=alt.Bin(maxbins=40), title=f"Annual profit ({unit})"),
                y=alt.Y("count()", stack=None, title="Frequency"),
                color=alt.Color("Alternative:N", scale=SCALE),
            )
            show_chart(alt.layer(hist, zero).properties(width="container", height=340))
            st.caption("The red dashed line marks zero profit: everything to its left is a loss.")
        else:
            names_ = list(profits.columns)
            per_row = 3
            for i in range(0, len(names_), per_row):
                cols = st.columns(per_row)
                for col, name in zip(cols, names_[i:i + per_row]):
                    with col:
                        sub = long_p[long_p["Alternative"] == name]
                        hist = alt.Chart(sub).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                            x=alt.X("Profit:Q", bin=alt.Bin(maxbins=30), title="Annual profit"),
                            y=alt.Y("count()", title="Frequency"),
                        )
                        st.markdown(f"*{name}*")
                        show_chart(alt.layer(hist, zero).properties(width="container", height=220))

        b1, b2 = st.columns(2)
        with b1:
            st.markdown("**Box plot of profits**")
            box = alt.Chart(long_p).mark_boxplot(extent="min-max").encode(
                x=alt.X("Alternative:N", axis=alt.Axis(labelAngle=0, labelLimit=140), title=None),
                y=alt.Y("Profit:Q", title="Annual profit"),
                color=alt.Color("Alternative:N", scale=SCALE, legend=None),
            ).properties(width="container", height=320)
            show_chart(box)
        with b2:
            st.markdown("**Probability of loss**")
            pl = pd.DataFrame({"Alternative": summ.index, "PLoss": summ["P(Loss)"].to_numpy()})
            bar = alt.Chart(pl).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("Alternative:N", axis=alt.Axis(labelAngle=0, labelLimit=140), title=None),
                y=alt.Y("PLoss:Q", axis=alt.Axis(format="%"), title="P(Profit < 0)"),
                color=alt.Color("Alternative:N", scale=SCALE, legend=None),
                tooltip=["Alternative", alt.Tooltip("PLoss:Q", format=".1%")],
            ).properties(width="container", height=320)
            bar_labels = alt.Chart(pl).mark_text(dy=-8, fontWeight="bold").encode(
                x="Alternative:N", y="PLoss:Q", text=alt.Text("PLoss:Q", format=".0%"))
            show_chart(alt.layer(bar, bar_labels).properties(width="container", height=320))

        st.download_button("⬇ Download simulated profits (CSV)",
                           data=profits.to_csv(index=False).encode("utf-8"),
                           file_name="monte_carlo_profits.csv", mime="text/csv")

        with st.expander("How the algorithm works"):
            st.markdown(
                "For every alternative and every trial:\n"
                "1. **Revenue** ~ Triangular(min, most likely, max)\n"
                "2. **Fixed costs** ~ Normal(mean, SD = SD% × mean), never below zero\n"
                "3. **Variable cost %** ~ Uniform(base − range, base + range)\n"
                "4. **Profit** = Revenue × (1 − Variable cost %) − Fixed costs − Annual depreciation\n\n"
                "After all trials we compute the mean, standard deviation, the 5th percentile (VaR: only 5% of "
                "trials are worse) and the **probability of loss** = share of trials with profit < 0."
            )

# ============================================================================
# TAB 5: RESULTS & RECOMMENDATION
# ============================================================================
with tab_result:
    st.subheader("D. Results & Recommendation")
    with st.expander(" Criteria weights (how much each criterion matters)"):
        w_profit = st.slider("Profit weight", 0, 100, 35, 5, key=f"w_profit_{rv}")
        w_risk = st.slider("Risk weight", 0, 100, 30, 5, key=f"w_risk_{rv}")
        w_cost = st.slider("Cost weight", 0, 100, 15, 5, key=f"w_cost_{rv}")
        w_time = st.slider("Payback time weight", 0, 100, 10, 5, key=f"w_time_{rv}")
        w_qual = st.slider("Quality weight", 0, 100, 10, 5, key=f"w_qual_{rv}")
        total_w = w_profit + w_risk + w_cost + w_time + w_qual
        if total_w != 100:
            st.warning(f"Weights sum to {total_w}% (auto-normalized to 100%).")
        else:
            st.success("Weights sum to 100% ✔")
    if ctx is None or da_res is None or mc_res is None:
        st.warning(NEED_FIX)
        with kpi_slot:
            st.warning("Some inputs are invalid. Open the **✏️ Data Input** tab to fix them.")
    else:
        names = ctx["names"]
        summ = mc_res["summary"]
        emv = da_res["summary"]["EMV"]
        payback = da.payback_period(ctx["fin"], emv)

        weights = {"Profit": w_profit, "Risk": w_risk, "Cost": w_cost, "Time": w_time, "Quality": w_qual}
        w_df = compute_weighted_scores(ctx["fin"], emv, summ, payback, ctx["quality"], weights)
        rec = w_df.index[0]
        rec_score = w_df.loc[rec, "Weighted Score"]

        # ---- votes across the 8 criteria (4 + 4) ----
        votes = {n: [] for n in names}
        for crit, w in da_res["best"].items():
            for n in w:
                votes[n].append(f"{crit} (Decision Analysis)")
        for crit, w in mc_res["best"].items():
            for n in w:
                votes[n].append(f"{crit} (Monte Carlo)")
        total_crit = len(da_res["best"]) + len(mc_res["best"])

        st.markdown(
            f'<div class="rec"><div class="l">RECOMMENDED DECISION</div>'
            f'<div class="n">{html.escape(rec)}</div>'
            f'<div class="u">Weighted Score: {rec_score:.1f} / 100 · Wins {len(votes[rec])} of {total_crit} individual criteria</div></div>',
            unsafe_allow_html=True)

        with kpi_slot:
            k1, k2, k3, k4 = st.columns(4)
            lvl, lvl_color = risk_level(summ.loc[rec, "P(Loss)"])
            with k1:
                card("Recommended", rec, f"Score: {rec_score:.1f}/100 ({len(votes[rec])}/{total_crit} criteria)", "#10B981")
            with k2:
                card("Expected profit (EMV)", f"{emv[rec]:,.0f}", unit, "#3B82F6")
            with k3:
                card("Probability of loss", f"{summ.loc[rec, 'P(Loss)']:.1%}", f"Risk level: {lvl}", lvl_color)
            with k4:
                card("Model size", f"{len(names)} alternatives × {len(ctx['probs'])} scenarios",
                     f"{n_iter:,} simulation trials", "#A855F7")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            card("EMV (Decision Analysis)", f"{emv[rec]:,.0f}", unit)
        with c2:
            card("Mean profit (Monte Carlo)", f"{summ.loc[rec, 'Mean Profit']:,.0f}",
                 f"Std dev {summ.loc[rec, 'Std Dev']:,.0f}")
        with c3:
            card("Probability of loss", f"{summ.loc[rec, 'P(Loss)']:.1%}",
                 f"5th percentile {summ.loc[rec, '5th Percentile (VaR)']:,.0f}")
        with c4:
            pb = payback[rec]
            card("Payback period", "Never" if pd.isna(pb) else f"{pb:.1f} years")

        st.progress(min(max(rec_score / 100.0, 0.0), 1.0))
        st.markdown(f"**Why?** It ranks #1 with a weighted score of **{rec_score:.1f} / 100** and wins **{len(votes[rec])} of {total_crit}** criteria across the two techniques:")
        if votes[rec]:
            st.markdown("\n".join(f"- {v}" for v in votes[rec]))
        else:
            st.markdown("- It achieves the best weighted balance across Profit, Risk, Cost, Payback Time, and Quality.")

        emv_best = da_res["best"]["EMV"]
        mc_best = mc_res["best"]["Highest mean profit"]
        if set(emv_best) != set(mc_best):
            st.info(f"The two techniques disagree on expected profit: Decision Analysis (EMV) favours "
                    f"**{winners_text(emv_best)}**, while the simulation favours **{winners_text(mc_best)}**. "
                    "The simulation lets revenue and costs vary continuously instead of using only the fixed "
                    "scenarios, so it also shows how risky each option really is.")
        if summ.loc[rec, "P(Loss)"] > 0.20:
            st.warning(f"Caution: the recommended option still has a {summ.loc[rec, 'P(Loss)']:.0%} chance of a loss.")

        st.markdown("### Weighted Multi-Criteria Ranking")
        st.dataframe(w_df.style.format("{:.1f}").highlight_max(subset=["Weighted Score"], color="rgba(34,197,94,0.40)"))
        st.caption(f"Weights applied — Profit: {w_profit}%, Risk: {w_risk}%, Cost: {w_cost}%, Payback time: {w_time}%, Quality: {w_qual}%.")

        st.markdown("### Criteria scoreboard")
        short = {"Highest mean profit": "Highest mean", "Lowest probability of loss": "Lowest P(loss)",
                 "Best 5th percentile (smallest downside)": "Best 5th pct",
                 "Lowest std dev (most stable)": "Lowest std dev"}
        board = pd.DataFrame("", index=names, columns=[f"DA · {c}" for c in da_res["best"]]
                             + [f"MC · {short.get(c, c)}" for c in mc_res["best"]])
        for c, w in da_res["best"].items():
            for n in w:
                board.loc[n, f"DA · {c}"] = "🏆"
        for c, w in mc_res["best"].items():
            for n in w:
                board.loc[n, f"MC · {short.get(c, c)}"] = "🏆"
        st.dataframe(board)
        st.caption("DA = Decision Analysis, MC = Monte Carlo. 🏆 marks the winner of each criterion.")

        st.markdown("### Comparison between the two techniques")
        comp = mc.compare_with_emv(summ, emv)
        st.dataframe(style_money(comp))
        st.caption("Different values are expected: the EMV uses 3 fixed scenarios, "
                   "the simulation draws thousands of random outcomes.")

        master = pd.DataFrame({
            "Weighted Score": w_df.loc[names, "Weighted Score"],
            "EMV": emv,
            "Mean profit (MC)": summ["Mean Profit"],
            "Std dev": summ["Std Dev"],
            "P(Loss)": summ["P(Loss)"],
            "5th percentile": summ["5th Percentile (VaR)"],
            "Payback (years)": payback,
            "Quality (1-10)": ctx["quality"],
        })
        master["Risk level"] = summ["P(Loss)"].map(lambda p: risk_level(p)[0])
        st.markdown("### Summary of all alternatives")
        st.dataframe(master.style.format({
            "Weighted Score": "{:.1f}", "EMV": "{:,.0f}", "Mean profit (MC)": "{:,.0f}",
            "Std dev": "{:,.0f}", "P(Loss)": "{:.1%}", "5th percentile": "{:,.0f}",
            "Payback (years)": "{:.1f}", "Quality (1-10)": "{:.0f}"}, na_rep="-"))

        st.markdown("### Risk vs return")
        rr = pd.DataFrame({"Alternative": names, "Mean": summ["Mean Profit"].to_numpy(),
                           "StdDev": summ["Std Dev"].to_numpy(), "PLoss": summ["P(Loss)"].to_numpy()})
        pts = alt.Chart(rr).mark_circle(size=260).encode(
            x=alt.X("StdDev:Q", title="Risk: standard deviation of profit"),
            y=alt.Y("Mean:Q", title="Return: mean profit"),
            color=alt.Color("Alternative:N", scale=SCALE),
            tooltip=["Alternative", alt.Tooltip("Mean:Q", format=",.0f"),
                     alt.Tooltip("StdDev:Q", format=",.0f"), alt.Tooltip("PLoss:Q", format=".1%")],
        )
        labels = alt.Chart(rr).mark_text(dy=-16).encode(x="StdDev:Q", y="Mean:Q", text="Alternative:N")
        show_chart(alt.layer(pts, labels).properties(width="container", height=340))
        st.caption("Best options are high (more profit) and to the left (less risk).")

        st.download_button("⬇ Download summary (CSV)", data=master.to_csv().encode("utf-8"),
                           file_name="dss_summary.csv", mime="text/csv")

        with st.expander("Limitations"):
            st.markdown(
                "- All inputs are estimates; results are only as good as the assumptions.\n"
                "- Monte Carlo draws revenue and costs independently (no correlation between them).\n"
                "- Scenario probabilities are management judgement, not statistics.\n"
                "- Only one year of profit is analysed (no growth, discounting or taxes).\n"
                "- Criteria weights reflect subjective management priorities."
            )
