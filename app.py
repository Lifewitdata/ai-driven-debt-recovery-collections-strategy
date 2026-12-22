"""
AI-Driven Debt Recovery & Collections Strategy Optimisation - Streamlit Executive Dashboard
Run from this folder:  streamlit run app.py

The dashboard loads credit_card_clients.xls from the same folder,
rebuilds the behavioural features, scores every customer with
out-of-fold predictions (so no customer is scored by a model that
trained on them), and lets you change the strategy assumptions live.

Treatment assignment uses behaviour and balance only.
Sex, education, marriage and age are never used to target treatment.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

st.set_page_config(page_title="AI-Driven Debt Recovery & Collections Strategy Optimisation", layout="wide")

# ---------------- Premium animated theme ----------------
st.markdown("""
<style>
@keyframes heroGradient {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes fadeUp {from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}
@keyframes floatOrb {0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(-22px) scale(1.08)}}
@keyframes pulseDot {0%,100%{box-shadow:0 0 0 0 rgba(46,230,168,.55)}50%{box-shadow:0 0 0 10px rgba(46,230,168,0)}}
@keyframes barGrow {from{width:0}to{width:var(--w)}}
.stApp {background: radial-gradient(1100px 600px at 85% -10%, rgba(14,124,123,.35), transparent 60%),
        radial-gradient(900px 500px at -10% 20%, rgba(19,49,92,.65), transparent 60%),
        linear-gradient(160deg,#071426 0%,#0b2545 55%,#062a2a 100%); color:#eaf2ff;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,rgba(7,20,38,.97),rgba(10,42,52,.97)); border-right:1px solid rgba(255,255,255,.08);}
.hero {position:relative;overflow:hidden;border-radius:24px;padding:34px 38px;margin-bottom:20px;
  background:linear-gradient(120deg,#0b2545,#13315c,#0e7c7b,#7b2d8b,#0b2545);background-size:300% 300%;
  animation:heroGradient 14s ease infinite, fadeUp .8s ease both;box-shadow:0 24px 60px rgba(0,0,0,.45);}
.hero:before,.hero:after {content:"";position:absolute;border-radius:50%;background:rgba(255,255,255,.10);animation:floatOrb 7s ease-in-out infinite;}
.hero:before {width:260px;height:260px;right:-70px;top:-110px;}
.hero:after {width:170px;height:170px;right:180px;bottom:-110px;animation-delay:1.6s;}
.hero h1 {color:white;font-size:2.35rem;line-height:1.12;margin:6px 0 10px;position:relative;z-index:1;}
.hero p {color:#d7e7ff;font-size:1.02rem;max-width:920px;position:relative;z-index:1;}
.live-dot {display:inline-block;width:11px;height:11px;border-radius:50%;background:#2ee6a8;margin-right:8px;animation:pulseDot 1.8s infinite;}
.eyebrow {letter-spacing:.16em;text-transform:uppercase;font-size:.78rem;color:#9be7d8;font-weight:700;position:relative;z-index:1;}
.kpi-strip {display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:14px 0 6px;position:relative;z-index:1;}
.kpi-card {background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.16);border-radius:18px;padding:16px 18px;
  backdrop-filter:blur(8px);transition:transform .25s ease,background .25s ease;animation:fadeUp .9s ease both;}
.kpi-card:hover {transform:translateY(-6px) scale(1.02);background:rgba(255,255,255,.17);}
.kpi-label {font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:#bcd6ff;}
.kpi-value {font-size:1.65rem;font-weight:800;color:white;margin-top:4px;}
.seg-flow {display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:10px 0 18px;}
.seg-card {border-radius:18px;padding:16px;color:white;min-height:132px;transition:transform .25s ease;animation:fadeUp .8s ease both;
  box-shadow:0 16px 34px rgba(0,0,0,.32);}
.seg-card:hover {transform:translateY(-7px) rotate(-.4deg);}
.seg-name {font-weight:800;font-size:.92rem;line-height:1.25;min-height:44px;}
.seg-rate {font-size:1.7rem;font-weight:900;margin:6px 0 2px;}
.seg-meta {font-size:.82rem;opacity:.92;}
.seg-bar {height:8px;background:rgba(255,255,255,.25);border-radius:99px;overflow:hidden;margin-top:10px;}
.seg-fill {height:100%;background:white;border-radius:99px;animation:barGrow 1.4s ease both;}
div[data-testid="stMetric"] {background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);
  border-radius:18px;padding:16px;transition:transform .25s ease;animation:fadeUp .8s ease both;}
div[data-testid="stMetric"]:hover {transform:translateY(-5px);}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:rgba(255,255,255,.07);border-radius:14px 14px 0 0;padding:10px 16px;}
</style>
""", unsafe_allow_html=True)



PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

FEATURES = [
    "log_limit", "log_balance_1", "utilisation_1", "avg_utilisation",
    "max_utilisation", "utilisation_trend",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "max_delay", "months_delayed_1plus", "months_delayed_2plus",
    "delay_trend", "recent_delay_weighted",
    "payment_ratio_1", "avg_payment_ratio", "log_total_paid",
    "zero_payment_months", "zero_bill_months",
    "bill_trend_6m", "bill_volatility", "payment_volatility",
    "over_limit_flag", "no_balance_flag",
]

TREATMENTS = {
    "1 Healthy / self-cure likely": ("No collections contact; in-app autopay nudge", 5, 0.01),
    "2 High-utilisation revolver": ("Digital reminder + autopay / payment-date offer", 30, 0.04),
    "3 Recovered but fragile": ("Digital + SMS early reminder", 50, 0.06),
    "4 Early delinquency (1 month)": ("Digital + agent call for positive expected value", 180, 0.08),
    "5 Delinquent (2 months)": ("Agent call + payment-plan offer", 350, 0.10),
    "6 Severe delinquency (3+ months)": ("Intensive call + hardship / restructure review", 700, 0.12),
}


def add_features(df):
    df = df.copy()
    df["utilisation_1"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    df["avg_utilisation"] = df[BILL_COLS].mean(axis=1) / df["LIMIT_BAL"]
    df["max_utilisation"] = df[BILL_COLS].max(axis=1) / df["LIMIT_BAL"]
    df["utilisation_trend"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / df["LIMIT_BAL"]
    df["max_delay"] = df[PAY_COLS].max(axis=1)
    df["months_delayed_1plus"] = (df[PAY_COLS] >= 1).sum(axis=1)
    df["months_delayed_2plus"] = (df[PAY_COLS] >= 2).sum(axis=1)
    df["delay_trend"] = df["PAY_0"] - df["PAY_6"]
    df["recent_delay_weighted"] = df["PAY_0"] * 3 + df["PAY_2"] * 2 + df["PAY_3"]
    df["payment_ratio_1"] = (df["PAY_AMT1"] / df["BILL_AMT2"].replace(0, np.nan)).clip(0, 3)
    df["avg_payment_ratio"] = (
        df[PAY_AMT_COLS].sum(axis=1)
        / df[BILL_COLS].clip(lower=0).sum(axis=1).replace(0, np.nan)
    ).clip(0, 3)
    df["total_paid_6m"] = df[PAY_AMT_COLS].sum(axis=1)
    df["zero_payment_months"] = (df[PAY_AMT_COLS] == 0).sum(axis=1)
    df["zero_bill_months"] = (df[BILL_COLS] <= 0).sum(axis=1)
    df["bill_trend_6m"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    df["bill_volatility"] = df[BILL_COLS].std(axis=1)
    df["payment_volatility"] = df[PAY_AMT_COLS].std(axis=1)
    df["log_limit"] = np.log1p(df["LIMIT_BAL"])
    df["log_balance_1"] = np.log1p(df["BILL_AMT1"].clip(lower=0))
    df["log_total_paid"] = np.log1p(df["total_paid_6m"])
    df["balance_at_risk"] = df["BILL_AMT1"].clip(lower=0)
    df["over_limit_flag"] = (df["BILL_AMT1"] > df["LIMIT_BAL"]).astype(int)
    df["no_balance_flag"] = (df["BILL_AMT1"] <= 0).astype(int)
    for col in ["bill_trend_6m", "bill_volatility", "payment_volatility",
                "utilisation_1", "avg_utilisation", "max_utilisation", "utilisation_trend"]:
        lo, hi = df[col].quantile([0.001, 0.999])
        df[col] = df[col].clip(lo, hi)
    return df


def assign_segment(row):
    if row["PAY_0"] >= 3:
        return "6 Severe delinquency (3+ months)"
    if row["PAY_0"] == 2:
        return "5 Delinquent (2 months)"
    if row["PAY_0"] == 1:
        return "4 Early delinquency (1 month)"
    if row["max_delay"] >= 1:
        return "3 Recovered but fragile"
    if row["BILL_AMT1"] / row["LIMIT_BAL"] >= 0.8:
        return "2 High-utilisation revolver"
    return "1 Healthy / self-cure likely"


@st.cache_data(show_spinner="Loading data and scoring customers (out-of-fold)...")
def load_and_score():
    df = pd.read_excel("credit_card_clients.xls", header=1)
    df = df.rename(columns={"default payment next month": "default_next_month"})
    df = add_features(df)
    df["segment"] = df.apply(assign_segment, axis=1)

    # Honest holdout metrics for the model card
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["default_next_month"]
    )
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(train[FEATURES].fillna(-999), train["default_next_month"])
    p_test = model.predict_proba(test[FEATURES].fillna(-999))[:, 1]
    metrics = {
        "auc": roc_auc_score(test["default_next_month"], p_test),
        "pr_auc": average_precision_score(test["default_next_month"], p_test),
        "brier": brier_score_loss(test["default_next_month"], p_test),
    }

    # Out-of-fold score for every customer: the queue never uses in-sample scores
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    df["p_default"] = cross_val_predict(
        HistGradientBoostingClassifier(random_state=42),
        df[FEATURES].fillna(-999),
        df["default_next_month"],
        cv=cv,
        method="predict_proba",
    )[:, 1]
    df["repayment_propensity"] = 1 - df["p_default"]
    return df, metrics


df, metrics = load_and_score()

# ---------------- Sidebar: live strategy assumptions ----------------
st.sidebar.title("Strategy assumptions")
st.sidebar.caption(
    "These are scenario assumptions, not facts from the data. "
    "Change them and every financial number updates."
)
lgd = st.sidebar.slider("Loss given default (share of balance not recovered)", 0.2, 0.9, 0.6, 0.05)
uplift_multiplier = st.sidebar.slider("Treatment uplift multiplier (1.0 = notebook scenario)", 0.0, 2.0, 1.0, 0.1)
cost_multiplier = st.sidebar.slider("Contact cost multiplier", 0.5, 3.0, 1.0, 0.1)
capacity = st.sidebar.slider("Collections capacity (customers contacted)", 500, 15000, 3000, 500)

df["treatment"] = df["segment"].map(lambda s: TREATMENTS[s][0])
df["unit_cost"] = df["segment"].map(lambda s: TREATMENTS[s][1]) * cost_multiplier
df["assumed_relative_uplift"] = df["segment"].map(lambda s: TREATMENTS[s][2]) * uplift_multiplier
df["expected_loss"] = df["p_default"] * df["balance_at_risk"] * lgd
df["expected_gross_benefit"] = df["expected_loss"] * df["assumed_relative_uplift"]
df["expected_net_benefit"] = df["expected_gross_benefit"] - df["unit_cost"]

# Recommended queue: segments 2-6, positive expected net benefit, best value first
eligible = df[(df["segment"].str[0] != "1") & (df["expected_net_benefit"] > 0)].copy()
queue = eligible.nlargest(capacity, "expected_net_benefit").copy()
queue.insert(0, "queue_rank", range(1, len(queue) + 1))

st.markdown(f"""
<div class="hero">
  <div class="eyebrow"><span class="live-dot"></span>Strategy &amp; Operations · Live executive dashboard</div>
  <h1>AI-Driven Debt Recovery &amp;<br>Collections Strategy Optimisation</h1>
  <p>Who to contact, how intensively, and what it is worth. 30,000 credit card customers
  (Taiwan, Apr-Sep 2005 behaviour, Oct 2005 outcome) · Currency NT$ ·
  Behaviour and balance drive treatment - demographics never do.</p>
  <div class="kpi-strip">
    <div class="kpi-card"><div class="kpi-label">Customers</div><div class="kpi-value">{len(df):,}</div></div>
    <div class="kpi-card"><div class="kpi-label">Default next month</div><div class="kpi-value">{df['default_next_month'].mean():.2%}</div></div>
    <div class="kpi-card"><div class="kpi-label">Balance at risk</div><div class="kpi-value">NT${df['balance_at_risk'].sum()/1e6:,.0f}m</div></div>
    <div class="kpi-card"><div class="kpi-label">Model ROC AUC</div><div class="kpi-value">{metrics['auc']:.3f}</div></div>
    <div class="kpi-card"><div class="kpi-label">Queue net benefit</div><div class="kpi-value">NT${queue['expected_net_benefit'].sum()/1e6:,.2f}m</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

tab_exec, tab_seg, tab_queue, tab_sim, tab_ab, tab_rec = st.tabs(
    ["Executive overview", "Segments", "Priority queue", "Strategy simulator", "A/B test planner", "Recommendations"]
)

with tab_exec:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Default next month", f"{df['default_next_month'].mean():.2%}")
    c3.metric("September balance at risk", f"NT${df['balance_at_risk'].sum()/1e6:,.0f}m")
    c4.metric("Model ROC AUC (holdout)", f"{metrics['auc']:.3f}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Queue size (capacity)", f"{len(queue):,}")
    c2.metric("Expected gross benefit", f"NT${queue['expected_gross_benefit'].sum()/1e6:,.2f}m")
    c3.metric("Contact cost", f"NT${queue['unit_cost'].sum()/1e6:,.2f}m")
    c4.metric("Expected net benefit", f"NT${queue['expected_net_benefit'].sum()/1e6:,.2f}m")

    st.info(
        "The operating idea: do not contact everyone the same way. "
        "Rank by expected net benefit (default probability x balance x loss given default x uplift - contact cost), "
        "spend agent time where it pays, use cheap digital contact where it does not, "
        "and leave healthy self-cure customers alone."
    )

    seg_summary = (
        df.groupby("segment")
        .agg(customers=("ID", "size"), default_rate=("default_next_month", "mean"),
             exposure=("balance_at_risk", "sum"))
        .reset_index()
    )
    fig = px.bar(seg_summary, x="segment", y="default_rate",
                 title="Default rate by operational segment", text_auto=".1%")
    fig.update_layout(xaxis_title="", yaxis_title="Default rate", yaxis_tickformat=".0%", template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")


    st.markdown("### Segment journey: risk rises, treatment intensity follows")
    seg_colors = ["#0e7c7b", "#2a9d8f", "#e9c46a", "#f4845f", "#d1495b", "#7b2d8b"]
    flow = df.groupby("segment").agg(
        customers=("ID", "size"), default_rate=("default_next_month", "mean"),
        exposure=("balance_at_risk", "sum")).reset_index()
    cards = ""
    for i, row in flow.iterrows():
        color = seg_colors[int(row["segment"][0]) - 1]
        cards += f"""
        <div class="seg-card" style="background:linear-gradient(150deg,{color},rgba(7,20,38,.88));animation-delay:{i*0.08:.2f}s">
          <div class="seg-name">{row['segment']}</div>
          <div class="seg-rate">{row['default_rate']:.1%}</div>
          <div class="seg-meta">{int(row['customers']):,} customers · NT${row['exposure']/1e6:,.0f}m at risk</div>
          <div class="seg-bar"><div class="seg-fill" style="--w:{row['default_rate']*100:.0f}%;width:{row['default_rate']*100:.0f}%"></div></div>
        </div>"""
    st.markdown(f'<div class="seg-flow">{cards}</div>', unsafe_allow_html=True)

    st.markdown("### 3D customer risk landscape")
    st.caption(
        "Drag to rotate, scroll to zoom. Each point is a sampled customer. "
        "The valuable corner is high default probability + high balance + high expected net benefit - "
        "that is where agent time earns its money."
    )
    plot_df = df.sample(n=min(2000, len(df)), random_state=42).copy()
    plot_df["marker_size"] = np.clip(plot_df["expected_loss"] / 3000, 3, 18)
    fig3d = px.scatter_3d(
        plot_df,
        x="p_default",
        y="balance_at_risk",
        z="expected_net_benefit",
        color="segment",
        size="marker_size",
        size_max=16,
        opacity=0.78,
        hover_name="ID",
        hover_data={
            "segment": True, "p_default": ":.1%", "repayment_propensity": ":.1%",
            "balance_at_risk": ":,.0f", "expected_net_benefit": ":,.0f",
            "marker_size": False,
        },
        labels={
            "p_default": "P(default)",
            "balance_at_risk": "Balance at risk (NT$)",
            "expected_net_benefit": "Expected net benefit (NT$)",
        },
        title="Risk x Balance x Expected Value (2,000 sampled customers)",
        template="plotly_dark",
        height=680,
    )
    fig3d.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(title="P(default)", tickformat=".0%", backgroundcolor="rgba(11,37,69,.55)"),
            yaxis=dict(title="Balance at risk (NT$, log scale)", type="log", backgroundcolor="rgba(11,37,69,.55)"),
            zaxis=dict(title="Expected net benefit (NT$)", backgroundcolor="rgba(11,37,69,.55)"),
            camera=dict(eye=dict(x=1.55, y=-1.55, z=0.85)),
        ),
        legend=dict(orientation="h", y=-0.08),
        margin=dict(l=0, r=0, t=55, b=0),
    )
    st.plotly_chart(fig3d, width="stretch")

with tab_seg:
    seg_table = (
        df.groupby("segment")
        .agg(customers=("ID", "size"), default_rate=("default_next_month", "mean"),
             avg_p_default=("p_default", "mean"), exposure_nt=("balance_at_risk", "sum"),
             avg_balance_nt=("balance_at_risk", "mean"), avg_utilisation=("utilisation_1", "mean"))
        .reset_index()
    )
    seg_table["customer_share"] = seg_table["customers"] / len(df)
    seg_table["exposure_share"] = seg_table["exposure_nt"] / df["balance_at_risk"].sum()
    st.dataframe(seg_table.style.format({
        "default_rate": "{:.2%}", "avg_p_default": "{:.2%}",
        "customer_share": "{:.1%}", "exposure_share": "{:.1%}",
        "exposure_nt": "NT${:,.0f}", "avg_balance_nt": "NT${:,.0f}",
        "avg_utilisation": "{:.2f}",
    }), width="stretch")
    st.markdown(
        "**Read it like an operator:** healthy + high-utilisation customers are 66.4% of customers "
        "and 72.4% of balance, but only 35.2% of defaults. Delinquent + severe are 10.4% of customers "
        "and 32.8% of defaults. Agent capacity belongs in segments 4-6; segment 2 needs cheap digital "
        "prevention because the balance is large; segment 1 needs no collections contact."
    )

with tab_queue:
    st.markdown(
        f"Top **{len(queue):,}** customers by expected net benefit within segments 2-6 "
        "(positive expected value only). This is the list an operations team would work first."
    )
    show_cols = ["queue_rank", "ID", "segment", "treatment", "p_default",
                 "repayment_propensity", "balance_at_risk", "unit_cost",
                 "expected_gross_benefit", "expected_net_benefit"]
    st.dataframe(queue[show_cols].head(100).style.format({
        "p_default": "{:.1%}", "repayment_propensity": "{:.1%}",
        "balance_at_risk": "NT${:,.0f}", "unit_cost": "NT${:,.0f}",
        "expected_gross_benefit": "NT${:,.0f}", "expected_net_benefit": "NT${:,.0f}",
    }), width="stretch")
    st.download_button(
        "Download full priority queue (CSV)",
        queue[show_cols].to_csv(index=False).encode("utf-8"),
        file_name="customer_priority_queue.csv",
        mime="text/csv",
    )
    st.caption(
        "Guardrail: a low expected value never removes hardship support. "
        "Vulnerable customers who ask for help get the hardship route regardless of queue rank."
    )

with tab_sim:
    st.markdown("### What if the assumptions are wrong?")
    rows = []
    for lgd_try in [0.4, 0.6, 0.8]:
        for uplift_try in [0.5, 1.0, 1.5]:
            gross = (
                queue["p_default"] * queue["balance_at_risk"] * lgd_try
                * queue["segment"].map(lambda s: TREATMENTS[s][2]) * uplift_try
            ).sum()
            rows.append({
                "Loss given default": lgd_try,
                "Uplift multiplier": uplift_try,
                "Gross benefit (NT$m)": gross / 1e6,
                "Net benefit (NT$m)": (gross - queue["unit_cost"].sum()) / 1e6,
            })
    sens = pd.DataFrame(rows)
    st.dataframe(sens.style.format({"Gross benefit (NT$m)": "{:,.2f}", "Net benefit (NT$m)": "{:,.2f}"}),
                 width="stretch")
    st.markdown(
        "Break-even is the honest test: each segment only needs a small relative reduction in "
        "default probability to cover its contact cost (see notebook Section 11). "
        "The real risk is not contact cost - it is contacting people who would have paid anyway, "
        "so the A/B test must measure incremental cure, not raw repayment."
    )

    # Monte Carlo on the current queue
    rng = np.random.default_rng(42)
    p = queue["p_default"].to_numpy()
    p_treated = p * (1 - queue["assumed_relative_uplift"].to_numpy())
    bal = queue["balance_at_risk"].to_numpy()
    nets, avoided = [], []
    for _ in range(1000):
        u = rng.random(len(queue))
        dc = (u < p).astype(int)
        dt = (u < p_treated).astype(int)
        avoided.append(int(dc.sum() - dt.sum()))
        nets.append(float(((dc - dt) * bal * lgd).sum() - queue["unit_cost"].sum()))
    sim = pd.DataFrame({"net_benefit_nt": nets, "avoided_defaults": avoided})
    c1, c2, c3 = st.columns(3)
    c1.metric("Simulated avoided defaults (median)", f"{sim['avoided_defaults'].median():,.0f}")
    c2.metric("Simulated net benefit (median)", f"NT${sim['net_benefit_nt'].median()/1e6:,.2f}m")
    c3.metric("Chance net benefit > 0", f"{(sim['net_benefit_nt'] > 0).mean():.0%}")
    fig = px.histogram(sim, x="net_benefit_nt", nbins=40, template="plotly_dark",
                       title="Monte Carlo net benefit for the current queue (assumed uplift, not a real result)")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

with tab_ab:
    st.markdown("### A/B test planner")
    eligible_ab = df[df["segment"].str[0].isin(list("3456"))]
    base = eligible_ab["default_next_month"].mean()
    st.markdown(
        f"Eligible pool (segments 3-6): **{len(eligible_ab):,} customers**, "
        f"baseline default rate **{base:.2%}**. Randomise at customer level, "
        "stratified by segment and balance band. Control = business as usual. "
        "Treatment = segment treatment from the priority queue."
    )

    def n_per_arm(p1, p2, alpha=0.05, power=0.80):
        # Normal approximation for two proportions
        from statistics import NormalDist
        z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
        z_power = NormalDist().inv_cdf(power)
        p_bar = (p1 + p2) / 2
        numerator = (
            z_alpha * np.sqrt(2 * p_bar * (1 - p_bar))
            + z_power * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        ) ** 2
        return int(np.ceil(numerator / (p1 - p2) ** 2))

    rows = []
    for pp in [0.02, 0.03, 0.04, 0.05]:
        n = n_per_arm(base, base - pp)
        rows.append({
            "Detectable reduction": f"{pp:.0%} points",
            "Customers per arm": n,
            "Total customers": 2 * n,
            "Fits in one eligible pool?": "Yes" if 2 * n <= len(eligible_ab) else "No - needs more cycles",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch")
    st.markdown(
        "**Primary metric:** default next month (and NT$ recovered per customer). "
        "**Guardrails:** complaints, opt-outs, contact attempts per customer, hardship referrals, "
        "promise-to-pay kept rate. **Decision rule:** roll out only if the treatment reduces default "
        "with a confidence interval excluding zero *and* net benefit per contacted customer is positive "
        "*and* no guardrail breaches its limit."
    )

with tab_rec:
    st.markdown("""
### Strategic recommendations

**Now (this cycle)**
1. Work the priority queue by expected net benefit, not by balance alone or risk alone.
2. Segments 5-6: agent call + payment plan / hardship review first.
3. Segment 4: digital first, agent call only where expected value is positive.
4. Segment 2: cheap digital prevention (autopay, payment-date alignment) - the balance is large, the default rate is not yet high.
5. Segment 1: no collections contact. Protect the relationship.

**Next (prove it)**
6. Run the stratified A/B test on segments 3-6 before full rollout. Measure incremental cure, not raw repayment.
7. Track cost per cure, promise-to-pay kept rate, roll rate between segments, and complaints weekly.

**Later (scale it)**
8. Refresh propensity monthly; monitor calibration and segment migration, not just AUC.
9. Add contact-history and promise-to-pay data - this dataset has neither, and both decide real collections outcomes.
10. Re-price treatments with real agent cost and real recovery data; replace every assumption in the sidebar with a measured value.
""")
    st.warning(
        "Limits: 2005 Taiwan credit card data, one outcome month, no contact history, "
        "no recovery amounts, no income or employment data. Every NT$ benefit number is a "
        "scenario under stated assumptions until the A/B test measures real uplift."
    )
