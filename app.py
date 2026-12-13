import pandas as pd, plotly.express as px, streamlit as st

st.set_page_config(page_title="Bank Churn Segmentation", layout="wide")

@st.cache_data
def load():
    d = pd.read_csv("European_Bank.csv").drop(columns=["Surname"])
    d["Age group"] = pd.cut(d.Age, [0, 29, 45, 60, 200], labels=["<30", "30-45", "46-60", "60+"]).astype(str)
    d["Credit band"] = pd.cut(d.CreditScore, [0, 579, 699, 900], labels=["Low", "Medium", "High"]).astype(str)
    d["Tenure group"] = pd.cut(d.Tenure, [-1, 2, 6, 99], labels=["New (0-2)", "Mid (3-6)", "Long (7+)"]).astype(str)
    med = d.loc[d.Balance > 0, "Balance"].median()
    d["Balance segment"] = "Zero"
    d.loc[d.Balance > 0, "Balance segment"] = "Low"
    d.loc[d.Balance >= med, "Balance segment"] = "High"
    d["Activity"] = d.IsActiveMember.map({1: "Active", 0: "Inactive"})
    return d

df = load()
overall = df.Exited.mean()

st.sidebar.header("Filters")
f = df
for col in ["Geography", "Gender", "Age group", "Credit band", "Tenure group", "Balance segment", "Activity"]:
    pick = st.sidebar.multiselect(col, sorted(df[col].unique()))
    if pick:
        f = f[f[col].isin(pick)]

st.title("Customer Churn Segmentation: European Banking")
if f.empty:
    st.warning("No customers match these filters.")
    st.stop()

def pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"

def rates(data, col):
    g = data.groupby(col).Exited.agg(Customers="size", Churned="sum", Rate="mean").reset_index()
    g["Share of churn"] = g.Churned / max(data.Exited.sum(), 1)
    return g

def bar(data, col, key=None):
    fig = px.bar(rates(data, col), x=col, y="Rate", hover_data=["Customers", "Churned"], text_auto=".1%")
    fig.update_yaxes(tickformat=".0%", title="Churn rate")
    st.plotly_chart(fig, key=key)

t1, t2, t3, t4, t5 = st.tabs(["Overview", "Geography", "Age & tenure", "High-value", "Drill-down"])

with t1:
    a, b, c, d_ = st.columns(4)
    a.metric("Customers", f"{len(f):,}")
    b.metric("Churn rate", pct(f.Exited.mean()), f"{(f.Exited.mean()-overall)*100:+.1f} pts vs bank", delta_color="inverse")
    c.metric("Inactive churn", pct(f[f.IsActiveMember == 0].Exited.mean()))
    d_.metric("Active churn", pct(f[f.IsActiveMember == 1].Exited.mean()))
    col = st.selectbox("Segment by", ["Gender", "Credit band", "Balance segment", "Activity", "NumOfProducts", "HasCrCard"])
    bar(f, col)

with t2:
    bar(f, "Geography")
    g = rates(f, "Geography")
    g["Risk index"] = (g.Rate / overall).round(2)
    st.caption("Risk index = regional churn rate / bank-wide churn rate")
    st.dataframe(g, hide_index=True)
    heat = f.pivot_table("Exited", "Geography", "Age group")
    st.plotly_chart(px.imshow(heat, text_auto=".0%", color_continuous_scale="Reds"))

with t3:
    bar(f, "Age group")
    bar(f, "Tenure group")

with t4:
    cut = st.slider("Premium = balance at or above", 0, int(df.Balance.max()), int(df.Balance.quantile(.75)), 1000)
    h = f[f.Balance >= cut]
    lost = h[h.Exited == 1]
    a, b, c = st.columns(3)
    a.metric("Premium customers", f"{len(h):,}")
    b.metric("High-value churn ratio", pct(h.Exited.mean()))
    c.metric("Balance held by churners", f"{lost.Balance.sum()/1e6:,.1f} M")
    if not h.empty:
        bar(h, "Geography", key="premium_geo")
        st.plotly_chart(px.scatter(h, x="EstimatedSalary", y="Balance", color=h.Exited.map({0: "Retained", 1: "Churned"}), opacity=.6))
        st.dataframe(lost.sort_values("Balance", ascending=False), hide_index=True)

with t5:
    dims = st.multiselect("Group by", ["Geography", "Gender", "Age group", "Credit band", "Tenure group", "Balance segment", "Activity"], ["Geography", "Age group"])
    if dims:
        st.dataframe(rates(f, dims).sort_values("Rate", ascending=False), hide_index=True)
    st.download_button("Download filtered data", f.to_csv(index=False), "filtered_customers.csv")
