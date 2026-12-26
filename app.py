import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import quant as q

COL = dict(LOW="#2a9d8f", MEDIUM="#457b9d", HIGH="#e9a13b", CRISIS="#c1121f")
st.set_page_config(page_title="NIFTY 50 regime risk", layout="wide")
st.title("NIFTY 50 volatility regime risk")


@st.cache_data
def load(window):
    return q.features(q.load_data(), window)


sb = st.sidebar
window = sb.selectbox("Regime volatility window (days)", [20, 60, 252])
horizon = q.HORIZONS[sb.radio("Horizon", list(q.HORIZONS))]
n = sb.select_slider("Paths", [10000, 20000, 50000], 10000)
seed = sb.number_input("Random seed", 0, 10**6, 42)
target = sb.selectbox("Recovery target regime", q.NAMES[:3])
rec_days = sb.slider("Days to recover", 5, 126, 42)
zero = sb.checkbox("Zero log drift (ignore estimated mean)")

try:
    d = load(window)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

last = d.dropna(subset=["regime"]).iloc[-1]
s0, cur = last.nifty, last.regime
m, s, fb = q.params(d, cur)
tm, ts, tfb = q.params(d, target)
if zero:
    m = tm = 0.0
P, counts = q.transitions(d.regime)
st.caption(f"Data to {d.index[-1]:%d %b %Y}, snapshot {q.data_hash()}. "
           f"Current regime: {cur} ({last[f'rv{window}']:.1%} realized).")
if fb or tfb:
    st.warning("A regime has under 60 observations; full-history parameters are used for it.")

scen = {
    "Current regime": q.simulate(s0, m, s, horizon, n, seed),
    "Recovery": q.simulate(s0, *q.recovery_path((m, s), (tm, ts), horizon, rec_days), horizon, n, seed),
    "Regime switching": q.simulate_switching(s0, d, P, cur, horizon, n, seed),
}
if pd.notna(last.vix):
    iv = last.vix / 100 / np.sqrt(q.ANN)
    scen["VIX-implied volatility"] = q.simulate(s0, m, iv, horizon, n, seed)

tabs = st.tabs(["History", "Simulation", "Risk", "Transitions", "Stress", "Validation"])

with tabs[0]:
    fig = go.Figure(go.Scatter(x=d.index, y=d.nifty, line=dict(color="#999", width=1), name="NIFTY 50"))
    for k in q.NAMES:
        fig.add_scatter(x=d.index, y=d.nifty.where(d.regime == k), mode="markers",
                        marker=dict(size=3, color=COL[k]), name=k)
    st.plotly_chart(fig, use_container_width=True)
    v = d[["rv20", "rv60", "rv252"]].assign(vix=d.vix / 100)
    fig = px.line(v, title="Realized volatility and India VIX (annualized)")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    h = d.rv20.groupby([d.index.year, d.index.month]).mean().unstack()
    st.plotly_chart(px.imshow(h, aspect="auto", color_continuous_scale="YlOrRd",
                              labels=dict(x="Month", y="Year", color="20d vol"),
                              title="Volatility heatmap"), use_container_width=True)
    st.dataframe(q.regime_stats(d))

with tabs[1]:
    name = st.selectbox("Scenario", list(scen))
    paths = scen[name]
    x = np.arange(horizon + 1)
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    fig = go.Figure()
    for lo, hi, a in ((0, 4, .15), (1, 3, .3)):
        fig.add_scatter(x=x, y=pct[hi], line_width=0, showlegend=False)
        fig.add_scatter(x=x, y=pct[lo], line_width=0, fill="tonexty",
                        fillcolor=f"rgba(69,123,157,{a})", name="5–95%" if lo == 0 else "25–75%")
    fig.add_scatter(x=x, y=pct[2], name="Median", line_color="#1d3557")
    fig.update_layout(title="Fan chart", xaxis_title="Trading days")
    st.plotly_chart(fig, use_container_width=True)
    sample = paths[:80]
    fig = go.Figure([go.Scatter3d(x=x, y=np.full(len(x), i), z=p, mode="lines",
                                  line=dict(width=2, color=p, colorscale="Viridis",
                                            cmin=sample.min(), cmax=sample.max()),
                                  showlegend=False) for i, p in enumerate(sample)])
    fig.update_layout(height=600, title="80 sample paths",
                      scene=dict(xaxis_title="Day", yaxis_title="Path", zaxis_title="Level"))
    st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    st.dataframe(pd.DataFrame({k: q.risk_report(p) for k, p in scen.items()}).style.format("{:.2%}"))
    R = pd.DataFrame({k: p[:, -1] / s0 - 1 for k, p in scen.items()})
    st.plotly_chart(px.histogram(R, barmode="overlay", opacity=.5, title="Horizon returns"),
                    use_container_width=True)
    dd = pd.DataFrame({k: q.drawdowns(p) for k, p in scen.items()})
    st.plotly_chart(px.box(dd.iloc[:5000], title="Maximum drawdown distribution"),
                    use_container_width=True)
    st.subheader("Sensitivity of 95% VaR (current regime)")
    st.dataframe(q.sensitivity(m, s, horizon).style.format("{:.2%}"))

with tabs[3]:
    lag = st.radio("Step", [1, 21], format_func=lambda k: f"{k} day(s)", horizontal=True)
    Pl, Cl = q.transitions(d.regime, lag)
    st.plotly_chart(px.imshow(Pl, text_auto=".1%", color_continuous_scale="Blues",
                              labels=dict(x="To", y="From")), use_container_width=True)
    st.caption("Observation counts. Overlapping windows inflate persistence.")
    st.dataframe(Cl)
    if st.checkbox("Fit Hidden Markov Model (trained on first 70%)"):
        prob, T, vol, split = q.fit_hmm(d)
        fig = px.area(prob, title="Filtered state probabilities")
        fig.add_vline(x=split, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(vol)
        st.dataframe(T)

with tabs[4]:
    st.write("Hypothetical shocks chosen for illustration. They carry no probability.")
    st.dataframe(pd.DataFrame(q.STRESS, index=["gap", "annual vol", "annual drift"]).T)
    st.dataframe(pd.DataFrame({k: q.risk_report(q.stress(s0, k, horizon, n, seed))
                               for k in q.STRESS}).style.format("{:.2%}"))
    st.subheader("Historical episodes")
    for label, a, b in (("2008 crisis", "2008-01-01", "2008-10-31"),
                        ("COVID-19", "2020-02-19", "2020-03-23")):
        e = d.nifty[a:b]
        if len(e) > 1:
            st.write(f"{label}: return {e.iloc[-1] / e.iloc[0] - 1:.1%}, "
                     f"max drawdown {q.max_drawdown(np.log(e).diff().dropna()):.1%}")

with tabs[5]:
    frac = st.slider("Training fraction", .5, .85, .7)
    expanding = st.checkbox("Expanding window (off: freeze on training data)", True)
    bt = q.backtest(d, horizon, frac, expanding)
    if bt.empty:
        st.info("Not enough test data for these settings.")
    else:
        st.dataframe(q.backtest_summary(bt))
        cover = ((bt.realized >= bt.q05) & (bt.realized <= bt.q95)).mean()
        st.metric("Realized inside 5–95% band (nominal 90%)", f"{cover:.1%}")
        st.plotly_chart(px.line(bt, x="date", y=["realized", "q05", "q95"],
                                title="Out-of-sample log returns vs simulated band"),
                        use_container_width=True)
        st.plotly_chart(px.histogram(bt, x="pit", nbins=10,
                                     title="PIT (flat is well calibrated)"), use_container_width=True)
