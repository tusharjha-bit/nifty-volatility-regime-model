"""Regime-aware Monte Carlo engine for NIFTY 50. Run `python quant.py` for a report."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
NAMES = ["LOW", "MEDIUM", "HIGH", "CRISIS"]
HORIZONS = {"1 month": 21, "3 months": 63, "6 months": 126}
DATA = Path("data")


def load_data(start="2007-01-01", refresh=False):
    """Cached snapshot of closes. Delete data/market.csv (or refresh) to re-download.
    You may instead supply your own CSV with columns Date,nifty,vix."""
    f = DATA / "market.csv"
    if refresh or not f.exists():
        import yfinance as yf
        cols = {}
        for name, ticker in {"nifty": "^NSEI", "vix": "^INDIAVIX"}.items():
            h = yf.Ticker(ticker).history(start=start, auto_adjust=False)
            if h.empty:
                raise RuntimeError(f"No data for {ticker}; supply data/market.csv")
            h.index = h.index.tz_localize(None).normalize()
            cols[name] = h["Close"]
        DATA.mkdir(exist_ok=True)
        pd.DataFrame(cols).rename_axis("Date").to_csv(f)
    df = pd.read_csv(f, parse_dates=["Date"], index_col="Date").sort_index()
    df = df[~df.index.duplicated()].dropna(subset=["nifty"])  # VIX gaps stay NaN
    if (df.nifty <= 0).any():
        raise ValueError("Non-positive prices")
    return df


def data_hash():
    return hashlib.sha256((DATA / "market.csv").read_bytes()).hexdigest()[:12]

def classify(vol):
    """LOW <15%, MEDIUM [15,25), HIGH [25,35], CRISIS >35%."""
    v = np.asarray(vol, dtype=float)

    out = np.select(
        [v < .15, v < .25, v <= .35, v > .35],
        NAMES,
        default=""
    )

    index = vol.index if isinstance(vol, pd.Series) else None
    return pd.Series(out, index=index).replace("", np.nan)

def features(df, window=20):
    d = df.copy()
    d["ret"] = np.log(d.nifty).diff()
    for w in (20, 60, 252):
        d[f"rv{w}"] = d.ret.rolling(w).std() * np.sqrt(ANN)
    d["regime"] = classify(d[f"rv{window}"])
    return d


def max_drawdown(log_returns):
    """Positive fraction; includes the starting value as a peak."""
    wealth = np.exp(np.r_[0, np.cumsum(log_returns)])
    return float(np.max(1 - wealth / np.maximum.accumulate(wealth)))


def regime_stats(d):
    """Return on day t is assigned to the regime known at the close of t-1."""
    x = d.assign(reg=d.regime.shift()).dropna(subset=["ret", "reg"])
    episode = (x.reg != x.reg.shift()).cumsum()
    rows = []
    for name in NAMES:
        r = x.ret[x.reg == name]
        if r.empty:
            rows.append(dict(regime=name, n=0, episodes=0))
            continue
        dd = [max_drawdown(g.values) for _, g in r.groupby(episode[r.index])]
        rows.append(dict(
            regime=name, n=len(r), episodes=len(dd),
            mean_log_daily=r.mean(), std_daily=r.std(), median_daily=r.median(),
            mu_annual=(r.mean() + .5 * r.var()) * ANN,  # GBM arithmetic drift
            sigma_annual=r.std() * np.sqrt(ANN),
            max_drawdown_worst_episode=max(dd)))
    return pd.DataFrame(rows).set_index("regime")


def params(d, regime, min_obs=60):
    """Daily (mean log return, std, fallback_used). Thin samples use all history."""
    r = d.ret[d.regime.shift() == regime].dropna()
    fallback = len(r) < min_obs
    if fallback:
        r = d.ret.dropna()
    return r.mean(), r.std(), fallback


def simulate(s0, m, s, days, n=10000, seed=42):
    """Exact GBM steps. m, s are scalars or arrays of length `days`."""
    z = np.random.default_rng(seed).standard_normal((n, days))
    logp = np.cumsum(np.asarray(m) + np.asarray(s) * z, axis=1)
    return s0 * np.exp(np.c_[np.zeros(n), logp])


def recovery_path(cur, target, days, recovery_days):
    """Linear glide of daily mean and volatility from current to target."""
    w = np.minimum(np.arange(1, days + 1) / recovery_days, 1)
    return cur[0] + w * (target[0] - cur[0]), cur[1] + w * (target[1] - cur[1])


def simulate_switching(s0, d, P, start, days, n=10000, seed=42):
    """Markov regime-switching GBM using the empirical transition matrix."""
    rng = np.random.default_rng(seed)
    pars = np.array([params(d, k)[:2] for k in NAMES])
    T = P.to_numpy(copy=True)
    for i in np.flatnonzero(np.isnan(T).any(axis=1)):
        T[i] = np.eye(4)[i]
    cdf = T.cumsum(axis=1)
    state = np.full(n, NAMES.index(start))
    logp = np.zeros((n, days + 1))
    for t in range(1, days + 1):
        logp[:, t] = logp[:, t - 1] + pars[state, 0] + pars[state, 1] * rng.standard_normal(n)
        state = np.minimum((rng.random(n)[:, None] > cdf[state]).sum(axis=1), 3)
    return s0 * np.exp(logp)


def var_cvar(returns, level):
    """Losses reported as positive fractions (negative value means a gain)."""
    loss = -np.asarray(returns)
    v = np.quantile(loss, level)
    return float(v), float(loss[loss >= v].mean())


def drawdowns(paths):
    return np.max(1 - paths / np.maximum.accumulate(paths, axis=1), axis=1)


def risk_report(paths):
    R = paths[:, -1] / paths[:, 0] - 1
    dd = drawdowns(paths)
    out = {}
    for c in (.95, .99):
        out[f"VaR {c:.0%}"], out[f"CVaR {c:.0%}"] = var_cvar(R, c)
    out.update({"P(return<0)": np.mean(R < 0), "P(loss>10%)": np.mean(R < -.10),
                "P(loss>20%)": np.mean(R < -.20), "Median max DD": np.median(dd),
                "95th pct max DD": np.quantile(dd, .95)})
    return {k: float(v) for k, v in out.items()}


def transitions(regime, lag=1):
    r = regime.dropna()
    counts = pd.crosstab(r.iloc[:-lag].to_numpy(), r.iloc[lag:].to_numpy())
    counts = counts.reindex(index=NAMES, columns=NAMES, fill_value=0)
    return counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0), counts


def fit_hmm(d, train_frac=.7, n_states=4, seeds=range(5)):
    """Fit on the training segment only; return forward-filtered (causal) probabilities."""
    from hmmlearn.hmm import GaussianHMM
    r = d.ret.dropna() * 100
    train = r.iloc[:int(len(r) * train_frac)].to_frame().to_numpy()
    fits = [GaussianHMM(n_states, covariance_type="diag", n_iter=300,
                        random_state=k).fit(train) for k in seeds]
    model = max(fits, key=lambda h: h.score(train))
    mu = model.means_.ravel()
    sd = np.sqrt(np.array([c[0, 0] for c in model.covars_]))
    lik = stats.norm.pdf(r.to_numpy()[:, None], mu, sd) + 1e-300
    prob, p = np.zeros_like(lik), model.startprob_
    for t in range(len(r)):
        p = (p if t == 0 else p @ model.transmat_) * lik[t]
        p = p / p.sum()
        prob[t] = p
    order = np.argsort(sd)
    labels = [f"State {i + 1}" for i in range(n_states)]
    return (pd.DataFrame(prob[:, order], index=r.index, columns=labels),
            pd.DataFrame(model.transmat_[np.ix_(order, order)], labels, labels),
            pd.Series(sd[order] / 100 * np.sqrt(ANN), labels, name="annual_vol"),
            r.index[len(train)])


def kupiec(breaches, n, p):
    """Proportion-of-failures likelihood ratio test p-value."""
    phat = breaches / n
    ll = lambda q: stats.binom.logpmf(breaches, n, q)
    return float(stats.chi2.sf(-2 * (ll(p) - ll(np.clip(phat, 1e-12, 1 - 1e-12))), 1))


def backtest(d, horizon=21, train_frac=.7, expanding=True):
    """Non-overlapping out-of-sample origins; only data up to each origin is used.
    Quantiles are the closed form of constant-parameter GBM."""
    split = int(len(d) * train_frac)
    rows = []
    for t in range(split, len(d) - horizon, horizon):
        hist = d.iloc[:t + 1] if expanding else d.iloc[:split]
        reg = d.regime.iloc[t]
        if pd.isna(reg):
            continue
        m, s, _ = params(hist, reg)
        real = float(np.log(d.nifty.iloc[t + horizon] / d.nifty.iloc[t]))
        mean, sd = m * horizon, s * np.sqrt(horizon)
        q = lambda a: mean + sd * stats.norm.ppf(a)
        # benchmark: unconditional historical simulation from past data only
        past = np.log(hist.nifty).diff(horizon).dropna()
        rows.append(dict(date=d.index[t], regime=reg, realized=real,
                         q05=q(.05), q95=q(.95), pit=stats.norm.cdf(real, mean, sd),
                         breach95=real < q(.05), breach99=real < q(.01),
                         hs_breach95=real < past.quantile(.05),
                         hs_breach99=real < past.quantile(.01)))
    return pd.DataFrame(rows)


def backtest_summary(bt):
    n = len(bt)
    rows = []
    for model, pre in (("Regime GBM", ""), ("Historical sim.", "hs_")):
        for lvl, p in (("95", .05), ("99", .01)):
            k = int(bt[f"{pre}breach{lvl}"].sum())
            rows.append(dict(model=model, VaR=f"{lvl}%", tests=n, breaches=k,
                             observed=k / n, expected=p, kupiec_p=kupiec(k, n, p)))
    return pd.DataFrame(rows)


def sensitivity(m, s, days, vol_mults=(.75, 1, 1.25, 1.5), drifts=(-.2, -.1, 0, .1, .2)):
    """95% VaR grid: volatility multiplier x annual arithmetic drift."""
    z = stats.norm.ppf(.05)
    g = [[1 - np.exp((a / ANN - .5 * (s * k) ** 2) * days + z * s * k * np.sqrt(days))
          for a in drifts] for k in vol_mults]
    return pd.DataFrame(g, index=[f"vol x{k}" for k in vol_mults],
                        columns=[f"mu {a:+.0%}" for a in drifts])


# Hypothetical shocks, not forecasts: (instant gap, annual vol, annual drift)
STRESS = {"Correction": (-.05, .25, 0.0), "Crisis": (-.10, .45, -.20),
          "Severe crisis": (-.15, .70, -.40)}


def stress(s0, name, days, n=10000, seed=42):
    gap, vol, mu = STRESS[name]
    s = vol / np.sqrt(ANN)
    paths = simulate(s0 * (1 + gap), mu / ANN - .5 * s * s, s, days, n, seed)
    return np.c_[np.full(n, s0), paths]  # gap counts in returns and drawdown


def main():
    d = features(load_data())
    out = Path("results")
    out.mkdir(exist_ok=True)
    last = d.dropna(subset=["regime"]).iloc[-1]
    m, s, _ = params(d, last.regime)
    risk = pd.DataFrame({h: risk_report(simulate(last.nifty, m, s, n))
                         for h, n in HORIZONS.items()})
    tables = {"Regime statistics": regime_stats(d), "Current-regime risk": risk,
              "Daily transition probabilities": transitions(d.regime)[0],
              **{f"Backtest, {h}": backtest_summary(backtest(d, n))
                 for h, n in HORIZONS.items()}}
    text = (f"# Findings (generated)\nData {d.index[0]:%F} to {d.index[-1]:%F}, "
            f"snapshot {data_hash()}. Current regime: {last.regime}.\n")
    for title, t in tables.items():
        text += f"\n## {title}\n```\n{t.round(4).to_string()}\n```\n"
    (out / "FINDINGS.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
