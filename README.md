# Volatility regime-aware Monte Carlo engine: NIFTY 50

## Run
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pytest -q
    python quant.py          # writes results/FINDINGS.md
    streamlit run app.py

## Data
Yahoo Finance `^NSEI` and `^INDIAVIX` daily closes from 2007 (Yahoo's NIFTY history begins
around late 2007). The first download is cached in `data/market.csv`; its SHA-256 prefix is
printed with results. Keep that file and record `pip freeze` to reproduce a run. Verify against
NSE's published history before relying on it. NIFTY here is a price index (no dividends).

## Formulas
- Log return: r_t = ln(P_t / P_{t-1}). Realized volatility: sqrt(252) × sample std of the last w returns.
- Regimes: LOW σ<15%; MEDIUM 15≤σ<25; HIGH 25≤σ≤35; CRISIS σ>35.
- Regime statistics assign r_t to the regime known at t-1. Drawdown is computed within
  contiguous episodes and the worst is reported (it is not a multi-episode compounded figure).
- GBM: dS = μS dt + σS dW, so S_{t+1} = S_t exp((μ−σ²/2)Δt + σ√Δt Z). The daily mean log
  return m estimates (μ−σ²/2)Δt, hence μ = 252(m + s²/2).
- Loss L = 1 − S_H/S_0. VaR_c = c-quantile of L. CVaR_c = E[L | L ≥ VaR_c].
- Path drawdown: max_t (1 − S_t / max_{u≤t} S_u).
- Transition: P_ij = n_ij / Σ_j n_ij.
- Kupiec: LR = −2 ln[L(p)/L(p̂)], asymptotically χ²(1).
- HMM: r_t | z_t=k ~ N(μ_k, σ_k²), z_t Markov. Filtered α_t ∝ (α_{t−1}A) ⊙ likelihood_t.

## Scenarios
Current regime holds parameters fixed. Recovery moves them linearly to a target regime (an
assumption, not an estimate; if the target is calmer than today it is optimistic by design, and
if you are already in LOW it is not a recovery). Switching draws regimes from the daily matrix.
VIX-implied swaps in India VIX as σ; VIX is a 30-day implied measure including a risk premium,
so applying it to 3 or 6 months is an extrapolation. Stress shocks are hand-chosen.

## Validation design
Chronological split, non-overlapping test origins, parameters from data up to each origin,
benchmarked against unconditional historical simulation. The HMM is fit on training data only.
Regime thresholds were fixed in advance, not tuned.

## Limitations
- GBM has normal, independent increments and constant σ within a scenario: no jumps, fat tails
  within a regime, leverage effect or volatility clustering. Tail risk is likely understated.
- Mean returns are very imprecisely estimated; compare with the zero-drift option.
- HIGH and CRISIS may have few, clustered observations (under 60 falls back to all history).
- Rolling windows lag shocks and make regimes look persistent mechanically; the switching model
  also redraws daily regimes as a first-order chain, which simplifies this.
- Few independent 3 and 6 month test points, so those backtests have low power. Kupiec does not
  test clustering of breaches. A high p-value does not prove the model is right.
- Trying many settings on the test period contaminates it.

## Findings
None are stated here: they must come from your data run (`results/FINDINGS.md`). Questions to
answer: does volatility rise while mean return falls across regimes; do observed VaR breaches
exceed 5% and 1%; does regime conditioning beat the benchmark?

## Possible extensions
Student-t or filtered historical bootstrap, GARCH/GJR, Christoffersen independence test,
walk-forward HMM refits. Research and education only, not investment advice.
