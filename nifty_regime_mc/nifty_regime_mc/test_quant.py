import numpy as np
import pandas as pd
import quant as q


def fake(n=800):
    r = np.random.default_rng(0).normal(0, .012, n)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"nifty": 100 * np.exp(r.cumsum()), "vix": 15.0}, index=idx)


def test_thresholds():
    got = q.classify([.1499, .15, .25, .35, .3501]).tolist()
    assert got == ["LOW", "MEDIUM", "HIGH", "HIGH", "CRISIS"]


def test_no_lookahead():
    df = fake()
    a, b = q.features(df.iloc[:500]), q.features(df).iloc[:500]
    pd.testing.assert_frame_equal(a, b)


def test_risk_and_drawdown():
    paths = q.simulate(100, 0, .01, 21, 10000)
    r = q.risk_report(paths)
    assert r["CVaR 99%"] >= r["VaR 99%"] >= r["VaR 95%"]
    assert np.isclose(q.max_drawdown([np.log(.8)]), .2)
    assert paths.shape == (10000, 22)


def test_transition_rows():
    P, _ = q.transitions(q.features(fake()).regime)
    assert np.allclose(P.dropna().sum(axis=1), 1)
