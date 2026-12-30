import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from backtest import range_trading as r


def fake(days=30, seed=1):
    g = np.random.default_rng(seed)
    p = 20000 + g.normal(0, 4, days * 375).cumsum()
    o = np.r_[p[0], p[:-1]]
    m = np.stack([o, np.maximum(o, p) + 1, np.minimum(o, p) - 1, p], 1).reshape(days, 375, 4)
    q = m.reshape(days, 75, 5, 4)
    b = np.stack([q[:, :, 0, 0], q[..., 1].max(2), q[..., 2].min(2), q[:, :, 4, 3]], 2)
    return {"days": pd.bdate_range("2020-01-01", periods=days), "m": m, "b": b}


def test_nothing_uses_later_candles():
    a, c = fake(), fake()
    c["m"][20, 200:] += 500          # change everything from 12:35 on day 20
    c["m"][21:] += 500
    q = c["m"].reshape(30, 75, 5, 4)
    c["b"] = np.stack([q[:, :, 0, 0], q[..., 1].max(2), q[..., 2].min(2), q[:, :, 4, 3]], 2)
    fa, fc = r.features(a), r.features(c)
    for k in ("atr", "side"):
        assert np.array_equal(fa[k][20, :40], fc[k][20, :40])
    for k in ("sup", "res"):
        assert np.array_equal(fa[k][:, 20, :40], fc[k][:, 20, :40], equal_nan=True)
    for cfg in list(r.PRESETS.values()) + [dict(r.PRESETS["careful"], level="swing", filt=False)]:
        ta, tc = (r.run(f, cfg, 0, 30, 20000.0) for f in (fa, fc))
        sel = lambda t: t[(t.day < 20) | ((t.day == 20) & (t.m_out < 200))][r.COLS].to_numpy()
        assert len(sel(ta)) and np.array_equal(sel(ta), sel(tc))


def test_levels_are_on_the_right_side():
    f = r.features(fake())
    c = f["b"][:, :, 3]
    assert not (f["sup"] >= c).any() and not (f["res"] <= c).any()


def test_exit_order():
    m = np.full((375, 4), 100.0)
    m[5] = [100, 112, 88, 100]       # both hit in one minute: stop counts
    assert r._exit(m, 3, True, 1, 90.0, 110.0) == (5, 90.0, 0)
    m[4] = [85, 86, 84, 85]          # opens past the stop: fills at the open
    assert r._exit(m, 3, True, 1, 90.0, 110.0) == (4, 85.0, 0)
    assert r._exit(np.full((375, 4), 100.0), 3, True, -1, 110.0, 90.0) == (360, 100.0, 2)


def test_caps_and_loss_stop():
    f = r.features(fake(60))
    c = dict(r.PRESETS["plain"])
    t = r.run(f, c, 0, 60, 20000.0, cap=2)
    assert t.groupby("day").size().max() == 2
    t = r.run(f, c, 0, 60, 20000.0, cap=0, loss_stop=True)
    assert (t.assign(l=t.gross <= 0).groupby("day").l.sum() <= 2).all()
    u = r.run(f, c, 0, 60, 20000.0)
    assert (u.groupby("day").m_in.shift(-1).dropna() > u.m_out[u.groupby("day").m_in.shift(-1).notna()]).all()
