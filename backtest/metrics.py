"""Performance statistics from a backtest Result."""
from __future__ import annotations

import numpy as np
import pandas as pd

CAPITAL = 200_000  # Pine initial_capital, used for % figures


def _pf(x: pd.Series) -> float:
    wins, losses = x[x > 0].sum(), -x[x < 0].sum()
    return float(wins / losses) if losses > 0 else float("inf")


def summarize(res, capital: float = CAPITAL) -> dict:
    t = res.trades
    if t.empty:
        return {"trades": 0}
    daily = t.groupby(t["exit_time"].dt.normalize())["net"].sum()
    all_days = pd.Series(0.0, index=pd.date_range(res.start.normalize(), res.end.normalize(), freq="B", tz=res.start.tz))
    daily_full = all_days.add(daily, fill_value=0.0)
    eq = daily_full.cumsum()
    dd = eq - eq.cummax()
    years = max((res.end - res.start).days / 365.25, 1e-9)
    sharpe = daily_full.mean() / daily_full.std() * np.sqrt(252) if daily_full.std() > 0 else np.nan
    return {
        "period": f"{res.start.date()} to {res.end.date()}",
        "years": round(years, 2),
        "trades": int(len(t)),
        "trades_per_year": round(len(t) / years, 1),
        "win_rate_pct": round(100 * (t["net"] > 0).mean(), 1),
        "profit_factor": round(_pf(t["net"]), 2),
        "profit_factor_gross": round(_pf(t["gross"]), 2),
        "net_pnl": round(t["net"].sum()),
        "gross_pnl": round(t["gross"].sum()),
        "total_costs": round(t["costs"].sum()),
        "avg_trade_net": round(t["net"].mean()),
        "avg_trade_pts_gross": round(t["points"].mean(), 2),
        "avg_cost_per_trade": round(t["costs"].mean()),
        "avg_win": round(t.loc[t["net"] > 0, "net"].mean()) if (t["net"] > 0).any() else 0,
        "avg_loss": round(t.loc[t["net"] <= 0, "net"].mean()) if (t["net"] <= 0).any() else 0,
        "max_drawdown": round(dd.min()),
        "max_drawdown_pct_capital": round(100 * dd.min() / capital, 1),
        "return_pct_capital_per_year": round(100 * t["net"].sum() / capital / years, 1),
        "sharpe_daily": round(float(sharpe), 2),
        "exit_reasons": t["reason"].value_counts().to_dict(),
        "long_pf": round(_pf(t.loc[t.side == "long", "net"]), 2),
        "short_pf": round(_pf(t.loc[t.side == "short", "net"]), 2),
    }


def by_year(res) -> pd.DataFrame:
    t = res.trades
    g = t.groupby(t["entry_time"].dt.year)
    return pd.DataFrame({
        "trades": g.size(),
        "win_rate_pct": g["net"].apply(lambda x: round(100 * (x > 0).mean(), 1)),
        "pf_net": g["net"].apply(lambda x: round(_pf(x), 2)),
        "pf_gross": g["gross"].apply(lambda x: round(_pf(x), 2)),
        "net_pnl": g["net"].sum().round(0).astype(int),
        "avg_pts_gross": g["points"].mean().round(1),
    })
