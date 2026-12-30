# Buy support, sell resistance on Nifty, intraday: NO-GO

Rules, costs and pass mark were fixed first: [range_trading_plan.md](range_trading_plan.md).
Run with `python -m backtest.range_trading grid`, then `final`. Tables: `docs/results/range_*.csv`.

**All four finalists fail on the unseen years (2023-2026), as futures and as bought options.**
Before costs the levels are worth about zero: -0.9 to +1.0 index points a trade, no better than random entries by the 95% mark.
A futures trade costs about 16-17 points; an option trade about Rs 160 a lot.

On 2017-2022, none of 288 versions made money after futures costs; 68 were positive before costs.

## Unseen years, 2023-2026, one lot

| version | trades | wins (futures, net) | before costs, pts | futures net, pts | futures PF | random entries, before costs | better than random runs | option net, Rs/trade | option PF | longest losing run (options) |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain: touch, no limits | 6,301 | 14% | -0.88 | -16.7 | 0.27 | +0.80 | 0% | -172 | 0.58 | 47 |
| Careful: sideways, bounce, 1.5x, max 3, stop after 2 losses | 807 | 26% | +0.45 | -16.3 | 0.50 | +0.77 | 41% | -189 | 0.76 | 20 |
| Best of 288 for futures | 215 | 40% | +0.90 | -15.9 | 0.55 | -0.43 | 60% | -187 | 0.80 | 7 |
| Best of 288 for option-like costs | 318 | 40% | +0.96 | -15.8 | 0.56 | -0.68 | 70% | -219 | 0.77 | 11 |

Both "best" versions: yesterday's high/low and pivots, bounce entry, stop 2 ATR beyond, reward at least 1.5x, one trade a day.

## More trades a day

Average result per trade hardly changes with the daily limit, so the yearly loss grows with the number of trades.

| daily limit | plain, option Rs/year | careful, option Rs/year |
|---|---|---|
| 1 | -43,800 | -27,800 |
| 2 | -72,700 | -36,400 |
| 3 | -108,300 | -42,300 |
| none | -270,300 | -42,200 |

(The two-loss stop is off in this table. With it, the careful version loses about Rs 38,200 a year.)

## Limits

- Index levels, not futures or option-chart levels. Mechanical levels; a trader's hand-drawn zones or news judgement are not tested.
- If the at-the-money strike changed during a trade, the option was valued from that minute's at-the-money call and put.
  Against 2,592 real prices this was about 1 point too low (typical gap 1.6). Correcting it (`range_check.py`, done after the final run)
  gives -139 to -171 Rs a trade, profit factors 0.62 to 0.85. With slippage of only 0.25 points a side as well, 0.75 to 0.92: still losing.
- 2023-2026 was used for other strategies in this repository, but not for this one before the final run.
