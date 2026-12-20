# Data validation: Nifty 50 1-minute dataset

The backtests use [technovusin/nifty50-historical-data](https://github.com/technovusin/nifty50-historical-data)
(call it **A**). This note compares it with an independently collected dataset,
[sandeepkapri/Nifty50-Minute-Data](https://github.com/sandeepkapri/Nifty50-Minute-Data)
(**B**, Jan 2015 to 27 Mar 2024). Overlap: 3 Apr 2017 to 27 Mar 2024, 1,727 sessions.
Neither source is official; a check against NSE's published daily closes and
Dhan's intraday history is still pending (see the end).

## Minute bars (646,142 common bars)

| field | identical | within 0.5 pt | 99.9th pct gap |
|---|---|---|---|
| open | 37.5% | 85.2% | 4.5 pt |
| high | 39.1% | 89.9% | 3.9 pt |
| low | 35.3% | 87.2% | 3.8 pt |
| close | 39.4% | 90.0% | 3.3 pt |

Exact-match rate of minute closes by year: 2017-2020 about 7-14%, 2021 28%,
2022-2024 92-94%. The two sources agree almost exactly from 2022 and differ by
small amounts (typically under half a point) before that, most likely because
they sampled the index ticks differently. There is no timestamp offset:
shifting B by one minute in either direction drops agreement to under 1%.

## Day coverage

- Sessions in B but not A: 5 Diwali Muhurat sessions (evening). The backtest
  drops special sessions anyway.
- 24 Feb 2021 (NSE trading halt from 11:40, market extended to 17:00): A has 375
  continuous bars 09:15-15:29 and nothing after 15:30; B has the real session
  to 16:59. A's bars for that day are suspect. One day out of 2,396.
- 4 Nov 2021 (Muhurat): A has 43 bars stamped 14:47-15:29, which looks wrong;
  the backtest excludes it because it does not start at 09:15.

## Does it change the backtest? No.

Same rules, Dhan futures costs, 3 Apr 2017 to 26 Mar 2024, run on each dataset:

| dataset | ORB+VWAP+UT PF, zero cost | ORB PF, Dhan | UT Bot 15m key 3 PF, zero cost | UT PF, Dhan |
|---|---|---|---|---|
| A (used) | 1.06 | 0.49 | 1.36 | 0.94 |
| B (independent) | 1.05 | 0.49 | 1.42 | 0.99 |

Trade counts differ by about 3%. Both verdicts are unchanged.
