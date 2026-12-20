# Data validation: Nifty 50 1-minute dataset

## Check against NSE official daily values (all 2,403 sessions)

Daily open/high/low/close built from A's minute bars were compared with NSE's
official per-day index file (`ind_close_all_DDMMYYYY.csv` from
nsearchives.nseindia.com) for every session from 3 Apr 2017 to 18 Dec 2026.
NSE had a file for all 2,403 days. Full tables:
[nse_check.md](nse_check.md), code: `python -m backtest.check_nse`.

| field | exact | within 0.5 pt | within 2 pt | median gap |
|---|---|---|---|---|
| high | 48% | 83% | 95% | 0.05 pt |
| low | 50% | 85% | 97% | 0.05 pt |
| open (first bar) | 49% | 57% | 74% | 0.10 pt |

- **2024-2026: essentially exact.** 2025 matches on high, low and open on 249
  of 249 days to within 0.5 pt (one day off by more than 2 pt).
- **2022-2023: range slightly too narrow.** The minute data never goes beyond
  NSE's high/low but misses the extreme by a median 0.5 pt; 84 days miss by
  more than 2 pt (worst: 4 Apr 2022, high 27 pt short; 7 Sep 2022, low 35 pt
  short).
- **2017-2021: range slightly too wide, open differs.** Minute lows are below
  NSE's low on about half the days and highs above on about 12%, usually by
  under 0.5 pt; 79 days by more than 2 pt. The first bar's open differs from
  NSE's open by a median 1.3-3.4 pt, so the old data sampled ticks differently.
- **Bad ticks:** 23 Mar 2020 (high 208 pt above NSE's) and 7 Mar 2022 (high
  230 pt above), plus the two days already known below (24 Feb 2021, 4 Nov 2021).
- **Close is not comparable.** NSE's official close is a calculated value
  (based on the last 30 minutes of trading), not the last traded value, so
  the 15:29 bar is a median 7 pt away. This does not touch the backtests, which
  are flat by 15:15. On 30 Nov and 7 Dec 2026 NSE's close, which was also the
  day's official high, came in about 180 and 75 pt above the last minute bar, i.e. the move happened in the
  closing-price calculation, not in the minute data.

**Backtest impact: none on the verdict.** 258 days were flagged (high or low
off by more than 2 pt, or open off by more than 10 pt) and the headline
backtests re-run without them:

| data | period | ORB PF zero cost | ORB PF Dhan | UT 15m PF zero cost | UT 15m PF Dhan |
|---|---|---|---|---|---|
| all days | 2023-26 (out-of-sample) | 1.01 | 0.47 | 1.23 | 0.83 |
| flagged days removed | 2023-26 | 1.01 | 0.47 | 1.21 | 0.81 |
| all days | 2017-22 (in-sample) | 1.06 | 0.51 | 1.43 | 1.01 |
| flagged days removed | 2017-22 | 1.01 | 0.48 | 1.17 | 0.81 |

Out-of-sample results do not move. In-sample, UT Bot drops from 1.43 to 1.17
at zero cost, but that mostly reflects which days were dropped (the 2020 crash
and 2021-22 volatile sessions are where a trend follower earns), not a data
error favouring the strategy. Both strategies stay NO-GO.

## Check against an independent minute dataset

The backtests use [technovusin/nifty50-historical-data](https://github.com/technovusin/nifty50-historical-data)
(call it **A**). This note compares it with an independently collected dataset,
[sandeepkapri/Nifty50-Minute-Data](https://github.com/sandeepkapri/Nifty50-Minute-Data)
(**B**, Jan 2015 to 27 Mar 2024). Overlap: 3 Apr 2017 to 27 Mar 2024, 1,727 sessions.
Neither source is official, so A was also checked against NSE's official daily
index values for every session (next section). A check against Dhan's intraday
history is still pending.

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
