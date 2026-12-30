# trade-bot

Automated Nifty intraday trading research for Dhan. Strategy under test:
Opening Range Breakout (09:15-09:30) + VWAP filter + UT Bot trend filter,
stop 1.5x ATR(14), target 1.5x stop, max 2 entries a day, Rs 3,000 daily loss
cap, flat by 15:15 IST. Ported from the TradingView Pine script
"Nifty ORB + VWAP + UT (backtest)".

**No orders are placed by anything in this repo's backtest. No broker
credentials are used.**

## Layout

| Path | What |
|---|---|
| `tradebot/indicators.py` | ATR (Wilder RMA, like `ta.atr`), daily VWAP of hlc3, UT Bot trailing stop |
| `tradebot/strategy.py` | `StrategyParams` (mirrors the Pine inputs) and `compute_signals(df, params)`; shared with the live/dry-run bot |
| `backtest/data.py` | Downloads Nifty 50 1-minute data and builds 5-minute bars |
| `backtest/costs.py` | Dhan futures charges (brokerage, STT, exchange, SEBI, stamp, GST) and slippage |
| `backtest/engine.py` | Bar-by-bar simulator with the Pine risk rules |
| `backtest/metrics.py` | Profit factor, win rate, drawdown, Sharpe, by-year table |
| `backtest/options_estimate.py` | Rough re-pricing of trades as ATM option buys |
| `backtest/run.py` | Runs the whole study and writes `docs/backtest_results.md` |
| `backtest/ut_only.py` | UT Bot on its own (stop-and-reverse, 5 and 15 min), writes `docs/ut_bot_results.md` |
| `tests/` | Unit tests (`pytest`) |

## Run it

```sh
pip install -e .[dev]
pytest
python -m backtest.run          # first run clones the data into data/ (~60 MB), ~2 min
```

## Backtest verdict: NO-GO

Out-of-sample (2023-01 to 2026-12), Pine defaults, current Dhan futures costs, 1 lot (65):

| | value |
|---|---|
| Trades | 1,303 (about 330 a year) |
| Win rate | 35.1% |
| Profit factor, net of costs | **0.47** (bar was > 1.3) |
| Profit factor before charges (slippage only) | 0.92 |
| Profit factor with zero costs and zero slippage | 1.01 |
| Net P&L | -Rs 12.7 lakh |
| Max drawdown | -Rs 12.8 lakh (6x the Rs 2 lakh capital in the Pine) |

Full tables: [docs/backtest_results.md](docs/backtest_results.md).

What the numbers say:

1. **There is no edge before costs.** With zero costs the rules break even
   (PF 1.01-1.03) over 2017-2026. Every year from 2017 to 2026 except 2022
   is below PF 1 even before brokerage and taxes (1 pt slippage only).
2. **Costs make it much worse.** Since STT on futures went to 0.05% (1 Apr
   2026), a Nifty futures round trip costs about Rs 1,000, roughly 13-15 index
   points, against an average stop of 35 points. That is about 40% of the
   risk per trade. With the old 0.02% STT it is still PF 0.64.
3. **Tuning does not rescue it.** A 432-combination sweep on 2017-2022 only
   (UT key, fresh UT signal, OR width filter, stop multiple, reward:risk,
   entry cut-off) found **no** combination with net PF above 1. The best
   (PF 0.99 in-sample: fresh UT signal, 2x ATR stop, 3R target, entries only
   until 11:00) fell to **PF 0.64 out-of-sample**.
4. **The VWAP filter barely matters.** On 2026 data (the only year with
   volume), real-volume VWAP and an equal-weight proxy gave identical trades:
   a close above the opening-range high is almost always above VWAP anyway.
5. **Options would likely be worse, not better.** Option charges are far
   lower (about Rs 70 vs Rs 870 a round trip), but an ATM buy captures only
   about half the move and pays theta. Re-pricing the same trades with delta
   0.5 and 35 points/day theta gives PF about 0.4. A real options backtest
   would need historical option prices, which this repo does not have.

## UT Bot on its own: NO-GO

Long on UT Buy, short on UT Sell (stop-and-reverse), no ORB, VWAP, stop or
target, flat by 15:15. Key value (0.5-4) and ATR period (5-30) tuned on
2017-2022 only, on 5-minute and 15-minute bars. Full tables:
[docs/ut_bot_results.md](docs/ut_bot_results.md).

| Out-of-sample 2023-26, current Dhan costs | trades | win rate | net PF | PF at zero cost |
|---|---|---|---|---|
| 5 min, default key 1 / ATR 10 | 8,335 | 23.1% | 0.38 | |
| 15 min, default key 1 / ATR 10 | 2,503 | 32.6% | 0.63 | |
| 5 min, in-sample best key 4 / ATR 14 | 1,203 | 39.8% | 0.74 | 1.14 |
| 15 min, in-sample best key 3 / ATR 10 | 661 | 43.0% | **0.83** | 1.23 |

- Unlike the ORB version, UT Bot alone does show a small edge before costs:
  50 of 60 settings were above PF 1 out-of-sample at zero cost. Wider keys
  (3-4) and 15-minute bars work best, because they trade less.
- Costs wipe it out. No setting reached net PF 1 out-of-sample (0 of 60).
  The best one makes about 8 index points per trade before costs, against
  13-15 points of charges per futures round trip. With the pre-April 0.02% STT it
  would be roughly break-even (PF 0.98).

## Data and its limits

- Source: [technovusin/nifty50-historical-data](https://github.com/technovusin/nifty50-historical-data)
  (MIT), NIFTY 50 **spot index** 1-minute OHLC from 3 Apr 2017 to 18 Dec 2026,
  resampled to 5-minute bars. 2,396 full sessions, no gaps found.
- Checked against NSE's official daily high/low/open for all 2,403 sessions
  and against an independent minute dataset: exact from 2024, within a point
  on almost all earlier days, a few bad ticks; verdicts unchanged. See
  [docs/data_validation.md](docs/data_validation.md).
- It is the index, not futures. Futures track the index intraday with a small,
  slowly moving premium, so breakout timing and point moves are close, but the
  futures' own wicks and opening gaps can differ slightly.
- The index has no volume before 2026, so VWAP uses equal weights for those
  years (TradingView's `ta.vwap` would be blank on the index and take no trades,
  which is why the Pine says to use NIFTY1!). The 2026 check above shows this
  does not change the trades.
- Costs at December 2026 rates are applied to every year, since the question is
  whether it works going forward. Quantity is fixed at today's lot of 65.
- Slippage 1 point per market or stop fill; target fills at the limit price.
  If a bar touches both stop and target, the stop is assumed first (this never
  happened on a trade in this data).

## Differences from the Pine script

- Stop and target are active from the entry bar (a live bot places them with
  the entry); TradingView arms `strategy.exit` one bar later.
- Square-off at the open of the 15:15 bar (flat by 15:15), about 5 minutes
  earlier than the Pine.
- The daily loss cap counts realised net P&L plus open mark-to-market at each
  bar close, and closes at the next open, similar to `strategy.risk.max_intraday_loss`.

## Option selling study (Dec 2026)

Real NIFTY option prices from NSE's daily F&O files, 2019 to 2026. Full tables:
[docs/option_selling_results.md](docs/option_selling_results.md).

```sh
python -m backtest.options_data           # downloads NSE files into data/, about 10 minutes
python -m backtest.option_selling_report  # first run also downloads three other indices, about 15 minutes
```

Result: the expiry-eve trend spread made PF 1.46 after costs on Nifty (410 trades), 1.30 on Bank,
Fin and Midcap Nifty, but only 0.94 on their days that did not overlap a Nifty trade. Worth paper
trading, not yet proven.

### Deep review (24 Dec 2026)

`python -m backtest.option_selling_review` writes [docs/option_selling_review.md](docs/option_selling_review.md).
Stops, a volatility filter, a trend-agreement filter and other strikes did not beat the expiry-eve
rules on both Nifty and the other indices. A monthly put-spread ladder is nearly uncorrelated with
it (0.09) and lifts the combined Sharpe from about 1.0 to about 1.5 in the backtest.

## Paper trading the Expiry-Eve Trend Spread

`tradebot/paper.py` reads live Dhan prices and writes a paper ledger. It has no order code at all.

```
export DHAN_CLIENT_ID=...  DHAN_ACCESS_TOKEN=...      # token lasts about 24 hours
python -m tradebot.paper entry --dry-run   # show today's trade without saving
python -m tradebot.paper entry             # 3:00-3:25 PM IST on the session before Nifty expiry
python -m tradebot.paper settle            # after the expiry day's close (uses NSE's official close)
python -m tradebot.paper show
```

Fills are pessimistic: the sold option at the bid, the bought option at the ask. The ledger is
`/mnt/project-files/paper-trading/ledger.jsonl` (override with `TRADEBOT_PAPER_LEDGER`).
The entry-day check counts weekdays only, so pass `--force` when a holiday moves the expiry eve.

## Buy support, sell resistance: NO-GO

Intraday range trading on Nifty, 288 versions chosen on 2017-2022, four finalists run once on 2023-2026.
About zero before costs and a loss after them, as futures and as bought options:
[docs/range_trading_results.md](docs/range_trading_results.md).
