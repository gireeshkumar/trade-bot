# Buy support, sell resistance (Nifty, intraday): rules fixed before any result was seen

Written 2026-12-30, before the first run.

**Question.** Can Nifty be bought near support and sold near resistance (and the reverse), several times a day, for a profit after costs?

**Data.** Nifty 50 index, 1-minute candles, April 2017 to December 2026. Levels and signals on 5-minute candles, fills on 1-minute candles.
Real Dhan prices of at-the-money weekly options from 29 December 2021.

**Periods.** Rules are chosen on 2017-2022. 2023-2026 is run once, at the end, for the four finalists only.
(Other strategies were tested on 2023-2026 before; this one was not.)

**Levels.** Always computed at the close of the previous 5-minute candle. Support is the nearest level below that close, resistance the nearest above.
- `prev`: yesterday's high and low, and floor pivots P, S1, R1, S2, R2.
- `range`: today's high and low, ignoring the last 30 minutes, from 10:15.
- `swing`: turning points of the last 5 sessions (highest/lowest of 6 candles each side), where at least 2 lie within 0.05% of each other.

**Entry.** `touch`: resting order at the level, filled when the index trades 1 point (today's scale) through it.
`bounce`: a 5-minute candle comes within 0.25 ATR of the level, closes back on the right side, in its own direction and in the better half of its range; enter at the next minute's open.
Entries 09:45 to 14:45. One position at a time, at most one entry per 5-minute candle.

**Exit.** Stop = level (or the bounce candle's extreme if further) plus a buffer in 5-minute ATR(14). Target = opposite level less 0.25 ATR.
Skip if target distance / stop distance is below the minimum. Flat at 15:15. Stop is assumed first if both are hit in one minute.

**Sideways filter.** Over the last 12 candles, net move / sum of moves is at most 0.35, and today's range so far is at most the 10-day average daily range.

**Presets.** Plain: `prev`, touch, no filter, buffer 0.5, no minimum reward, no daily limit.
Careful: `range`, bounce, sideways filter, buffer 0.5, reward at least 1.5x risk, at most 3 trades, stop after 2 losses.

**Grid (2017-2022 only), 288 combinations.** level (3) x entry (2) x sideways filter (on/off) x buffer (0.5, 1, 2 ATR) x minimum reward (0 or 1.5) x daily limit (1, 2, 3, none).
The two-loss stop is on when a daily limit of 2 or 3 is set.
Finalists: the two presets, the best grid combination by t-statistic of net futures points, and the best by t-statistic after 6 points a trade (an option-like cost). At least 200 trades needed.

**Costs.** Futures: Dhan charges at December 2026 rates plus 1 point slippage per market or stop fill (about 15-17 points a trade).
Options: buy one at-the-money weekly call (long) or put (short), lot 65, real minute prices, 0.75 premium points slippage per side, Dhan option charges.
Points are scaled to today's index level.

**Random comparison.** Same days and number of trades, random time and direction, same stop and target distances; 500 runs.

**Pass mark (unseen years).** Net profit factor at least 1.2, t at least 2.5 (four finalists), at least 3 of 4 years positive, and better than 95% of random runs.
Judged separately for futures and for option buying.
