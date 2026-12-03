# Design notes

Why falsealpha is built the way it is, what I chose not to do, and what I would change.
Numbers here come from the README, the commit history and the PR descriptions.

## What it is

falsealpha searches thousands of formulaic trading signals with genetic programming in C++20,
logs every formula it tries, and then runs the finalists through an "overfitting firewall" that
keeps a signal only if it beats the luck it took to find it.

Headline result (README): on every Binance USDT pair that was ever in the daily top 100 by dollar
volume (2,465 days x 570 assets, delisted coins included, 10 bps costs), the search tried 7,376
formulas and nothing survived. The best one earned a train Sharpe of +2.06 a year; the firewall
rejected it on the training data (Deflated Sharpe 0.64), and over the next 16 months, which the
search never saw, it lost money (-1.08 a year). On 30 pure-noise panels the firewall let through
0 formulas.

## Architecture

```
Binance dump ─► Panel (.npz) ─► train │ validation │ holdout (cut off before the search runs)
                                  │          │            │
                     C++ GP search,    firewall scores   `falsealpha unseal`
                     trial ledger      the finalists     opens it once, logged
```

**C++ core (`cpp/`, built as a static library).**
- `expr`: the formula language (Alpha101-style: `rank`, `ts_delta`, `ts_corr`, `decay_linear`, ...).
  Parser, tree and a canonical printer, so `a + b` and `b + a` are the same formula.
- `ops` / `eval`: operators over a time-major T x N panel (one contiguous row of assets per day):
  O(1) rolling sums rebuilt every 512 steps against drift, van Herk / Gil-Werman sliding min/max,
  exact two-pass moments. Repeated subtrees within a formula are evaluated once.
- `score`: the backtest. Weights are the signal's cross-sectional rank, demeaned and scaled to
  gross 1 (dollar-neutral long-short), traded a day after the signal, cost per unit of turnover.
- `gp`: the search. Tournament selection, subtree crossover, point / subtree / hoist mutation, a
  parsimony penalty and a novelty penalty against a hall of fame (no two finalists with
  |corr| > 0.7). Formulas are scored in parallel, deterministically for a given seed. Every
  distinct formula goes into the **trial ledger**, and each one is assigned to a trial cluster.
- `stats`: Deflated Sharpe, PBO by combinatorially symmetric cross-validation, White's Reality
  Check and Hansen's SPA with a stationary bootstrap.

**Python layer (`src/falsealpha/`).** pybind11 bindings (the GIL is released during C++ work),
`Panel` (numpy arrays plus a point-in-time universe mask, with a SHA-256 fingerprint), synthetic
"noise" and "planted alpha" panels, the Binance loader, the firewall, run directories, an HTML
report, the CLI and a benchmark against pandas.

**Data loading.** `binance.py` downloads daily candles for every USDT spot pair from Binance's
public dump, drops stablecoins, fiat pairs and leveraged tokens, handles the 2025 switch from
millisecond to microsecond timestamps, and builds each day's universe from data up to that day
(top 100 by trailing 30-day dollar volume, at least 60 days of history).

**Firewall and holdout flow (`run.py`, `firewall.py`).** The panel is split 60 / 20 / 20 into
train, validation and holdout. `mine` hands the search a panel physically truncated before the
holdout, and drops the last `delay + 1` train days so train returns can't overlap validation.
A finalist survives only if it passes all of:
1. train Deflated Sharpe >= 0.95 (Deflated Sharpe: the probability that the true Sharpe beats
   the best Sharpe you'd expect by luck from that many tries), counting every formula in the ledger;
2. a positive validation Sharpe with Deflated Sharpe >= 0.95, deflated for the number of finalists;
3. White's Reality Check on validation at p < 0.05 (does the best finalist beat doing nothing,
   allowing for having looked at all of them?). This is a global gate: if it fails, nothing survives.

PBO (probability of backtest overfitting: how often the in-sample best finalist lands in the
bottom half out of sample) and Hansen's SPA test are reported but don't decide anything.
`unseal` scores the survivors and their equal-risk combination on the holdout once.
