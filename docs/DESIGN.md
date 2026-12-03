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

## Key decisions

**1. The gate counts every formula as a trial; the effective count is only reported.**
The Deflated Sharpe needs *N*, the number of strategies tried; I use every distinct formula in the
ledger, not just the finalists. Near-copies aren't independent tries, so 0.2.0 added trial clusters:
a formula joins the first cluster whose leader's train returns it matches with |corr| > 0.7, or
starts a new one. I chose not to gate on the cluster count, because it is an estimate that depends
on the 0.7 threshold and, being first-match, on the order formulas are scored. Counting every
formula can only overstate *N*, so the gate errs towards "no". The reported figures show the cost:
on crypto, 7,376 formulas are about 1,197 independent bets, the luck bar drops from +1.88 to +1.64
a year, and the best formula's Deflated Sharpe rises from 0.64 to 0.80. Still a fail.

One deliberate deviation from the paper: it sets the luck bar from the variance of Sharpe ratios
*across* trials. When the search finds something real, dozens of variants of it inflate that
variance and the test punishes the discovery (on planted data it rejected a true Sharpe of 9).
I use the variance expected with no skill, 1/(T-1) for T days, and still store the paper's version.

**2. White's Reality Check is the gate, not Hansen's SPA.** SPA was the gate at first. It is
designed to be the more powerful test, because hopeless strategies don't dilute it. But a test's
*size* (how often it cries "found something" on pure noise) should match its stated 5%, and when I
measured it (`scripts/snoop_size.py`, 1,000 null simulations per setting, about 500 validation days
and 50 finalists), SPA rejected 8-9% of the time. The Reality Check held 4.5-6%. I gave up some
power for a gate whose false-alarm rate is what it claims. SPA is still computed and reported.

**3. Exact two-pass moments, even where a shortcut is faster.** `ts_std`, `ts_zscore`, `ts_corr`
and `ts_cov` compute each window's mean, then the squared deviations from it. Running updates (sums
of squares, even rolling Welford) lose relative precision when a quiet window follows a volatile
history at a high price level; the test suite checks a random walk at a price level of 5,000,000.
While working on 0.2.0 I also tried taking the window means from the rolling sums the engine keeps.
It was only about 5% faster, and it turned the exact 0 of a constant window's `ts_cov` into noise
around 1e-20. That matters because results get ranked across assets (by `rank`, and by the
backtest, which weights by rank): assets that should tie get an arbitrary order instead. I dropped
it and kept its regression test.

**4. Profile before optimising: no faster `rank`.** A radix-sort `rank` looked like the obvious
speed-up, since `rank` dominates the single-thread benchmark. Profiling the search showed otherwise:
at about 100 universe members a day, the time goes to the window operators and to allocating a new
panel per operator. I kept two smaller wins that change no output: `ts_argmax`/`ts_argmin` sweep
whole rows (54 -> 42 ms on the crypto panel at a 40-day window), and the backtest reuses the weight
ranks for the information coefficient, saving one sort per day. The acceptance check was that the
crypto ledger came out byte-for-byte identical to the published run.

**5. The holdout is sealed in code, not by convention.** The search and the firewall never receive
the holdout days: `mine` truncates the panel first. `unseal` opens it once; a second look needs
`--force`, and every look is logged in `holdout.json` and shown in the report. The panel's SHA-256
fingerprint is checked on unseal, and mining into an existing run directory is refused (a re-run is
another trial). The alternative, a date split I promise not to peek at, is exactly the leak the
project is about. The crypto holdout (May 2025 to September 2026) is still unopened.

**6. Delisted assets stay in.** Testing only on coins that still trade today flatters any strategy
(survivorship bias: the failures have quietly left the data). Binance's public dump keeps delisted
pairs, so the universe is rebuilt each day from what was tradable then, and a member with no
next-day return earns 0, as if sold at its last price. Reused tickers are split by the 7-day gap
rule (LUNAUSDT comes back 18 days after the May 2022 collapse as a different coin). For US equities
I ruled out yfinance for the same reason: no delisted tickers, and the wrong company for reused ones.

## Limitations

- **Crypto only so far.** US equities are planned (point-in-time S&P 500 membership plus Tiingo,
  which carries delisted tickers) but not built.
- **One real run, price and volume only.** Zero survivors means no edge for daily, delay-1,
  price/volume formulas at 10 bps on this universe, not that crypto has none. Each new search on
  the same panel is another trial, and the holdout is the last clean test.
- **Simple costs.** Daily bars, a flat cost per unit of turnover, no market impact or borrow
  costs. A delisted asset is assumed sold at its last close; real exits can be worse.
- **The seal is an honour system** with an audit trail (look log, panel fingerprint), not cryptography.
- **`falsealpha eval` looks aren't counted.** Hand-testing ideas on validation is a search the
  firewall can't see. Trial clusters, as noted above, are only an estimate.
- **Reproducible per platform only.** A seed gives the same run at any thread count, but C++
  standard libraries draw random numbers differently, so results can differ across platforms.

## What I'd do differently, and next

- **Smaller commits and a decision log from day one.** Most of the code landed in a few large
  commits written with AI coding agents. The reasoning ended up in PR descriptions and my own notes,
  and this file was written afterwards. An independent review before 0.1.0 found five bugs (among
  them an off-by-one in the gap rule and `ts_delay`/`ts_delta` not checking the whole window);
  smaller commits would have made them easier to trace to a change.
- **Measure a test's size before choosing it.** I picked SPA as the gate first and measured later.
- **Next:** cut per-operator allocation (where profiling says the time goes); count `eval` looks
  in the ledger; US equities; and a search I commit to in advance (for example same-day trading, or
  funding-rate, open-interest and basis inputs) before the crypto holdout is opened.

## Testing

- **28 Catch2 test cases** (`cpp/tests/`), run in CI under AddressSanitizer and UBSan on Ubuntu
  and macOS: parser round-trip and canonical form, a look-ahead property test (perturb every input
  after day *k*; no output up to *k* may move), the precision traps above, the paper's worked
  Deflated Sharpe example (0.9004), size and power of the snooping tests, planted-alpha recovery.
- **98 pytest tests** (`tests/`; 97 pass, 1 skips a window below an operator's minimum), on Python
  3.10 and 3.13. 78 compare operators with an independent loop-per-window numpy reference to 1e-9;
  the rest cover the firewall end to end (planted alpha survives, noise doesn't, the holdout opens
  once), the Binance loader, the CLI and the benchmark.
- Slower checks live in `scripts/`: `noise_calibration.py` (30 noise panels), `snoop_size.py`.
