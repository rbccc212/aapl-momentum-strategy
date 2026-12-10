# Local data inputs

Market data and derived signal snapshots are not distributed in this repository.
Use your own authorized inputs. Do not upload them to the public repository.

## Preferred input: precomputed volume signals

One Parquet file per day named `signals_YYYY-MM-DD.parquet`, placed in
`data/volume_signals/` or the configured `signal_dir`.

Required columns: `ts`, `quote_ts`, `bid`, `ask`, `condition_ok`, `signal`,
`window_trade_count`. For rebuilding or robustness checks, also include
`buy_volume_share`, `buy_volume`, `sell_volume`, and
`classified_volume_fraction`.

The input `signal` must be the **volume-only** signal from all trades in
`[t - 30 seconds, t)`, not the seven-trade version and not an already
price-filtered signal. A 30-second grid must be retained, including invalid
quote rows. Timestamps use New York local wall time with nanosecond precision.

## Optional rebuild inputs

- `trades_clean_rth.parquet`: `DATE`, `EX`, `ts`, `seq`, `price`, `size`,
  `usable`, `rth`. Trades must already be conservatively cleaned and exact
  duplicates removed; same-time different trades must not be collapsed.
- `quotes/nasdaq_quote_events.parquet`: `trade_date`, `ts`, `seq`, `bid`,
  `ask`, `bid_size`, `ask_size`, `condition_ok`.
- `quotes/quote_cache_settings.json`: keys `start`, `end`, `venue`.

Quote events must include invalidations. `condition_ok` represents regular,
non-cancelled quotes. Nasdaq Q (`EX == "Q"`) is the supported venue.
Raw WRDS files are not re-scanned by this project.
