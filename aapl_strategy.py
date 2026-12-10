"""AAPL 30秒/3分钟价格动量＋30秒成交量确认：理论中间价回测。Run directly in PyCharm. Research backtest only; no broker connection.
依赖 pandas numpy pyarrow duckdb。复用已有事件缓存，默认运行训练集和验证集，测试集不运行，不扫描原始CSV。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# Local paths only. Market data are intentionally excluded from the repository.
TRADES = ROOT / 'data/trades_clean_rth.parquet'
BASE_RESULTS = ROOT / 'data/quotes'
SIGNAL_SOURCE = ROOT / 'data/volume_signals'
OUTPUT = ROOT / 'outputs'

# Optional private JSON settings let you reuse existing files without moving them.
# Copy config_local.example.json to config_local.json and edit its paths in PyCharm.
PRIVATE_CONFIG = ROOT / 'config_local.json'
if PRIVATE_CONFIG.is_file():
    config = json.loads(PRIVATE_CONFIG.read_text(encoding='utf-8'))
    for key, variable in (('signal_dir', 'SIGNAL_SOURCE'),
                          ('trades_parquet', 'TRADES'),
                          ('quotes_dir', 'BASE_RESULTS'),
                          ('output_dir', 'OUTPUT')):
        if key in config:
            value = Path(config[key]).expanduser()
            globals()[variable] = value if value.is_absolute() else ROOT / value

PRICE_LOOKBACK_SECONDS = 180
START, END = '2026-08-03', '2026-09-15'  # 训练与验证；禁止将默认区间扩至测试集
BUY_VOLUME_THRESHOLD = 0.70
VENUE = 'Q'  # 同场所成交匹配同场所BBO，不冒充NBBO
STEP_SECONDS = 30
SIGNAL_WINDOW_SECONDS = 30
MAX_QUOTE_AGE_SECONDS = 1
HOLD_SECONDS = 60  # 默认成交后持有60秒，退出至少延迟一根bar
SHARES = 100
FEE_PER_SIDE = 0.0  # 理论回测：无任何交易费用
BORROW_ANNUAL = 0.0
ALLOW_SHORT = True  # 假设可借券
CAPITAL = 100_000.0
NY = 'America/New_York'


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def prepare_quote_events(con):
    """只读取已成功生成的报价事件缓存，不重扫原始CSV。"""
    import pyarrow.parquet as pq
    cache = BASE_RESULTS / 'nasdaq_quote_events.parquet'
    meta = BASE_RESULTS / 'quote_cache_settings.json'
    if not cache.is_file() or not meta.is_file():
        raise FileNotFoundError('请先确认原策略的股票事件缓存和设置文件存在。')
    settings = json.loads(meta.read_text())
    if settings['start'] > START or settings['end'] < END or settings['venue'] != VENUE:
        raise ValueError('旧报价缓存日期或场所不覆盖本次研究。')
    p = pq.ParquetFile(cache)
    if p.metadata.num_rows == 0:
        raise ValueError('报价缓存为空。')
    print(f'复用报价事件缓存：{p.metadata.num_rows:,} 行', flush=True)
    return cache


def classify_trades(trades, quotes):
    """用严格早于成交时间、年龄<=1秒的同场所BBO中点推断方向。"""
    quotes = quotes.sort_values(['ts', 'seq'], kind='stable').drop_duplicates('ts', keep='last').copy()
    quotes['quote_ok'] = (quotes['condition_ok'].eq(True)
        & np.isfinite(quotes[['bid', 'ask', 'bid_size', 'ask_size']]).all(axis=1)
        & quotes['bid'].gt(0) & quotes['ask'].gt(quotes['bid'])
        & quotes['bid_size'].gt(0) & quotes['ask_size'].gt(0))
    quotes = quotes.rename(columns={'ts': 'quote_ts'})
    trades = trades.sort_values(['ts', 'seq'], kind='stable').copy()
    matched = pd.merge_asof(trades, quotes.drop(columns='seq'),
        left_on='ts', right_on='quote_ts', direction='backward',
        allow_exact_matches=False, tolerance=pd.Timedelta(seconds=MAX_QUOTE_AGE_SECONDS))
    mid = (matched['bid'] + matched['ask']) / 2
    # 锁定/交叉/陈旧/无效报价、中点成交均为unknown；不伪造原始订单类型。
    matched['sign'] = np.where(matched['quote_ok'].eq(True),
                              np.sign(matched['price'] - mid), 0).astype(int)
    return matched, quotes


def make_signals(trades, quotes, date):
    """汇总[t-30秒,t)全部同场所成交；未知方向不进买卖分母，另存覆盖率。"""
    grid = pd.date_range(f'{date} 09:30:00', f'{date} 16:00:00', freq='30s', inclusive='left')
    # pandas新版本date_range可能默认微秒；asof两侧必须统一为纳秒。
    grid = grid.astype('datetime64[ns]')
    decision = pd.DataFrame({'ts': grid})
    quotes = quotes.copy()
    quotes['quote_ts'] = quotes['quote_ts'].astype('datetime64[ns]')
    times = trades['ts'].to_numpy(dtype='datetime64[ns]')
    counts = []
    signs = trades['sign'].to_numpy()
    sizes = trades['size'].to_numpy(dtype=float)
    prefix_buy = np.r_[0., np.cumsum(np.where(signs == 1, sizes, 0.))]
    prefix_sell = np.r_[0., np.cumsum(np.where(signs == -1, sizes, 0.))]
    prefix_total = np.r_[0., np.cumsum(sizes)]
    for ts in grid:
        stop = np.searchsorted(times, ts.to_datetime64(), side='left')
        lower = ts.to_datetime64() - np.timedelta64(SIGNAL_WINDOW_SECONDS, 's')
        start = np.searchsorted(times, lower, side='left')
        fresh = stop > start
        buy = float(prefix_buy[stop] - prefix_buy[start]) if fresh else 0.
        sell = float(prefix_sell[stop] - prefix_sell[start]) if fresh else 0.
        total = float(prefix_total[stop] - prefix_total[start]) if fresh else 0.
        known = buy + sell
        share = buy / known if known > 0 else np.nan
        direction = (1 if share >= BUY_VOLUME_THRESHOLD else
                     -1 if share <= 1-BUY_VOLUME_THRESHOLD else 0) if fresh and known > 0 else 0
        counts.append((buy, sell, known / total if total > 0 else np.nan,
                       share, int(stop-start), bool(fresh), direction))
    decision[['buy_volume', 'sell_volume', 'classified_volume_fraction',
              'buy_volume_share', 'window_trade_count', 'window_has_trades', 'signal']] = pd.DataFrame(counts, index=decision.index)
    bars = pd.merge_asof(decision, quotes.sort_values('quote_ts'), left_on='ts', right_on='quote_ts',
        direction='backward', allow_exact_matches=False,
        tolerance=pd.Timedelta(seconds=MAX_QUOTE_AGE_SECONDS))
    return bars


def simulate_day(bars, date):
    rows, unresolved = [], []
    position, pending = None, None
    diag = dict(signals=0, attempted_entries=0, valid_mid_entry=0, completed_trades=0)
    for r in bars.itertuples(index=False):
        ts = r.ts
        if position is not None:
            d, entered, entry_px, signal_ts = position
            # 到期前一根bar请求退出，最早在目标持有时刻成交；报价不足则继续等。
            due = ts >= entered + pd.Timedelta(seconds=HOLD_SECONDS)
            eod = ts >= pd.Timestamp(f'{date} 15:55:00')
            if (due or eod) and r.theoretical_quote_ok:
                px = (r.bid + r.ask) / 2
                gross = d * (px-entry_px) * SHARES
                held = (ts-entered).total_seconds()
                borrow = entry_px * SHARES * BORROW_ANNUAL * held/(365*86400) if d == -1 else 0.
                rows.append(dict(trade_date=date, direction=d, signal_ts=signal_ts,
                    entry_ts=entered, exit_ts=ts, entry_price=entry_px, exit_price=px,
                    held_seconds=held, gross_pnl=gross, fees=2*FEE_PER_SIDE,
                    borrow_cost=borrow, net_pnl=gross-2*FEE_PER_SIDE-borrow))
                diag['completed_trades'] += 1
                position = None
            # 平仓bar不立即反手。
            continue
        if pending is not None:
            d, signaled = pending
            pending = None
            diag['attempted_entries'] += 1
            if r.theoretical_quote_ok and ts < pd.Timestamp(f'{date} 15:50:00'):
                diag['valid_mid_entry'] += 1
                px = (r.bid + r.ask) / 2
                position = (d, ts, px, signaled)
                continue
        if r.signal and ts < pd.Timestamp(f'{date} 15:49:30') and (r.signal == 1 or ALLOW_SHORT):
            pending = (r.signal, ts)
            diag['signals'] += 1
    if position is not None:
        unresolved.append(dict(trade_date=date, direction=position[0], entry_ts=position[1], entry_price=position[2]))
    return rows, unresolved, diag


def performance(trades, dates, unresolved):
    pnl = pd.Series(0., index=pd.Index(dates, name='trade_date'))
    if not trades.empty:
        grouped = trades.groupby('trade_date').net_pnl.sum()
        pnl.loc[grouped.index] = grouped
    daily = pnl.rename('net_pnl').to_frame()
    daily['return_on_fixed_capital'] = pnl / CAPITAL
    if unresolved:
        daily.loc[daily.index >= unresolved[0]['trade_date'], :] = np.nan
    r = daily.return_on_fixed_capital
    sd = r.std(ddof=1)
    sharpe = float(np.sqrt(252)*r.mean()/sd) if not unresolved and len(trades) and len(r)>1 and sd>0 else None
    return daily.reset_index(), dict(completed_trades=len(trades),
        closed_trade_net_pnl=float(trades.net_pnl.sum()) if not trades.empty else 0.,
        annualized_daily_sharpe=sharpe, complete_period=not unresolved)


def confirm_with_price(bars):
    """只使用当前和恰好3分钟前的有效中间价，不前填、不跨日。"""
    bars = bars.copy()
    mid = ((bars.bid + bars.ask) / 2).where(bars.theoretical_quote_ok)
    history = pd.Series(mid.to_numpy(), index=pd.DatetimeIndex(bars.ts))
    if history.index.duplicated().any():
        raise ValueError('重复时间戳。')
    earlier = history.reindex(pd.DatetimeIndex(bars.ts) - pd.Timedelta(seconds=PRICE_LOOKBACK_SECONDS))
    momentum = mid.to_numpy() / earlier.to_numpy() - 1
    bars['price_momentum_3min'] = momentum
    bars['volume_signal'] = bars.signal
    bars['signal'] = bars.volume_signal.where(
        np.isfinite(momentum) & (bars.volume_signal.to_numpy() * momentum > 0), 0)
    return bars


def load_volume_window_signals(date):
    """已有30秒成交量信号就复用，否则从现有Trades/报价Parquet构建当日信号。"""
    local = OUTPUT / 'raw_volume_signals' / f'signals_{date}.parquet'
    for path in (SIGNAL_SOURCE / f'signals_{date}.parquet', local):
        if path.is_file():
            return pd.read_parquet(path).sort_values('ts').reset_index(drop=True)
    import duckdb
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='2GB'")
        con.execute('SET threads=2')
        quote_file = prepare_quote_events(con)
        trades = con.execute(f"SELECT ts,seq,price,size FROM read_parquet({sql_string(TRADES)}) "
            f"WHERE DATE={sql_string(date)} AND EX={sql_string(VENUE)} AND usable AND rth ORDER BY ts,seq").fetchdf()
        quotes = con.execute(f"SELECT * EXCLUDE(trade_date) FROM read_parquet({sql_string(quote_file)}) "
            f"WHERE trade_date={sql_string(date)} ORDER BY ts,seq").fetchdf()
    finally:
        con.close()
    if trades.empty or quotes.empty:
        raise ValueError(f'{date}: 缺少成交或报价，不能当作零收益日。')
    for frame in (trades,quotes):
        frame['ts'] = frame.ts.astype('datetime64[ns]')
    classified, quotes = classify_trades(trades, quotes)
    bars = make_signals(classified, quotes, date)
    local.parent.mkdir(parents=True,exist_ok=True)
    bars.to_parquet(local,index=False)
    return bars


def run_cached_signals():
    """只复用已生成的30秒全窗口信号，不重读原始Trades或Quotes。"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if END > '2026-09-15':
        raise ValueError('本保存版不运行9/16起测试集。')
    dates = [d.date().isoformat() for d in pd.date_range(START, END, freq='B')
             if d.date().isoformat() != '2026-09-07']  # 劳动节休市，不算零收益日
    records, unresolved, audit = [], [], []
    for date in dates:
        bars = load_volume_window_signals(date)
        if bars['ts'].duplicated().any():
            raise ValueError(f'{date}: duplicate timestamps in signal cache.')
        if 'window_trade_count' not in bars:
            raise ValueError('信号文件不是过去30秒窗口版本，不能使用最近7笔版本替代。')
        bars['ts'] = pd.to_datetime(bars.ts).astype('datetime64[ns]')
        bars['quote_ts'] = pd.to_datetime(bars.quote_ts).astype('datetime64[ns]')
        age = (bars.ts - bars.quote_ts).dt.total_seconds()
        bars['theoretical_quote_ok'] = (
            bars.condition_ok.eq(True)
            & np.isfinite(bars[['bid','ask']]).all(axis=1)
            & bars.bid.gt(0) & bars.ask.ge(bars.bid)
            & age.gt(0) & age.le(MAX_QUOTE_AGE_SECONDS))
        bars = confirm_with_price(bars)
        bars.to_parquet(OUTPUT / f'signals_{date}.parquet', index=False)
        # 不使用执行价差上限或挂单量；只排除无效/陈旧报价。
        rows, remaining, counts = simulate_day(bars, date)
        records.extend(rows)
        unresolved.extend(remaining)
        audit.append({'trade_date': date, **counts})
        print(date, counts, flush=True)
        if unresolved:
            break
    columns = ['trade_date','direction','signal_ts','entry_ts','exit_ts',
               'entry_price','exit_price','held_seconds','gross_pnl','fees','borrow_cost','net_pnl']
    trades = pd.DataFrame(records, columns=columns)
    daily, metrics = performance(trades, dates, unresolved)
    trades.to_csv(OUTPUT / 'trades.csv', index=False)
    daily.to_csv(OUTPUT / 'daily_returns.csv', index=False)
    pd.DataFrame(audit).to_csv(OUTPUT / 'daily_diagnostics.csv', index=False)
    summary = {
        'mode': 'theoretical_mid_price_backtest', 'sample': 'August train and September 1-15 validation; test excluded',
        'start':START, 'end':END, 'metrics':metrics, 'unresolved':unresolved,
        'settings': {'price_lookback_seconds':PRICE_LOOKBACK_SECONDS,
            'price_rule':'volume_signal * three_minute_return > 0',
            'signal_window_seconds':30, 'decision_step_seconds':30,
            'buy_volume_threshold':0.7, 'sell_volume_threshold':0.3,
            'entry_delay_seconds':30, 'minimum_holding_seconds':60,
            'shares':100, 'reference_capital':CAPITAL,
            'fees':0, 'borrow_rate':0, 'slippage':0, 'depth_check':False,
            'execution_spread_cap':None, 'sharpe_benchmark':0},
        'limitations': ['Mid-price fills are theoretical, not executable bid/ask fills.',
            'Borrow and liquidity assumed unlimited; no cash financing or margin model.',
            'Signals still infer aggressor side from historical Nasdaq Q quotes.',
            'Invalid or stale quotes delay exits; incomplete positions suppress Sharpe.',
            'Validation of frozen three-minute rule; no independent test. Validation period was inspected for earlier strategy versions.']}
    (OUTPUT / 'summary.json').write_text(json.dumps(summary,indent=2,default=str,allow_nan=False))
    split_metrics = []
    for label, lo, hi in (('train','2026-08-03','2026-08-31'),
                          ('validation','2026-09-01','2026-09-15')):
        subset_dates = [d for d in dates if lo <= d <= hi]
        if not subset_dates:
            continue
        subset = trades.loc[trades.trade_date.between(lo,hi)]
        affected = [r for r in unresolved if r['trade_date'] <= hi]
        split_daily, split_report = performance(subset,subset_dates,affected)
        split_daily.to_csv(OUTPUT/f'{label}_daily_returns.csv',index=False)
        subset.to_csv(OUTPUT/f'{label}_trades.csv',index=False)
        split_metrics.append({'sample':label,'start':lo,'end':hi,**split_report})
    pd.DataFrame(split_metrics).to_csv(OUTPUT/'train_validation_summary.csv',index=False)
    print(pd.DataFrame(split_metrics).to_string(index=False))
    print(metrics)
    print('Outputs:', OUTPUT)
    return trades, daily, metrics


def main():
    run_cached_signals()


if __name__ == '__main__':
    main()
