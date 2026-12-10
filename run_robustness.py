"""仅训练期局部参数敏感性。不是重新优化，不读取验证/测试数据。
Run next to aapl_strategy.py. Training data only; no parameter reselection.
"""
from pathlib import Path
from itertools import product
import runpy
import json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'outputs/robustness'


def main():
    engine=runpy.run_path(str(ROOT/'aapl_strategy.py'),run_name='engine')
    SIGNAL_SOURCE = engine['SIGNAL_SOURCE']
    dates=[d.date().isoformat() for d in pd.date_range('2026-08-03','2026-08-31',freq='B')]
    params=list(product((120,180,300),(.65,.70,.75),(30,60,120)))
    records={x:[] for x in params}; residual={x:[] for x in params}
    for date in dates:
        b=pd.read_parquet(SIGNAL_SOURCE/f'signals_{date}.parquet').sort_values('ts').reset_index(drop=True)
        for c in ('ts','quote_ts'):
            b[c]=pd.to_datetime(b[c]).astype('datetime64[ns]')
        age=(b.ts-b.quote_ts).dt.total_seconds()
        b['theoretical_quote_ok']=(b.condition_ok.eq(True)&np.isfinite(b[['bid','ask']]).all(axis=1)
            &b.bid.gt(0)&b.ask.ge(b.bid)&age.gt(0)&age.le(1))
        mid=((b.bid+b.ask)/2).where(b.theoretical_quote_ok)
        history=pd.Series(mid.to_numpy(),index=pd.DatetimeIndex(b.ts))
        for lookback,threshold,hold in params:
            key=(lookback,threshold,hold)
            if residual[key]:
                continue
            past=history.reindex(pd.DatetimeIndex(b.ts)-pd.Timedelta(seconds=lookback))
            momentum=mid.to_numpy()/past.to_numpy()-1
            v=b.buy_volume_share
            signal=np.where(v.ge(threshold),1,np.where(v.le(1-threshold),-1,0))
            signal=np.where(np.isfinite(momentum)&(signal*momentum>0),signal,0)
            bars=b.copy();bars['signal']=signal
            engine['simulate_day'].__globals__['HOLD_SECONDS']=hold
            rows,remaining,_=engine['simulate_day'](bars,date)
            records[key].extend(rows);residual[key].extend(remaining)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    summary=[]
    for lookback,threshold,hold in params:
        key=(lookback,threshold,hold)
        t=pd.DataFrame(records[key],columns=['trade_date','direction','signal_ts','entry_ts','exit_ts',
            'entry_price','exit_price','held_seconds','gross_pnl','fees','borrow_cost','net_pnl'])
        d,m=engine['performance'](t,dates,residual[key])
        tag=f'L{lookback}_V{threshold:.2f}_H{hold}'
        d.to_csv(OUTPUT/f'{tag}_daily.csv',index=False)
        summary.append({'lookback_seconds':lookback,'volume_threshold':threshold,'hold_seconds':hold,**m})
    pd.DataFrame(summary).to_csv(OUTPUT/'training_robustness_27.csv',index=False)
    (OUTPUT/'settings.json').write_text(json.dumps({'sample':'August training only',
        'parameter_search_for_selection':False,'test_evaluated':False,
        'caveat':'Local sensitivity after prior training-set exploration; not independent evidence.'},indent=2))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':
    main()
