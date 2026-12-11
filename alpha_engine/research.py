"""Read-only intraday research; never submits orders."""
import argparse
import os
import json
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed
from xgboost import XGBRegressor

def features(bars):
    # Restrict to regular session; labels never cross session boundaries.
    bars = bars.sort_index().tz_convert("America/New_York").between_time("09:30", "15:45")
    day = bars.index.normalize()
    g = bars.groupby(day)
    out = pd.DataFrame(index=bars.index)
    out["r1"] = g.close.pct_change()
    out["r3"] = g.close.pct_change(3)
    out["r6"] = g.close.pct_change(6)
    out["range"] = (bars.high-bars.low)/bars.open
    out["volume"] = bars.volume / g.volume.transform(lambda x: x.rolling(6).mean())
    # Signal after bar closes; trade next open to following open.
    out["target"] = g.open.shift(-2)/g.open.shift(-1)-1
    # Exclude missing bars that would silently extend the holding period.
    ts = pd.Series(bars.index, index=bars.index)
    valid = (ts.shift(-1)-ts == pd.Timedelta(minutes=15)) & (ts.shift(-2)-ts == pd.Timedelta(minutes=30))
    return out.loc[valid].replace([np.inf,-np.inf],np.nan).dropna()

def evaluate(frame, cost):
    cols = ["r1","r3","r6","range","volume"]
    days = frame.index.normalize().unique().sort_values()
    results = []
    # Non-overlapping test windows; one entire day embargo.
    for start in range(61,len(days),20):
        train = frame.loc[frame.index.normalize().isin(days[start-61:start-1])]
        test = frame.loc[frame.index.normalize().isin(days[start:start+20])].copy()
        if len(train)<100 or test.empty:
            continue
        model = XGBRegressor(n_estimators=100,max_depth=3,learning_rate=.05,n_jobs=2,random_state=42)
        model.fit(train[cols],train.target)
        signals = {"momentum":test.r3>cost,"reversal":test.r3 < -cost,
                   "xgboost":model.predict(test[cols])>cost}
        for name, signal in signals.items():
            # Conservative full round-trip cost per active interval.
            net = test.target.where(signal,0)-np.asarray(signal,dtype=float)*cost
            results.append(pd.DataFrame({"strategy":name,"net":net,"active":np.asarray(signal,dtype=int)},index=test.index))
    if not results:
        raise ValueError("Insufficient history for walk-forward evaluation")
    return pd.concat(results)

def metrics(r):
    daily=(1+r).groupby(r.index.normalize()).prod()-1
    equity=(1+daily).cumprod()
    peak=equity.cummax().clip(lower=1)
    return {"net_return":float(equity.iloc[-1]-1),
            "daily_sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if daily.std()>0 else None,
            "max_drawdown":float((equity/peak-1).min()),"days":len(daily)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbols",required=True)
    p.add_argument("--benchmark",required=True)
    p.add_argument("--start",required=True)
    p.add_argument("--end",required=True)
    p.add_argument("--feed",choices=["iex","sip"],default="iex")
    p.add_argument("--cost-bps",type=float,default=10)
    a=p.parse_args()
    if a.cost_bps<0: p.error("cost must be nonnegative")
    load_dotenv()
    client=StockHistoricalDataClient(os.environ["ALPACA_API_KEY"],os.environ["ALPACA_SECRET_KEY"])
    symbols=list(dict.fromkeys([s.strip().upper() for s in a.symbols.split(",")]+[a.benchmark.upper()]))
    req=StockBarsRequest(symbol_or_symbols=symbols,timeframe=TimeFrame(15,TimeFrameUnit.Minute),
                         start=pd.Timestamp(a.start,tz="UTC").to_pydatetime(),
                         end=pd.Timestamp(a.end,tz="UTC").to_pydatetime(),feed=DataFeed(a.feed))
    raw=client.get_stock_bars(req).df
    benchmark=features(raw.loc[a.benchmark.upper()]).target
    report=[]
    for symbol in symbols:
        if symbol not in raw.index.get_level_values(0): continue
        result=evaluate(features(raw.loc[symbol]),a.cost_bps/10000)
        for name, group in result.groupby("strategy"):
            aligned=pd.concat([group.net,benchmark.rename("benchmark")],axis=1,join="inner").dropna()
            if aligned.empty: continue
            m=metrics(aligned.net)
            m.update(symbol=symbol,strategy=name,benchmark=a.benchmark,
                     benchmark_relative_return=m["net_return"]-metrics(aligned.benchmark)["net_return"],
                     trades=int(group.loc[aligned.index,"active"].sum()))
            report.append(m)
    print(json.dumps({"status":"research_only_unqualified","feed":a.feed,"results":report},indent=2))

if __name__=="__main__":
    main()
