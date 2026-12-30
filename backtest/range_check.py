"""After the final run: how much the option repricing error matters. Not part of the fixed plan."""
import json

import backtest.range_final as F
from backtest.range_trading import *
x=features(bars());today=x["b"][-1,-1,3];cut=int(x["days"].searchsorted(pd.Timestamp("2023-01-01")))
q,ex=F.quotes()
# bias by moneyness
e=[]
for f in sorted((F.OPT_DIR/"chain").glob("*.parquet"))[::5]:
    d=pd.read_parquet(f)
    if not len(d): continue
    d=d[(d.time.dt.minute==30)&(d.time.dt.hour<15)]
    for r in d.itertuples():
        z=q["close"].get(r.time)
        if z and 0<abs(r.strike-z[0])<=100:
            itm=((r.strike<z[0])==(r.type=="CE")); e.append((r.time.normalize() in ex,itm,r.type,F.reprice(z,r.strike,r.type=="CE")-r.close))
e=pd.DataFrame(e,columns=["expiry","itm","type","err"]);print(e.groupby(["expiry","itm","type"]).err.agg(["median","mean","size"]).round(2))
corr=-e.err.mean();print("corr",corr)
for n,c in json.loads((OUT/"range_finalists.json").read_text()).items():
    o=F.options(run(x,c,cut,len(x["days"]),today),q,ex)
    fix=np.where(o.same,0,corr*65)
    same=o[o.same]
    print(n,"raw",round(o.raw.mean()),"raw corrected",round((o.raw+fix).mean()),"net corr",round((o.net+fix).mean()),
      "net corr slip .25",round((o.net+fix+65).mean()),"| cost",round((o.raw-o.net).mean()),"worst day",round(o.groupby('date').net.sum().min()),
      "PF corr",stats(o.net+fix,o.date)["pf"],stats(o.net+fix,o.date)["t"], "PF slip.25",stats(o.net+fix+65,o.date)["pf"],"yr",round((o.net+fix).sum()/4),stats(o.net+fix,o.date))
