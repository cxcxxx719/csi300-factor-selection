from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

SIZE, INITIAL, EPS = 30, 1_000_000., 1e-8

@dataclass(frozen=True)
class Market:
    dates: object
    codes: tuple
    open_raw: np.ndarray
    open_adj: np.ndarray
    close_adj: np.ndarray
    out_date: dict
    index_open: np.ndarray

@dataclass(frozen=True)
class RankedWeight:
    score: float
    weight: float

@dataclass
class Account:
    cash: float = INITIAL
    units: dict = field(default_factory=dict)
    prices: dict = field(default_factory=dict)
    pnl: dict = field(default_factory=lambda: defaultdict(float))
    costs: dict = field(default_factory=lambda: defaultdict(float))
    def nav(self):
        return self.cash + sum(n*self.prices[j] for j,n in self.units.items())
    def remove(self,j):
        del self.units[j]
        del self.prices[j]
    def mark(self,market,i,values):
        for j,n in list(self.units.items()):
            quote=values[j]
            if np.isfinite(quote):
                self.pnl[j]+=n*(quote-self.prices[j])
                self.prices[j]=quote
            elif j in market.out_date and market.dates[i]>=market.out_date[j]:
                self.pnl[j]-=n*self.prices[j]
                self.remove(j)

def fees(side):
    return .0013 if side=="buy" else .0023

def budget_root(budget, high, needed):
    assert needed(0.)<=budget+EPS
    low=0.
    for _ in range(48):
        mid=(low+high)/2
        if needed(mid)>budget:
            high=mid
        else:
            low=mid
    return low

def allocations(budget, slots, desired, allowed, planned, cost, weighted):
    if weighted:
        if not desired:
            return {}
        total=sum(v.weight for v in desired.values())
        fractions={j:desired[j].weight/total for j in allowed}
        upper=budget
    else:
        if not slots:
            return {}
        fractions=dict.fromkeys(allowed,1.)
        upper=budget/slots
    def needed(x):
        deltas=[x*fractions.get(j,0.)-v for j,v in planned.items()]
        charges=sum(d*cost["buy"] if d>0 else -d*cost["sell"] for d in deltas)
        return (x if weighted else slots*x)+charges
    scale=budget_root(budget,upper,needed)
    return {j:scale*fraction for j,fraction in fractions.items()}

def round_lots(cash, post, planned, raw, cost):
    adjusted,purchases={},{}
    for j,old in planned.items():
        diff=post.get(j,0.)-old
        lot=100*raw[j]
        if diff<0:
            sold=old if j not in post else min(old,np.floor(-diff/lot+1e-10)*lot)
            cash+=sold*(1-cost["sell"])
            if j in post:
                adjusted[j]=old-sold
        elif j in post:
            adjusted[j]=old
            purchases[j]=np.floor(diff/lot+1e-10)*lot
    required=sum(purchases.values())*(1+cost["buy"])
    scale=min(1.,max(0.,cash)/required) if required else 1.
    for j,amount in purchases.items():
        lot=100*raw[j]
        adjusted[j]+=np.floor(amount*scale/lot+1e-10)*lot
    return adjusted

def rebalance(book,market,i,signal,ranked,cost,trades,holdings,weighted,lots):
    day,prices=market.dates[i],market.open_adj[i]
    nav=book.nav()
    old=set(book.units)
    frozen={j for j in old if not np.isfinite(prices[j])}
    slots=SIZE-len(frozen)
    free=[j for j in ranked if j not in frozen][:slots]
    desired={j:ranked[j] for j in free}
    allowed={j for j in desired if np.isfinite(prices[j])}
    planned={j:book.units.get(j,0.)*prices[j] for j in (old|allowed)-frozen}
    locked=sum(book.units[j]*book.prices[j] for j in frozen)
    post=allocations(max(0.,nav-locked),slots,desired,allowed,planned,cost,weighted)
    if lots:
        post=round_lots(book.cash,post,planned,market.open_raw[i],cost)
    deltas={j:post.get(j,0.)-value for j,value in planned.items()}
    total_fee=turnover=0.
    for j,delta in sorted(deltas.items(),key=lambda pair:(pair[1]>=0,pair[0])):
        if abs(delta)<=EPS:
            continue
        charge=abs(delta)*cost["buy" if delta>0 else "sell"]
        book.cash-=delta+charge
        book.costs[j]+=charge
        total_fee+=charge
        turnover+=abs(delta)
        if post.get(j,0.)>0:
            book.units[j]=post[j]/prices[j]
            book.prices[j]=prices[j]
        else:
            book.remove(j)
        trades.append(dict(code=market.codes[j],signal_date=signal,execution_date=day,
                           status="filled",notional=abs(delta)))
    after=book.nav()
    assert book.cash>=-10*EPS and len(book.units)<=SIZE
    assert np.isclose(after,nav-total_fee,rtol=0,atol=1e-6)
    for j,units in sorted(book.units.items()):
        holdings.append(dict(code=market.codes[j],signal_date=signal,execution_date=day,
                             held_after=True,actual_weight=units*book.prices[j]/after))
    return dict(signal_date=signal,nav_pre=nav,nav_after=after,total_cost=total_fee,
                turnover_one_way=turnover/(2*nav))

def realize(book,market,start,stop,month,contributions):
    finish=book.nav()
    net=sum(book.pnl.values())-sum(book.costs.values())
    assert np.isclose(finish-month["nav_pre"],net,rtol=0,atol=1e-5)
    for j in sorted(book.pnl.keys()|book.costs.keys()):
        pnl,fee=book.pnl.get(j,0.),book.costs.get(j,0.)
        if pnl or fee:
            contributions.append(dict(start_execution=market.dates[start],code=market.codes[j],
                                      mark_to_market_pnl=pnl,allocated_trading_cost=fee,net_pnl=pnl-fee))
    book.pnl.clear()
    book.costs.clear()
    return dict(**month,start_execution=market.dates[start],end_execution=market.dates[stop],
                nav_end=finish,benchmark_return=market.index_open[stop]/market.index_open[start]-1,
                portfolio_return=finish/month["nav_pre"]-1)

def simulate(schedule,market,terminal,*,weighted=False,cost_multiplier=1.,lots=False):
    account=Account()
    position={c:i for i,c in enumerate(market.codes)}
    cost={s:fees(s)*cost_multiplier for s in ("buy","sell")}
    monthly,daily,trades,holdings,contributions=[],[],[],[],[]
    start=market.dates.get_loc(min(schedule))
    end=market.dates.get_loc(terminal)
    active=None
    for i in range(start,end+1):
        day=market.dates[i]
        if day in schedule or i==end:
            account.mark(market,i,market.open_adj[i])
            if active is not None:
                monthly.append(realize(account,market,start,i,active,contributions))
            if i!=end:
                signal,targets=schedule[day]
                ranked={position[c]:v for c,v in targets.items()}
                active=rebalance(account,market,i,signal,ranked,cost,trades,holdings,weighted,lots)
                start=i
        if i!=end:
            account.mark(market,i,market.close_adj[i])
        daily.append(dict(date=day,nav=account.nav()/INITIAL))
    total=account.nav()/INITIAL-1
    assert np.isclose(total,sum(r["net_pnl"] for r in contributions)/INITIAL,rtol=0,atol=1e-9)
    assert np.isclose(total,np.prod([1+r["portfolio_return"] for r in monthly])-1,rtol=0,atol=1e-9)
    return monthly,daily,trades,holdings,contributions

def drawdown(values):
    x=np.r_[1.,np.asarray(values)]
    return np.min(x/np.maximum.accumulate(x)-1)

def monthly_metrics(r,b):
    n=len(r)
    assert n==len(b)>0
    raw=np.prod(1+r)
    annual=raw**(12/n)-1
    index=np.prod(1+b)**(12/n)-1
    vol=r.std(ddof=1)
    active=r-b
    track=active.std(ddof=1)
    return dict(periods=n,cumulative_return=raw-1,annual_return=annual,index_annual_return=index,
                annual_excess_return=annual-index,annual_volatility=vol*np.sqrt(12),
                sharpe=r.mean()/vol*np.sqrt(12) if vol>0 else np.nan,
                tracking_error=track*np.sqrt(12),
                information_ratio=active.mean()/track*np.sqrt(12) if track>0 else np.nan)
