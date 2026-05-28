"""
S2 / S4 / S6 真实回测对比（修复排名Bug）
"""
import pandas as pd
import numpy as np
import time

FACTOR_PATH = r'D:\KimiCode\因子库\zws_factors_daily.csv'
INITIAL_CAPITAL = 1_000_000
HOLD_DAYS = 5
COST_RATE = 0.0015
POSITION_SIZE = 50_000
MIN_POSITION = 10_000

# ---- 读取 & 预计算 ----
print("Loading data...")
df = pd.read_csv(FACTOR_PATH)
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df = df.sort_values(['code', 'date']).reset_index(drop=True)

all_dates = sorted(df['date'].unique())
ndates = len(all_dates)
df['date_idx'] = df['date'].map({d: i for i, d in enumerate(all_dates)})

# 前瞻保护
df['Resonance_sig'] = df.groupby('code')['ZWS_Resonance'].shift(1)

# 预计算各状态的信号和排名（关键修复：只在信号内部排名）
for st in [2, 4, 6]:
    mask = (df['ZWS_State'] == st) & (df['Resonance_sig'] == 1)
    df[f'sig_{st}'] = mask
    # 只在信号内部按日期排名
    df.loc[mask, f'rank_{st}'] = df[mask].groupby('date')['ZWS_Dist'].rank(method='first')

# 组合状态 S2+S4+S6
mask246 = df['ZWS_State'].isin([2, 4, 6]) & (df['Resonance_sig'] == 1)
df['sig_246'] = mask246
df.loc[mask246, 'rank_246'] = df[mask246].groupby('date')['ZWS_Dist'].rank(method='first')

# 按日期预分组
daily_frames = {d: g for d, g in df.groupby('date')}
print(f"Dates: {ndates}, Stocks: {df['code'].nunique()}")


def backtest(sig_col, rank_col, top_n=None, label=''):
    t0 = time.time()
    holdings = []
    cash = float(INITIAL_CAPITAL)
    navs = np.zeros(ndates)
    nsigs = np.zeros(ndates, dtype=int)
    trades = []

    for idx, d in enumerate(all_dates):
        # 1. 结算到期
        matured = [h for h in holdings if h['sell_idx'] <= idx]
        for h in matured:
            net_ret = h['future_ret'] - COST_RATE
            cash += h['capital'] * (1 + net_ret)
            trades.append((h['future_ret'], net_ret))
        holdings = [h for h in holdings if h['sell_idx'] > idx]

        # 2. 获取信号
        g = daily_frames.get(d)
        if g is None:
            navs[idx] = cash + sum(h['capital'] for h in holdings)
            continue

        sig = g[g[sig_col]].copy()
        if top_n is not None and rank_col in sig.columns:
            sig = sig[sig[rank_col] <= top_n]

        held = {h['code'] for h in holdings}
        sig = sig[~sig['code'].isin(held)]
        sig = sig.sort_values('ZWS_Dist', ascending=True)
        n_sig = len(sig)
        nsigs[idx] = n_sig

        if n_sig > 0 and cash >= MIN_POSITION:
            for _, row in sig.iterrows():
                if cash < MIN_POSITION:
                    break
                size = min(POSITION_SIZE, cash)
                sell_idx = min(idx + HOLD_DAYS, ndates - 1)
                holdings.append({
                    'code': row['code'],
                    'sell_idx': sell_idx,
                    'capital': size,
                    'future_ret': row['future_ret_5d'],
                })
                cash -= size

        navs[idx] = cash + sum(h['capital'] for h in holdings)

    # ---- 统计 ----
    returns = np.diff(navs) / navs[:-1]
    returns = returns[np.isfinite(returns)]

    total_ret = navs[-1] / INITIAL_CAPITAL - 1
    years = ndates / 252.0
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0

    cumret = navs / INITIAL_CAPITAL - 1
    cummax = np.maximum.accumulate(cumret)
    max_dd = (cumret - cummax).min()

    if trades:
        net = np.array([t[1] for t in trades])
        win_rate = (net > 0).mean()
        avg_ret = net.mean()
        avg_win = net[net > 0].mean() if (net > 0).any() else 0
        avg_loss = net[net <= 0].mean() if (net <= 0).any() else 0
    else:
        win_rate = avg_ret = avg_win = avg_loss = 0

    active = nsigs[nsigs > 0]
    avg_signals = active.mean() if len(active) > 0 else 0
    med_signals = np.median(active) if len(active) > 0 else 0

    elapsed = time.time() - t0
    print(f"  {label}: 年化={ann_ret*100:.1f}% 夏普={sharpe:.2f} 回撤={max_dd*100:.1f}% "
          f"交易={len(trades):,} 胜率={win_rate*100:.1f}% 日均信号={avg_signals:.0f} 耗时={elapsed:.1f}s")

    return {
        'label': label, 'ann_ret': ann_ret, 'sharpe': sharpe, 'max_dd': max_dd,
        'n_trades': len(trades), 'win_rate': win_rate, 'avg_ret': avg_ret,
        'avg_win': avg_win, 'avg_loss': avg_loss,
        'avg_signals': avg_signals, 'med_signals': med_signals,
    }


# ==================== 批量运行 ====================
print("\nRunning backtests...")
results = []

for st, name in [(2, 'S2'), (4, 'S4'), (6, 'S6')]:
    results.append(backtest(f'sig_{st}', f'rank_{st}', top_n=None, label=name))

# S4 + Top N 精选
for n, name in [(20, 'S4_Top20'), (50, 'S4_Top50')]:
    results.append(backtest('sig_4', 'rank_4', top_n=n, label=name))

# S2+S4+S6 组合
results.append(backtest('sig_246', 'rank_246', top_n=None, label='S246_All'))

# S246 + Top50（跨状态精选）
results.append(backtest('sig_246', 'rank_246', top_n=50, label='S246_Top50'))

# ==================== 输出对比表 ====================
print("\n" + "=" * 100)
print("状态对比表 (Resonance=T-1, 成本0.15%, 持有5天, 5万/只)")
print("=" * 100)
print(f"{'策略':>12} {'年化':>8} {'夏普':>7} {'回撤':>8} {'交易数':>8} {'胜率':>7} {'单笔均值':>9} {'盈亏比':>8} {'日均信号':>9} {'信号中位':>9}")
print("-" * 100)
for r in results:
    loss = abs(r['avg_loss']) if r['avg_loss'] != 0 else 1e-9
    rr = r['avg_win'] / loss
    print(f"{r['label']:>12} {r['ann_ret']*100:>7.1f}% {r['sharpe']:>7.2f} {r['max_dd']*100:>7.1f}% "
          f"{r['n_trades']:>8,} {r['win_rate']*100:>6.1f}% {r['avg_ret']*100:>8.2f}% {rr:>8.2f} "
          f"{r['avg_signals']:>9.1f} {r['med_signals']:>9.1f}")
print("=" * 100)

# 保存
pd.DataFrame(results).to_csv('backtest_compare_results.csv', index=False, encoding='utf-8-sig')
print("\n结果已保存: backtest_compare_results.csv")
