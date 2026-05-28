"""
ZWS 真实回测框架（时间序列）
----------------------------------------
基于现有因子库 zws_factors_daily.csv，做带成本、带持仓重叠的真实回测。

关键假设（简化但合理）：
1. T 日收盘后根据 T 日 State + T-1 日 Resonance 生成信号
2. T 日收盘价买入（日频策略常见简化，假设收盘前有足够决策时间）
3. 持有 5 个交易日，到期按 future_ret_5d 结算收益
4. 双边成本 0.15%（佣金+印花税）
"""
import pandas as pd
import numpy as np
from pathlib import Path

# ==================== 参数配置 ====================
FACTOR_PATH = r'D:\KimiCode\因子库\zws_factors_daily.csv'
INITIAL_CAPITAL = 1_000_000   # 初始资金
HOLD_DAYS = 5                 # 持有交易日
COST_RATE = 0.0015            # 双边成本（买入0.025%+卖出0.075%=0.1%，取保守0.15%）
POSITION_SIZE = 50_000        # 每只信号固定仓位（元）
MIN_POSITION = 10_000         # 最小单笔仓位

# 策略条件
STATE_FILTER = 4              # S4；可改为 2（S2）或 [2,4,6] 等
RESONANCE_REQ = 1             # 要求大盘>MA20
USE_RESONANCE_LAG = True      # True=用T-1日Resonance避免前瞻；False=用T日（有未来函数风险）
RANK_BY_DIST = True           # True=按ZWS_Dist排序选最低的；False=随机取
TOP_N = None                  # None=买入所有信号；int=每天最多取N只

# ==================== 读取数据 ====================
print(f"Loading {FACTOR_PATH} ...")
df = pd.read_csv(FACTOR_PATH)
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df = df.sort_values(['code', 'date']).reset_index(drop=True)

# 交易日历（用于精确计算持有期）
all_dates = sorted(df['date'].unique())
date_to_idx = {d: i for i, d in enumerate(all_dates)}
df['date_idx'] = df['date'].map(date_to_idx)

# 避免前瞻偏差：Resonance 滞后一期
if USE_RESONANCE_LAG:
    df['Resonance_sig'] = df.groupby('code')['ZWS_Resonance'].shift(1)
else:
    df['Resonance_sig'] = df['ZWS_Resonance']

# ==================== 生成信号 ====================
# 基础信号：状态匹配 + 共振
mask = (df['ZWS_State'] == STATE_FILTER) & (df['Resonance_sig'] == RESONANCE_REQ)
df['signal'] = mask

# 每日在信号股中按 ZWS_Dist 排序（越低越好）
if RANK_BY_DIST:
    # 只有 signal=True 的行才有排名
    df['daily_rank'] = np.where(
        df['signal'],
        df.groupby('date')['ZWS_Dist'].rank(method='first', ascending=True),
        np.nan
    )
else:
    df['daily_rank'] = np.where(df['signal'], 1, np.nan)

# 选取 TOP_N
df['selected'] = df['signal']
if TOP_N is not None:
    df['selected'] = df['selected'] & (df['daily_rank'] <= TOP_N)

# ==================== 回测引擎 ====================
# 持仓结构：列表，每项为 dict
# {
#   'code': int,
#   'buy_idx': int,       # 买入日索引
#   'sell_idx': int,      # 卖出日索引
#   'capital': float,     # 投入本金
#   'future_ret': float,  # future_ret_5d（持有期总收益）
#   'dist': float,        # 买入时的 ZWS_Dist
# }
holdings = []
cash = float(INITIAL_CAPITAL)

# 记录每日净值
records = []
# 记录每笔交易
trades = []

print("Running backtest...")
for idx, current_date in enumerate(all_dates):
    # ---- 1. 结算今日到期的持仓 ----
    matured = [h for h in holdings if h['sell_idx'] <= idx]
    for h in matured:
        gross_ret = h['future_ret']
        # 扣除双边成本后的净收益
        net_ret = gross_ret - COST_RATE
        proceeds = h['capital'] * (1 + net_ret)
        cash += proceeds

        trades.append({
            'code': h['code'],
            'buy_date': all_dates[h['buy_idx']],
            'sell_date': all_dates[h['sell_idx']],
            'capital': h['capital'],
            'gross_ret': gross_ret,
            'net_ret': net_ret,
            'dist': h['dist'],
        })

    # 保留未到期的
    holdings = [h for h in holdings if h['sell_idx'] > idx]

    # ---- 2. 获取今日信号并买入 ----
    today_signals = df[(df['date'] == current_date) & (df['selected'])].copy()

    # 排除已持仓的代码（避免重复持有同一只）
    held_codes = {h['code'] for h in holdings}
    today_signals = today_signals[~today_signals['code'].isin(held_codes)]

    n_signals = len(today_signals)
    if n_signals > 0 and cash >= MIN_POSITION:
        # 优先买入 ZWS_Dist 最低的（已排序）
        today_signals = today_signals.sort_values('ZWS_Dist', ascending=True)

        for _, row in today_signals.iterrows():
            if cash < MIN_POSITION:
                break

            size = min(POSITION_SIZE, cash)
            sell_idx = min(idx + HOLD_DAYS, len(all_dates) - 1)

            holdings.append({
                'code': row['code'],
                'buy_idx': idx,
                'sell_idx': sell_idx,
                'capital': size,
                'future_ret': row['future_ret_5d'],
                'dist': row['ZWS_Dist'],
            })
            cash -= size

    # ---- 3. 记录当日净值 ----
    # 净值 = 现金 + 持仓成本（持有期间按成本计价，卖出时一次性结算）
    # 注意：这会低估持仓期间的波动，但避免了对中间日收益的假设
    nav = cash + sum(h['capital'] for h in holdings)
    records.append({
        'date': current_date,
        'nav': nav,
        'cash': cash,
        'n_holdings': len(holdings),
        'n_signals': n_signals,
    })

# ==================== 结果统计 ====================
rec = pd.DataFrame(records)
rec['return'] = rec['nav'].pct_change()
rec['cum_ret'] = rec['nav'] / INITIAL_CAPITAL - 1

# 时间跨度
total_days = (rec['date'].iloc[-1] - rec['date'].iloc[0]).days
years = total_days / 365.25

# 总收益
total_ret = rec['nav'].iloc[-1] / INITIAL_CAPITAL - 1
ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0

# 夏普（日频年化）
daily_ret = rec['return'].dropna()
sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if daily_ret.std() > 0 else 0

# 最大回撤
rec['cummax'] = rec['cum_ret'].cummax()
rec['drawdown'] = rec['cum_ret'] - rec['cummax']
max_dd = rec['drawdown'].min()

# 交易统计
trades_df = pd.DataFrame(trades)
if len(trades_df) > 0:
    win_rate = (trades_df['net_ret'] > 0).mean()
    avg_ret = trades_df['net_ret'].mean()
    avg_win = trades_df[trades_df['net_ret'] > 0]['net_ret'].mean() if (trades_df['net_ret'] > 0).any() else 0
    avg_loss = trades_df[trades_df['net_ret'] <= 0]['net_ret'].mean() if (trades_df['net_ret'] <= 0).any() else 0
else:
    win_rate = avg_ret = avg_win = avg_loss = 0

# 信号覆盖度统计
signal_cov = rec[rec['n_signals'] > 0]['n_signals']

# ==================== 输出 ====================
print("\n" + "=" * 60)
print(f"策略参数: State={STATE_FILTER}, Resonance={RESONANCE_REQ}, Hold={HOLD_DAYS}d")
print(f"成本: {COST_RATE*100:.2f}% 双边, 仓位: {POSITION_SIZE/10000:.0f}万/只")
print(f"前瞻保护: {'T-1日Resonance' if USE_RESONANCE_LAG else 'T日Resonance(有未来函数!)'}")
print(f"选股: {'按ZWS_Dist排序取最低' if RANK_BY_DIST else '随机取'}{f' Top{TOP_N}' if TOP_N else ' 全部'}")
print("=" * 60)
print(f"\n总收益:     {total_ret*100:>10.2f}%")
print(f"年化收益:   {ann_ret*100:>10.2f}%")
print(f"夏普比率:   {sharpe:>10.2f}")
print(f"最大回撤:   {max_dd*100:>10.2f}%")
print(f"\n交易次数:   {len(trades_df):>10,}")
print(f"胜率:       {win_rate*100:>10.1f}%")
print(f"单笔均值:   {avg_ret*100:>10.2f}%")
print(f"单笔盈利:   {avg_win*100:>10.2f}%")
print(f"单笔亏损:   {avg_loss*100:>10.2f}%")
print(f"\n有信号天数: {len(signal_cov):>10,}")
print(f"日均信号数: {signal_cov.mean():>10.1f}")
print(f"信号中位数: {signal_cov.median():>10.1f}")
print(f"信号最大值: {signal_cov.max():>10.0f}")
print(f"信号最小值: {signal_cov.min():>10.0f}")
print("=" * 60)

# 保存净值曲线
rec.to_csv('backtest_nav.csv', index=False, encoding='utf-8-sig')
print("\n净值曲线已保存: backtest_nav.csv")
