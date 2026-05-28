"""
策略回测：X=20，S4 下方(close < maab*0.98) + 20d 斜率由负转正，持有 20 日
"""
import os
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings('ignore')

DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'

# ---------------------------
# 回测参数
# ---------------------------
X = 20
HOLD_DAYS = 20          # 持有天数
POSITION_SIZE = 50000   # 单笔仓位（元）
MAX_POSITIONS = 20      # 最大同时持仓数
INITIAL_CAPITAL = 1_000_000
COMMISSION_BUY = 0.0003
COMMISSION_SELL = 0.0003
STAMP_DUTY = 0.001


def rolling_slope(series: pd.Series, window: int = 20):
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def precompute_signals():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_trades = []
    price_dict = {}
    print(f"Scanning {len(files)} stocks...")

    for i, fname in enumerate(files):
        path = os.path.join(DATA_DIR, fname)
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(path, encoding='utf-8', dtype=str, low_memory=False)
            if len(df) < X * 10 + HOLD_DAYS + 10:
                continue
            df.columns = [f'col_{j}' for j in range(len(df.columns))]
            df['date'] = pd.to_datetime(df.iloc[:, 0])
            df = df.sort_values('date').reset_index(drop=True)

            # 停牌过滤 col_11 (False=未停牌)
            suspended = df['col_11'].astype(str).str.lower() == 'true'

            if USE_ADJUSTED and len(df.columns) >= 16:
                c = df.iloc[:, 15].astype(float)
                l = df.iloc[:, 14].astype(float)
            else:
                c = df.iloc[:, 4].astype(float)
                l = df.iloc[:, 3].astype(float)

            # 指标计算
            A, B, Cc = c, c.shift(X), c.shift(X * 2)
            MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
            MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
            b = np.maximum(MINMAX, MAXMIN)
            maab = b.rolling(window=X * 10, min_periods=X * 10).mean()
            s4_line = maab * 0.98
            slope_20 = rolling_slope(c, 20)

            trigger = (~suspended) & (c < s4_line) & (slope_20 > 0) & (slope_20.shift(1) <= 0)

            # 保存价格序列
            dates = df['date'].dt.strftime('%Y-%m-%d').tolist()
            price_dict[stock] = dict(zip(dates, c.values))

            # 生成交易信号
            for idx in df[trigger].index:
                buy_date = df.loc[idx, 'date']
                buy_price = c.iloc[idx]
                sell_idx = idx + HOLD_DAYS
                if sell_idx >= len(df):
                    continue
                sell_date = df.loc[sell_idx, 'date']
                sell_price = c.iloc[sell_idx]
                all_trades.append({
                    'stock': stock,
                    'buy_date': buy_date,
                    'buy_price': buy_price,
                    'sell_date': sell_date,
                    'sell_price': sell_price,
                    'slope_20': slope_20.iloc[idx],
                })
        except Exception:
            pass

        if (i + 1) % 500 == 0:
            print(f"  processed {i+1} stocks, trades found: {len(all_trades)}")

    print(f"Precompute done. Total raw signals: {len(all_trades)}")
    return all_trades, price_dict


def run_backtest(all_trades, price_dict):
    # 收集所有日期
    all_dates = set()
    for prices in price_dict.values():
        all_dates.update(prices.keys())
    all_dates = sorted(all_dates)

    # 按买入日分组
    trades_by_buy = defaultdict(list)
    for t in all_trades:
        trades_by_buy[t['buy_date'].strftime('%Y-%m-%d')].append(t)

    cash = INITIAL_CAPITAL
    positions = []
    records = []
    completed_trades = []

    for date_str in all_dates:
        # ---- 卖出 ----
        new_positions = []
        for pos in positions:
            if pos['sell_date'].strftime('%Y-%m-%d') == date_str:
                amount = pos['shares'] * pos['sell_price']
                fee = amount * (COMMISSION_SELL + STAMP_DUTY)
                cash += amount - fee
                completed_trades.append({
                    'stock': pos['stock'],
                    'buy_date': pos['buy_date'],
                    'sell_date': pos['sell_date'],
                    'buy_price': pos['buy_price'],
                    'sell_price': pos['sell_price'],
                    'shares': pos['shares'],
                    'pnl': (pos['sell_price'] - pos['buy_price']) * pos['shares'] - fee - pos['buy_fee'],
                    'return': (pos['sell_price'] - pos['buy_price']) / pos['buy_price'],
                })
            else:
                new_positions.append(pos)
        positions = new_positions

        # ---- 买入 ----
        cands = trades_by_buy.get(date_str, [])
        held_stocks = {p['stock'] for p in positions}
        cands = [c for c in cands if c['stock'] not in held_stocks]
        # 按斜率从大到小排序
        cands.sort(key=lambda x: x['slope_20'], reverse=True)

        for cand in cands:
            if len(positions) >= MAX_POSITIONS:
                break
            if cash < POSITION_SIZE:
                break
            price = cand['buy_price']
            shares = int(POSITION_SIZE / price / 100) * 100
            if shares == 0:
                continue
            cost = shares * price
            fee = cost * COMMISSION_BUY
            if cash < cost + fee:
                continue
            cash -= cost + fee
            positions.append({
                'stock': cand['stock'],
                'buy_date': cand['buy_date'],
                'buy_price': price,
                'shares': shares,
                'sell_date': cand['sell_date'],
                'sell_price': cand['sell_price'],
                'buy_fee': fee,
            })

        # ---- 计算当日净值 ----
        mv = 0.0
        for pos in positions:
            p = price_dict[pos['stock']].get(date_str)
            if p is None or np.isnan(p):
                p = pos['buy_price']  # 停牌近似
            mv += pos['shares'] * p

        records.append({
            'date': datetime.strptime(date_str, '%Y-%m-%d'),
            'cash': cash,
            'mv': mv,
            'total': cash + mv,
            'pos_count': len(positions),
        })

    df_records = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    df_records['nav'] = df_records['total'] / INITIAL_CAPITAL
    df_records['nav_max'] = df_records['nav'].cummax()
    df_records['drawdown'] = (df_records['nav'] - df_records['nav_max']) / df_records['nav_max']
    return df_records, pd.DataFrame(completed_trades)


def print_report(df_records, df_trades):
    print("\n" + "=" * 60)
    print("策略回测报告")
    print("=" * 60)
    print(f"参数: X={X}, 持有={HOLD_DAYS}天, 单笔={POSITION_SIZE}, 最大持仓={MAX_POSITIONS}")
    print(f"信号: close < maab*0.98 且 20d 斜率由负转正")
    print("-" * 60)

    start_nav = df_records['nav'].iloc[0]
    end_nav = df_records['nav'].iloc[-1]
    total_ret = (end_nav - 1) * 100
    years = (df_records['date'].iloc[-1] - df_records['date'].iloc[0]).days / 365.25
    annual_ret = ((end_nav / start_nav) ** (1 / years) - 1) * 100 if years > 0 else 0
    max_dd = df_records['drawdown'].min() * 100

    print(f"回测区间 : {df_records['date'].iloc[0].date()} ~ {df_records['date'].iloc[-1].date()}")
    print(f"总收益率 : {total_ret:.2f}%")
    print(f"年化收益 : {annual_ret:.2f}%")
    print(f"最大回撤 : {max_dd:.2f}%")
    print(f"交易次数 : {len(df_trades)}")

    if len(df_trades) > 0:
        wins = df_trades[df_trades['return'] > 0]
        losses = df_trades[df_trades['return'] <= 0]
        win_rate = len(wins) / len(df_trades) * 100
        avg_win = wins['return'].mean() * 100 if len(wins) > 0 else 0
        avg_loss = losses['return'].mean() * 100 if len(losses) > 0 else 0
        profit_factor = (wins['pnl'].sum() / abs(losses['pnl'].sum())) if losses['pnl'].sum() != 0 else float('inf')

        print(f"胜率     : {win_rate:.1f}%")
        print(f"平均盈利 : {avg_win:.2f}%")
        print(f"平均亏损 : {avg_loss:.2f}%")
        print(f"盈亏比   : {profit_factor:.2f}")
        print(f"单笔平均 : {df_trades['return'].mean()*100:.2f}%")

    # 输出每日净值
    df_records[['date', 'nav', 'total', 'pos_count']].to_csv('backtest_nav.csv', index=False, encoding='utf-8-sig')
    df_trades.to_csv('backtest_trades.csv', index=False, encoding='utf-8-sig')
    print("\n净值曲线已保存: backtest_nav.csv")
    print("交易明细已保存: backtest_trades.csv")


if __name__ == '__main__':
    USE_ADJUSTED = True
    trades, price_dict = precompute_signals()
    df_records, df_trades = run_backtest(trades, price_dict)
    print_report(df_records, df_trades)
