"""
策略回测 V2：加入大盘过滤(年线)、10天持有、-5%止损
"""
import os
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings('ignore')
DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
USE_ADJUSTED = True

X = 20
HOLD_DAYS = 10
POSITION_SIZE = 50000
MAX_POSITIONS = 20
INITIAL_CAPITAL = 1_000_000
COMMISSION_BUY = 0.0003
COMMISSION_SELL = 0.0003
STAMP_DUTY = 0.001
STOP_LOSS = -0.05


def rolling_slope(series: pd.Series, window: int = 20):
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def precompute():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    price_dict = {}
    signals = []
    print(f"Scanning {len(files)} stocks...")

    for i, fname in enumerate(files):
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, low_memory=False)
            if len(df) < X * 10 + HOLD_DAYS + 10:
                continue
            df.columns = [f'col_{j}' for j in range(len(df.columns))]
            df['date'] = pd.to_datetime(df.iloc[:, 0])
            df = df.sort_values('date').reset_index(drop=True)

            suspended = df['col_11'].astype(str).str.lower() == 'true'

            if USE_ADJUSTED and len(df.columns) >= 16:
                c = df.iloc[:, 15].astype(float)
            else:
                c = df.iloc[:, 4].astype(float)

            # 指标
            A, B, Cc = c, c.shift(X), c.shift(X * 2)
            MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
            MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
            b = np.maximum(MINMAX, MAXMIN)
            maab = b.rolling(window=X * 10, min_periods=X * 10).mean()
            year_line = c.rolling(window=255, min_periods=255).mean()
            s4_line = maab * 0.98
            slope_20 = rolling_slope(c, 20)

            # 买入条件：close < s4_line & slope转正 & close > 年线 & 未停牌
            trigger = (~suspended) & (c < s4_line) & (slope_20 > 0) & (slope_20.shift(1) <= 0) & (c > year_line)

            dates = df['date'].dt.strftime('%Y-%m-%d').tolist()
            price_dict[stock] = dict(zip(dates, c.values))

            for idx in df[trigger].index:
                buy_date = df.loc[idx, 'date']
                buy_price = c.iloc[idx]
                signals.append({
                    'stock': stock,
                    'buy_date': buy_date,
                    'buy_price': buy_price,
                    'slope_20': slope_20.iloc[idx],
                })
        except Exception:
            pass
        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}, signals: {len(signals)}")

    print(f"Precompute done. Total signals: {len(signals)}")
    return signals, price_dict


def run_backtest(signals, price_dict):
    all_dates = set()
    for prices in price_dict.values():
        all_dates.update(prices.keys())
    all_dates = sorted(all_dates)

    trades_by_buy = defaultdict(list)
    for s in signals:
        trades_by_buy[s['buy_date'].strftime('%Y-%m-%d')].append(s)

    cash = INITIAL_CAPITAL
    positions = []
    records = []
    completed = []

    for date_str in all_dates:
        # ---- 检查止损 & 到期卖出 ----
        new_positions = []
        for pos in positions:
            stock = pos['stock']
            price_today = price_dict[stock].get(date_str)
            if price_today is None or np.isnan(price_today):
                price_today = pos['buy_price']

            # 计算当前浮盈
            ret = (price_today - pos['buy_price']) / pos['buy_price']

            sell = False
            sell_price = price_today
            # 止损
            if ret <= STOP_LOSS:
                sell = True
            # 持有到期
            elif pos['sell_date'].strftime('%Y-%m-%d') == date_str:
                sell = True

            if sell:
                amount = pos['shares'] * sell_price
                fee = amount * (COMMISSION_SELL + STAMP_DUTY)
                cash += amount - fee
                completed.append({
                    'stock': stock,
                    'buy_date': pos['buy_date'],
                    'sell_date': datetime.strptime(date_str, '%Y-%m-%d'),
                    'buy_price': pos['buy_price'],
                    'sell_price': sell_price,
                    'shares': pos['shares'],
                    'return': (sell_price - pos['buy_price']) / pos['buy_price'],
                })
            else:
                new_positions.append(pos)
        positions = new_positions

        # ---- 买入 ----
        cands = trades_by_buy.get(date_str, [])
        held = {p['stock'] for p in positions}
        cands = [c for c in cands if c['stock'] not in held]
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
                'sell_date': cand['buy_date'] + pd.Timedelta(days=HOLD_DAYS*1.5),  # 近似，后面会精确匹配交易日
                'buy_fee': fee,
            })

        # 修正 sell_date 为精确的 N 个交易日之后（根据该股票的实际交易日历）
        # 由于 price_dict 包含该股票所有交易日，我们可以找到 buy_date 后的第 HOLD_DAYS 个交易日
        # 这里简单处理：前面已经按自然日算，更精确的方式是在预计算时就确定 sell_date
        # 为了简单，在预计算时直接记录 buy_idx + HOLD_DAYS 的日期

        # ---- 净值 ----
        mv = 0.0
        for pos in positions:
            p = price_dict[pos['stock']].get(date_str)
            if p is None or np.isnan(p):
                p = pos['buy_price']
            mv += pos['shares'] * p

        records.append({
            'date': datetime.strptime(date_str, '%Y-%m-%d'),
            'cash': cash,
            'mv': mv,
            'total': cash + mv,
            'pos_count': len(positions),
        })

    return pd.DataFrame(records), pd.DataFrame(completed)


# 更精确的预计算：确定 N 个交易日后的卖出日期
def precompute_v2():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    price_dict = {}
    signals = []
    print(f"Scanning {len(files)} stocks...")

    for i, fname in enumerate(files):
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, low_memory=False)
            if len(df) < X * 10 + HOLD_DAYS + 10:
                continue
            df.columns = [f'col_{j}' for j in range(len(df.columns))]
            df['date'] = pd.to_datetime(df.iloc[:, 0])
            df = df.sort_values('date').reset_index(drop=True)

            suspended = df['col_11'].astype(str).str.lower() == 'true'
            if USE_ADJUSTED and len(df.columns) >= 16:
                c = df.iloc[:, 15].astype(float)
            else:
                c = df.iloc[:, 4].astype(float)

            A, B, Cc = c, c.shift(X), c.shift(X * 2)
            MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
            MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
            b = np.maximum(MINMAX, MAXMIN)
            maab = b.rolling(window=X * 10, min_periods=X * 10).mean()
            year_line = c.rolling(window=255, min_periods=255).mean()
            s4_line = maab * 0.98
            slope_20 = rolling_slope(c, 20)

            trigger = (~suspended) & (c < s4_line) & (slope_20 > 0) & (slope_20.shift(1) <= 0) & (c > year_line)

            dates = df['date'].tolist()
            price_dict[stock] = dict(zip(df['date'].dt.strftime('%Y-%m-%d').tolist(), c.values))

            valid_idx = df[trigger].index
            for idx in valid_idx:
                sell_idx = idx + HOLD_DAYS
                if sell_idx >= len(df):
                    continue
                signals.append({
                    'stock': stock,
                    'buy_date': dates[idx],
                    'buy_price': c.iloc[idx],
                    'sell_date': dates[sell_idx],
                    'sell_price': c.iloc[sell_idx],  # 计划卖出价（实际可能因止损提前）
                    'slope_20': slope_20.iloc[idx],
                })
        except Exception:
            pass
        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}, signals: {len(signals)}")

    print(f"Precompute done. Total signals: {len(signals)}")
    return signals, price_dict


def run_backtest_v2(signals, price_dict):
    all_dates = set()
    for prices in price_dict.values():
        all_dates.update(prices.keys())
    all_dates = sorted(all_dates)

    trades_by_buy = defaultdict(list)
    for s in signals:
        trades_by_buy[s['buy_date'].strftime('%Y-%m-%d')].append(s)

    cash = INITIAL_CAPITAL
    positions = []
    records = []
    completed = []

    for date_str in all_dates:
        # ---- 卖出（止损或到期） ----
        new_positions = []
        for pos in positions:
            stock = pos['stock']
            price_today = price_dict[stock].get(date_str)
            if price_today is None or np.isnan(price_today):
                price_today = pos['buy_price']

            ret = (price_today - pos['buy_price']) / pos['buy_price']
            sell = False
            sell_price = price_today

            if ret <= STOP_LOSS:
                sell = True
            elif pos['sell_date'].strftime('%Y-%m-%d') == date_str:
                sell = True

            if sell:
                amount = pos['shares'] * sell_price
                fee = amount * (COMMISSION_SELL + STAMP_DUTY)
                cash += amount - fee
                completed.append({
                    'stock': stock,
                    'buy_date': pos['buy_date'],
                    'sell_date': datetime.strptime(date_str, '%Y-%m-%d'),
                    'buy_price': pos['buy_price'],
                    'sell_price': sell_price,
                    'shares': pos['shares'],
                    'return': (sell_price - pos['buy_price']) / pos['buy_price'],
                })
            else:
                new_positions.append(pos)
        positions = new_positions

        # ---- 买入 ----
        cands = trades_by_buy.get(date_str, [])
        held = {p['stock'] for p in positions}
        cands = [c for c in cands if c['stock'] not in held]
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
            })

        # ---- 净值 ----
        mv = 0.0
        for pos in positions:
            p = price_dict[pos['stock']].get(date_str)
            if p is None or np.isnan(p):
                p = pos['buy_price']
            mv += pos['shares'] * p

        records.append({
            'date': datetime.strptime(date_str, '%Y-%m-%d'),
            'cash': cash,
            'mv': mv,
            'total': cash + mv,
            'pos_count': len(positions),
        })

    return pd.DataFrame(records), pd.DataFrame(completed)


def print_report(df_records, df_trades):
    df_records = df_records.sort_values('date').reset_index(drop=True)
    df_records['nav'] = df_records['total'] / INITIAL_CAPITAL
    df_records['nav_max'] = df_records['nav'].cummax()
    df_records['drawdown'] = (df_records['nav'] - df_records['nav_max']) / df_records['nav_max']

    print("\n" + "=" * 60)
    print("策略回测报告 V2")
    print("=" * 60)
    print(f"规则: X={X}, 持有<={HOLD_DAYS}天, 止损{STOP_LOSS*100:.0f}%, 年线过滤, 单笔{POSITION_SIZE}")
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
        pf = (wins['return'].sum() / abs(losses['return'].sum())) if losses['return'].sum() != 0 else float('inf')
        print(f"胜率     : {win_rate:.1f}%")
        print(f"平均盈利 : {avg_win:.2f}%")
        print(f"平均亏损 : {avg_loss:.2f}%")
        print(f"盈亏比   : {pf:.2f}")
        print(f"单笔平均 : {df_trades['return'].mean()*100:.2f}%")

    df_records[['date', 'nav', 'total', 'pos_count']].to_csv('backtest_v2_nav.csv', index=False, encoding='utf-8-sig')
    df_trades.to_csv('backtest_v2_trades.csv', index=False, encoding='utf-8-sig')
    print("\n净值曲线: backtest_v2_nav.csv")
    print("交易明细: backtest_v2_trades.csv")


if __name__ == '__main__':
    signals, price_dict = precompute_v2()
    df_records, df_trades = run_backtest_v2(signals, price_dict)
    print_report(df_records, df_trades)
