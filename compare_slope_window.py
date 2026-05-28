"""
对比 slope 窗口: 20天 vs 10天 (X=20)
包含: 纯事件统计 + 策略回测(年线过滤+10天持有+-5%止损)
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


def rolling_slope(series: pd.Series, window: int):
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def precompute(window: int):
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_events = []
    price_dict = {}
    print(f"\n>>> Computing with slope window = {window} ...")

    for i, fname in enumerate(files):
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, low_memory=False)
            if len(df) < X * 10 + 70:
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
            slope = rolling_slope(c, window)

            # 触发条件
            trigger = (~suspended) & (c < s4_line) & (slope > 0) & (slope.shift(1) <= 0)

            dates = df['date'].tolist()
            price_dict[stock] = dict(zip(df['date'].dt.strftime('%Y-%m-%d').tolist(), c.values))

            for idx in df[trigger].index:
                buy_date = dates[idx]
                buy_price = c.iloc[idx]
                rec = {'stock': stock, 'buy_date': buy_date, 'buy_price': buy_price,
                       'slope': slope.iloc[idx], 'year_line': year_line.iloc[idx]}
                for h in (5, 10, 20, 60):
                    sell_idx = idx + h
                    if sell_idx < len(df):
                        rec[f'ret_{h}d'] = (c.iloc[sell_idx] - buy_price) / buy_price * 100
                    else:
                        rec[f'ret_{h}d'] = np.nan
                all_events.append(rec)
        except Exception:
            pass

        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}, events: {len(all_events)}")

    print(f"Done. Total events: {len(all_events)}")
    return pd.DataFrame(all_events), price_dict


def backtest(events_df: pd.DataFrame, price_dict: dict, label: str):
    """策略回测: 年线过滤 + 10天持有 + -5%止损, 单票5万, 最多20只"""
    HOLD_DAYS = 10
    POS_SIZE = 50000
    MAX_POS = 20
    INIT = 1_000_000
    SL = -0.05

    # 过滤年线
    signals = events_df[events_df['buy_price'] > events_df['year_line']].to_dict('records')
    print(f"  Signals after year-line filter: {len(signals)}")

    # 预计算精确卖出日期 (第 HOLD_DAYS 个交易日)
    # 需要从 price_dict 的日期序列找
    trades_by_buy = defaultdict(list)
    for s in signals:
        trades_by_buy[s['buy_date'].strftime('%Y-%m-%d')].append(s)

    all_dates = set()
    for prices in price_dict.values():
        all_dates.update(prices.keys())
    all_dates = sorted(all_dates)

    cash = INIT
    positions = []
    records = []
    completed = []

    for date_str in all_dates:
        # 卖出
        new_pos = []
        for pos in positions:
            stock = pos['stock']
            p = price_dict[stock].get(date_str)
            if p is None or np.isnan(p):
                p = pos['buy_price']
            ret = (p - pos['buy_price']) / pos['buy_price']
            sell = False
            sell_price = p
            if ret <= SL:
                sell = True
            elif pos['sell_date'].strftime('%Y-%m-%d') == date_str:
                sell = True
            if sell:
                amount = pos['shares'] * sell_price
                fee = amount * 0.0013
                cash += amount - fee
                completed.append({'stock': stock, 'return': (sell_price - pos['buy_price']) / pos['buy_price']})
            else:
                new_pos.append(pos)
        positions = new_pos

        # 买入
        cands = trades_by_buy.get(date_str, [])
        held = {p['stock'] for p in positions}
        cands = [c for c in cands if c['stock'] not in held]
        cands.sort(key=lambda x: x['slope'], reverse=True)
        for cand in cands:
            if len(positions) >= MAX_POS or cash < POS_SIZE:
                break
            price = cand['buy_price']
            shares = int(POS_SIZE / price / 100) * 100
            if shares == 0:
                continue
            cost = shares * price
            fee = cost * 0.0003
            if cash < cost + fee:
                continue
            cash -= cost + fee
            # 精确卖出日期 = buy_date 后第 HOLD_DAYS 个交易日
            # 需要从该股票的交易日历查找
            stock_dates = sorted(price_dict[cand['stock']].keys())
            try:
                idx = stock_dates.index(date_str)
                sell_date_str = stock_dates[idx + HOLD_DAYS] if idx + HOLD_DAYS < len(stock_dates) else None
            except ValueError:
                sell_date_str = None
            if sell_date_str:
                positions.append({
                    'stock': cand['stock'],
                    'buy_price': price,
                    'shares': shares,
                    'sell_date': datetime.strptime(sell_date_str, '%Y-%m-%d'),
                })

        # 净值
        mv = 0.0
        for pos in positions:
            p = price_dict[pos['stock']].get(date_str)
            if p is None or np.isnan(p):
                p = pos['buy_price']
            mv += pos['shares'] * p
        records.append({'date': datetime.strptime(date_str, '%Y-%m-%d'), 'total': cash + mv})

    df_rec = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    df_rec['nav'] = df_rec['total'] / INIT
    df_rec['nav_max'] = df_rec['nav'].cummax()
    df_rec['dd'] = (df_rec['nav'] - df_rec['nav_max']) / df_rec['nav_max']

    total_ret = (df_rec['nav'].iloc[-1] - 1) * 100
    years = (df_rec['date'].iloc[-1] - df_rec['date'].iloc[0]).days / 365.25
    annual = ((df_rec['nav'].iloc[-1]) ** (1 / years) - 1) * 100 if years > 0 else 0
    max_dd = df_rec['dd'].min() * 100

    df_comp = pd.DataFrame(completed)
    win_rate = (df_comp['return'] > 0).mean() * 100 if len(df_comp) > 0 else 0
    avg_ret = df_comp['return'].mean() * 100 if len(df_comp) > 0 else 0

    print(f"\n  === {label} ===")
    print(f"  交易次数: {len(df_comp)}")
    print(f"  总收益  : {total_ret:.2f}%")
    print(f"  年化    : {annual:.2f}%")
    print(f"  最大回撤: {max_dd:.2f}%")
    print(f"  胜率    : {win_rate:.1f}%")
    print(f"  单笔均  : {avg_ret:.2f}%")
    return df_rec, df_comp


def print_event_stats(df: pd.DataFrame, label: str):
    print(f"\n========== {label} 纯事件统计 ==========")
    for h in (5, 10, 20, 60):
        valid = df[f'ret_{h}d'].dropna()
        print(f"  {h}d: n={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")
    df['year'] = pd.to_datetime(df['buy_date']).dt.year
    print(f"\n  Annual 20d mean:")
    for yr, grp in sorted(df.groupby('year')):
        valid = grp['ret_20d'].dropna()
        if len(valid):
            print(f"    {yr}: n={len(valid):>6}, mean={valid.mean():>6.2f}%, win={(valid>0).mean()*100:>5.1f}%")


def main():
    # 10天斜率
    df_10, price_dict_10 = precompute(10)
    print_event_stats(df_10, "Slope 10d")

    # 20天斜率
    df_20, price_dict_20 = precompute(20)
    print_event_stats(df_20, "Slope 20d")

    # 策略回测对比
    print("\n>>> Running backtests...")
    backtest(df_10, price_dict_10, "Slope 10d + Year-line + StopLoss")
    backtest(df_20, price_dict_20, "Slope 20d + Year-line + StopLoss")


if __name__ == '__main__':
    main()
