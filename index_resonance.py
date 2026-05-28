"""
指数共振过滤：构建全A等权指数，对比不同共振条件的策略效果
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


def rolling_slope(series: pd.Series, window: int = 20):
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def build_market_index():
    """构建全A等权指数（每日后复权收盘价中位数）"""
    cache_path = 'market_index.csv'
    if os.path.exists(cache_path):
        print("Loading cached market index...")
        return pd.read_csv(cache_path, parse_dates=['date'])

    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    print(f"Building market index from {len(files)} stocks...")
    all_dates = defaultdict(list)

    for i, fname in enumerate(files):
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, usecols=[0, 15])
            df.columns = ['date', 'close']
            df['date'] = pd.to_datetime(df['date'])
            df['close'] = df['close'].astype(float)
            for _, row in df.iterrows():
                if pd.notna(row['close']):
                    all_dates[row['date']].append(row['close'])
        except Exception:
            pass
        if (i + 1) % 1000 == 0:
            print(f"  processed {i+1}")

    dates = sorted(all_dates.keys())
    index_vals = [np.median(all_dates[d]) for d in dates]
    df_index = pd.DataFrame({'date': dates, 'close': index_vals})
    df_index = df_index.sort_values('date').reset_index(drop=True)
    df_index['ma20'] = df_index['close'].rolling(20, min_periods=20).mean()
    df_index['ma60'] = df_index['close'].rolling(60, min_periods=60).mean()
    df_index['slope20'] = rolling_slope(df_index['close'], 20)
    df_index.to_csv(cache_path, index=False)
    print(f"Market index saved: {cache_path}")
    return df_index


def precompute(market_df: pd.DataFrame):
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    price_dict = {}
    events = []
    print(f"\nPrecomputing signals...")

    # 把指数条件转为 dict，方便 O(1) 查询
    index_by_date = {}
    for _, row in market_df.iterrows():
        d = row['date'].strftime('%Y-%m-%d')
        index_by_date[d] = {
            'close': row['close'],
            'ma20': row['ma20'],
            'ma60': row['ma60'],
            'slope20': row['slope20'],
        }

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
            slope = rolling_slope(c, 20)

            base = (~suspended) & (c < s4_line) & (slope > 0) & (slope.shift(1) <= 0)

            dates = df['date'].tolist()
            price_dict[stock] = dict(zip(df['date'].dt.strftime('%Y-%m-%d').tolist(), c.values))

            for idx in df[base].index:
                d_str = dates[idx].strftime('%Y-%m-%d')
                idx_info = index_by_date.get(d_str)
                if idx_info is None:
                    continue
                rec = {
                    'stock': stock,
                    'buy_date': dates[idx],
                    'buy_price': c.iloc[idx],
                    'year_line': year_line.iloc[idx],
                    'idx_close': idx_info['close'],
                    'idx_ma20': idx_info['ma20'],
                    'idx_ma60': idx_info['ma60'],
                    'idx_slope20': idx_info['slope20'],
                }
                for h in (5, 10, 20, 60):
                    si = idx + h
                    rec[f'ret_{h}d'] = (c.iloc[si] - c.iloc[idx]) / c.iloc[idx] * 100 if si < len(df) else np.nan
                events.append(rec)
        except Exception:
            pass
        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}, events: {len(events)}")

    print(f"Done. Total events: {len(events)}")
    return pd.DataFrame(events), price_dict


def backtest(events_df: pd.DataFrame, price_dict: dict, label: str):
    HOLD_DAYS, POS_SIZE, MAX_POS, INIT, SL = 10, 50000, 20, 1_000_000, -0.05
    signals = events_df[events_df['buy_price'] > events_df['year_line']].to_dict('records')
    trades_by_buy = defaultdict(list)
    for s in signals:
        trades_by_buy[s['buy_date'].strftime('%Y-%m-%d')].append(s)

    all_dates = sorted({d for prices in price_dict.values() for d in prices.keys()})
    cash = INIT
    positions = []
    records = []
    completed = []

    for date_str in all_dates:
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

        cands = trades_by_buy.get(date_str, [])
        held = {p['stock'] for p in positions}
        cands = [c for c in cands if c['stock'] not in held]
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
            stock_dates = sorted(price_dict[cand['stock']].keys())
            try:
                idx = stock_dates.index(date_str)
                sell_str = stock_dates[idx + HOLD_DAYS] if idx + HOLD_DAYS < len(stock_dates) else None
            except ValueError:
                sell_str = None
            if sell_str:
                positions.append({
                    'stock': cand['stock'], 'buy_price': price, 'shares': shares,
                    'sell_date': datetime.strptime(sell_str, '%Y-%m-%d')
                })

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
    print(f"\n========== {label} ==========")
    print(f"事件总数: {len(df)}")
    for h in (5, 10, 20, 60):
        valid = df[f'ret_{h}d'].dropna()
        print(f"  {h}d: n={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")


def main():
    market_df = build_market_index()
    df_events, price_dict = precompute(market_df)

    # 定义过滤条件
    filters = {
        "无共振": df_events,
        "指数>MA20": df_events[df_events['idx_close'] > df_events['idx_ma20']],
        "指数>MA60": df_events[df_events['idx_close'] > df_events['idx_ma60']],
        "指数斜率>0": df_events[df_events['idx_slope20'] > 0],
    }

    print("\n>>> 纯事件统计对比")
    for label, sub in filters.items():
        print_event_stats(sub, label)

    print("\n>>> 策略回测对比")
    results = {}
    for label, sub in filters.items():
        rec, comp = backtest(sub, price_dict, label)
        results[label] = (rec, comp)

    print("\n" + "="*70)
    print("横向对比 (纯事件 20d 平均收益 / 胜率)")
    print("="*70)
    for label, sub in filters.items():
        valid = sub['ret_20d'].dropna()
        print(f"  {label:<12}: n={len(valid):>6}, mean={valid.mean():>6.2f}%, win={(valid>0).mean()*100:>5.1f}%")


if __name__ == '__main__':
    main()
