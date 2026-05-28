"""
对比三种角度口径:
A) 绝对角度: atan(slope)              -> 太苛刻，与股价强相关
B) 归一化角度: atan(slope*20/close)   -> 20天累计涨幅的角度
C) 无角度过滤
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


def precompute():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    events_abs = []
    events_norm = []
    events_all = []
    price_dict = {}
    print("Precomputing all variants...")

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

            # 两种角度
            angle_abs = np.degrees(np.arctan(slope))
            angle_norm = np.degrees(np.arctan(slope * 20 / c))

            # 基础触发: S4下方 + 斜率转正
            base = (~suspended) & (c < s4_line) & (slope > 0) & (slope.shift(1) <= 0)

            trigger_abs = base & (angle_abs >= 10) & (angle_abs <= 30)
            trigger_norm = base & (angle_norm >= 10) & (angle_norm <= 30)
            trigger_all = base

            dates = df['date'].tolist()
            price_dict[stock] = dict(zip(df['date'].dt.strftime('%Y-%m-%d').tolist(), c.values))

            def add_events(trigger_mask, storage):
                for idx in df[trigger_mask].index:
                    rec = {
                        'stock': stock, 'buy_date': dates[idx], 'buy_price': c.iloc[idx],
                        'year_line': year_line.iloc[idx]
                    }
                    for h in (5, 10, 20, 60):
                        si = idx + h
                        rec[f'ret_{h}d'] = (c.iloc[si] - c.iloc[idx]) / c.iloc[idx] * 100 if si < len(df) else np.nan
                    storage.append(rec)

            add_events(trigger_abs, events_abs)
            add_events(trigger_norm, events_norm)
            add_events(trigger_all, events_all)
        except Exception:
            pass

        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}")

    print(f"Done. abs={len(events_abs)}, norm={len(events_norm)}, all={len(events_all)}")
    return (pd.DataFrame(events_abs), pd.DataFrame(events_norm), pd.DataFrame(events_all), price_dict)


def backtest(events_df: pd.DataFrame, price_dict: dict, label: str):
    HOLD_DAYS = 10
    POS_SIZE = 50000
    MAX_POS = 20
    INIT = 1_000_000
    SL = -0.05

    signals = events_df[events_df['buy_price'] > events_df['year_line']].to_dict('records')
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
    df['year'] = pd.to_datetime(df['buy_date']).dt.year
    print(f"\n  Annual 20d:")
    for yr, grp in sorted(df.groupby('year')):
        valid = grp['ret_20d'].dropna()
        if len(valid):
            print(f"    {yr}: n={len(valid):>6}, mean={valid.mean():>6.2f}%, win={(valid>0).mean()*100:>5.1f}%")


def main():
    df_abs, df_norm, df_all, price_dict = precompute()
    print_event_stats(df_abs, "A) 绝对角度 10~30°")
    print_event_stats(df_norm, "B) 归一化角度 10~30° (slope*20/close)")
    print_event_stats(df_all,  "C) 无角度过滤")

    print("\n>>> Running backtests...")
    backtest(df_abs, price_dict, "A) 绝对角度 + Year-line + StopLoss")
    backtest(df_norm, price_dict, "B) 归一化角度 + Year-line + StopLoss")
    backtest(df_all, price_dict, "C) 无角度 + Year-line + StopLoss")

    print("\n" + "="*70)
    print("横向对比 (纯事件 20d 平均收益 / 胜率)")
    print("="*70)
    for label, df in [("绝对角度", df_abs), ("归一化角度", df_norm), ("无过滤", df_all)]:
        valid = df['ret_20d'].dropna()
        print(f"  {label:<10}: n={len(valid):>6}, mean={valid.mean():>6.2f}%, win={(valid>0).mean()*100:>5.1f}%")


if __name__ == '__main__':
    main()
