"""
X=20，S4 下方 + 20d 斜率由负转正，且斜率角度保持在 10°~30°
角度计算: angle = atan(slope) * 180/pi  （slope 单位: 价格/天）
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


def precompute(angle_min: float = 10.0, angle_max: float = 30.0):
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_events = []
    price_dict = {}
    print(f"Precomputing with angle filter {angle_min}°~{angle_max}° ...")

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
            angle = np.degrees(np.arctan(slope))

            trigger = (~suspended) & (c < s4_line) & (slope > 0) & (slope.shift(1) <= 0) & (angle >= angle_min) & (angle <= angle_max)

            dates = df['date'].tolist()
            price_dict[stock] = dict(zip(df['date'].dt.strftime('%Y-%m-%d').tolist(), c.values))

            for idx in df[trigger].index:
                buy_date = dates[idx]
                buy_price = c.iloc[idx]
                rec = {
                    'stock': stock, 'buy_date': buy_date, 'buy_price': buy_price,
                    'slope': slope.iloc[idx], 'angle': angle.iloc[idx],
                    'year_line': year_line.iloc[idx]
                }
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
    HOLD_DAYS = 10
    POS_SIZE = 50000
    MAX_POS = 20
    INIT = 1_000_000
    SL = -0.05

    signals = events_df[events_df['buy_price'] > events_df['year_line']].to_dict('records')
    print(f"  Signals after year-line filter: {len(signals)}")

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
    print(f"总事件数: {len(df)}")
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
    # 有角度过滤
    df_angle, price_dict_angle = precompute(angle_min=10.0, angle_max=30.0)
    print_event_stats(df_angle, "Angle 10~30°")
    rec_angle, comp_angle = backtest(df_angle, price_dict_angle, "Angle 10~30° + Year-line + StopLoss")

    # 无角度过滤（作为对照）
    df_noangle, price_dict_noangle = precompute(angle_min=-90.0, angle_max=90.0)
    print_event_stats(df_noangle, "No angle filter (all positive slope)")
    rec_noangle, comp_noangle = backtest(df_noangle, price_dict_noangle, "No angle + Year-line + StopLoss")

    print("\n" + "="*60)
    print("横向对比")
    print("="*60)
    print(f"{'指标':<20} | {'Angle 10~30°':>14} | {'无角度过滤':>14}")
    print("-"*60)
    for label, a, b in [
        ("事件总数", len(df_angle), len(df_noangle)),
        ("年线后信号", len(df_angle[df_angle['buy_price']>df_angle['year_line']]), len(df_noangle[df_noangle['buy_price']>df_noangle['year_line']])),
        ("策略交易数", len(comp_angle), len(comp_noangle)),
    ]:
        print(f"{label:<20} | {a:>14} | {b:>14}")


if __name__ == '__main__':
    main()
