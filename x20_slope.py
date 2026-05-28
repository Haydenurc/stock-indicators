"""
X=20，对比两组条件的胜率变化：
A) 纯 S4 结束
B) S4 下方(close < maab*0.98) + 20d 斜率由负转正
"""
import os
import warnings
import numpy as np
import pandas as pd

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


def process_stock(df: pd.DataFrame, stock_code: str):
    df = df.copy()
    df['date'] = pd.to_datetime(df.iloc[:, 0])
    df = df.sort_values('date').reset_index(drop=True)

    if len(df) < X * 10 + 60:
        return None

    if USE_ADJUSTED and len(df.columns) >= 16:
        l = df.iloc[:, 14].astype(float)
        c = df.iloc[:, 15].astype(float)
    else:
        l = df.iloc[:, 3].astype(float)
        c = df.iloc[:, 4].astype(float)

    A, B, Cc = c, c.shift(X), c.shift(X * 2)
    MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
    MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
    b = np.maximum(MINMAX, MAXMIN)
    maab = b.rolling(window=X * 10, min_periods=X * 10).mean()

    S4 = (l < maab) & (b > maab)
    s4_line = maab * 0.98
    slope_20 = rolling_slope(c, 20)

    # 条件 A: S4 结束日 (连续S4的最后一天)
    s4 = S4.fillna(False)
    group = (~s4).cumsum()
    s4_end_dates = set()
    for g_id, grp in df[s4].groupby(group[s4]):
        s4_end_dates.add(grp.index[-1])

    # 条件 B: close < s4_line 且 slope_20 由负转正
    cond_b = (c < s4_line) & (slope_20 > 0) & (slope_20.shift(1) <= 0)

    close_vals = c.values
    dates = df['date'].values
    recs = []

    for idx in range(len(df)):
        is_s4_end = idx in s4_end_dates
        is_cond_b = cond_b.iloc[idx]
        if not (is_s4_end or is_cond_b):
            continue
        base_price = close_vals[idx]
        if base_price == 0 or np.isnan(base_price):
            continue
        rec = {
            'stock': stock_code,
            'date': dates[idx],
            'base_price': base_price,
            'is_s4_end': is_s4_end,
            'is_cond_b': is_cond_b,
        }
        for h in (5, 10, 20, 60):
            fut = idx + h
            if fut < len(df):
                rec[f'ret_{h}d'] = (close_vals[fut] - base_price) / base_price * 100
            else:
                rec[f'ret_{h}d'] = np.nan
        recs.append(rec)
    return recs


def main():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_recs = []
    for fname in files:
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, low_memory=False)
            df.columns = [f'col_{i}' for i in range(len(df.columns))]
            recs = process_stock(df, fname.replace('.csv', ''))
            if recs:
                all_recs.extend(recs)
        except Exception:
            pass

    df_all = pd.DataFrame(all_recs)
    print(f"Total events: A={df_all['is_s4_end'].sum()}, B={df_all['is_cond_b'].sum()}")

    # 分别统计
    for label, mask in [("A) Pure S4 END", df_all['is_s4_end']), ("B) S4_below + slope_turn_pos", df_all['is_cond_b'])]:
        sub = df_all[mask]
        print(f"\n{'='*60}")
        print(f"{label}  (X={X})")
        print(f"{'='*60}")
        for h in (5, 10, 20, 60):
            valid = sub[f'ret_{h}d'].dropna()
            print(f"  {h}d: samples={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")

        # 年度 20d 胜率
        sub['year'] = pd.to_datetime(sub['date']).dt.year
        print(f"\n  Annual 20d win rate:")
        for yr, grp in sorted(sub.groupby('year')):
            valid = grp['ret_20d'].dropna()
            if len(valid):
                print(f"    {yr}: n={len(valid):>6}, mean={valid.mean():>5.2f}%, win={(valid>0).mean()*100:>5.1f}%")

    # 交叉：条件 B 里有多少也在 A 里？
    both = df_all[df_all['is_s4_end'] & df_all['is_cond_b']]
    print(f"\nOverlap: {len(both)} events satisfy both A and B simultaneously")

    df_all.to_csv('x20_comparison.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
