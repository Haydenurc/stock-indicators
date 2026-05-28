"""
对比 X=10, 20, 50 时 S4 结束后的趋势差异
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
USE_ADJUSTED = True


def calc_for_x(df: pd.DataFrame, X: int, stock_code: str):
    """对单只股票计算指定 X 的指标并返回 S4 区间及收益"""
    df = df.copy()
    df['date'] = pd.to_datetime(df.iloc[:, 0])
    df = df.sort_values('date').reset_index(drop=True)

    if len(df) < X * 10 + 60:
        return []

    if USE_ADJUSTED and len(df.columns) >= 16:
        o = df.iloc[:, 12].astype(float)
        h = df.iloc[:, 13].astype(float)
        l = df.iloc[:, 14].astype(float)
        c = df.iloc[:, 15].astype(float)
    else:
        o = df.iloc[:, 1].astype(float)
        h = df.iloc[:, 2].astype(float)
        l = df.iloc[:, 3].astype(float)
        c = df.iloc[:, 4].astype(float)

    a = c.rolling(window=X * 4, min_periods=X * 4).mean()
    A, B, Cc = c, c.shift(X), c.shift(X * 2)

    MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
    MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
    b = np.maximum(MINMAX, MAXMIN)
    maab = b.rolling(window=X * 10, min_periods=X * 10).mean()

    S4 = (l < maab) & (b > maab)
    df['S4'] = S4
    df['close'] = c

    # 提取 S4 连续区间
    s4 = df['S4'].fillna(False)
    if not s4.any():
        return []

    group = (~s4).cumsum()
    recs = []
    close_vals = df['close'].values
    for g_id, grp in df[s4].groupby(group[s4]):
        end_idx = grp.index[-1]
        if end_idx >= len(df) - 1:
            continue
        base_price = close_vals[end_idx]
        if base_price == 0 or np.isnan(base_price):
            continue

        rec = {
            'stock': stock_code,
            'x': X,
            'end_date': grp['date'].iloc[-1],
            'base_price': base_price,
        }
        for h in (5, 10, 20, 60):
            fut_idx = end_idx + h
            if fut_idx < len(df):
                rec[f'ret_{h}d'] = (close_vals[fut_idx] - base_price) / base_price * 100
            else:
                rec[f'ret_{h}d'] = np.nan
        recs.append(rec)
    return recs


def run_x(X: int):
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_recs = []
    processed = 0
    for fname in files:
        path = os.path.join(DATA_DIR, fname)
        stock_code = fname.replace('.csv', '')
        try:
            df = pd.read_csv(path, encoding='utf-8', dtype=str, low_memory=False)
            df.columns = [f'col_{i}' for i in range(len(df.columns))]
            recs = calc_for_x(df, X, stock_code)
            all_recs.extend(recs)
            if recs:
                processed += 1
        except Exception:
            pass
    return pd.DataFrame(all_recs)


def print_summary(df: pd.DataFrame, X: int):
    print(f"\n{'='*60}")
    print(f"X = {X}  (a={X*4}, b-shift={X}/{X*2}, maab={X*10})")
    print(f"{'='*60}")
    print(f"Valid stocks with S4: {df['stock'].nunique()}")
    print(f"Total S4 segments   : {len(df)}")

    for h in (5, 10, 20, 60):
        col = f'ret_{h}d'
        valid = df[col].dropna()
        if len(valid) == 0:
            continue
        print(f"\n  --- After {h} days ---")
        print(f"    samples : {len(valid)}")
        print(f"    mean    : {valid.mean():.2f}%")
        print(f"    median  : {valid.median():.2f}%")
        print(f"    win     : {(valid > 0).mean()*100:.1f}%")
        print(f"    std     : {valid.std():.2f}%")
        print(f"    min/max : {valid.min():.2f}% / {valid.max():.2f}%")

    # 年度 20d
    df['year'] = pd.to_datetime(df['end_date']).dt.year
    print(f"\n  --- Annual 20d mean ---")
    for yr, grp in sorted(df.groupby('year')):
        valid = grp['ret_20d'].dropna()
        if len(valid):
            print(f"    {yr}: n={len(valid):>6}, mean={valid.mean():>6.2f}%, win={(valid>0).mean()*100:>5.1f}%")


def main():
    results = {}
    for X in (10, 20, 50):
        print(f"\n>>> Running X={X} ...")
        df = run_x(X)
        results[X] = df
        df.to_csv(f's4_after_end_X{X}.csv', index=False, encoding='utf-8-sig')
        print_summary(df, X)

    # 横向对比表
    print(f"\n\n{'='*60}")
    print("横向对比 (S4 结束后平均收益 %)")
    print(f"{'='*60}")
    print(f"{'X':>4} | {'5d':>7} | {'10d':>7} | {'20d':>7} | {'60d':>7} | {'segments':>10}")
    print("-" * 60)
    for X in (10, 20, 50):
        df = results[X]
        if df.empty:
            continue
        vals = []
        for h in (5, 10, 20, 60):
            m = df[f'ret_{h}d'].mean()
            vals.append(f"{m:.2f}" if pd.notna(m) else "N/A")
        print(f"{X:>4} | {vals[0]:>7} | {vals[1]:>7} | {vals[2]:>7} | {vals[3]:>7} | {len(df):>10}")


if __name__ == '__main__':
    main()
