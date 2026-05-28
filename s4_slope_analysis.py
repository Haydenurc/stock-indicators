"""
X=50，股价在 S4 下方（close < maab*0.98）时，
20 日线性回归斜率由负转正，之后涨跌统计。
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
USE_ADJUSTED = True
X = 50


def rolling_slope(series: pd.Series, window: int = 20):
    """向量化计算滚动线性回归斜率。x = 0..window-1"""
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    # rolling(window) 后，用 dot product
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def calc_signals(df: pd.DataFrame, stock_code: str):
    df = df.copy()
    df['date'] = pd.to_datetime(df.iloc[:, 0])
    df = df.sort_values('date').reset_index(drop=True)

    if len(df) < X * 10 + 60:
        return pd.DataFrame()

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

    # X=50 指标
    a = c.rolling(window=X * 4, min_periods=X * 4).mean()
    A, B, Cc = c, c.shift(X), c.shift(X * 2)
    MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
    MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
    b = np.maximum(MINMAX, MAXMIN)
    maab = b.rolling(window=X * 10, min_periods=X * 10).mean()

    # S4 线位置
    s4_line = maab * 0.98

    # 20 日线性回归斜率
    slope_20 = rolling_slope(c, 20)

    # 触发条件：
    # 1. close < s4_line（股价在 S4 下方）
    # 2. slope_20 > 0（当天斜率为正）
    # 3. slope_20.shift(1) <= 0（前一天斜率为非正，即由负转正）
    cond = (c < s4_line) & (slope_20 > 0) & (slope_20.shift(1) <= 0)

    df['close'] = c
    df['maab'] = maab
    df['s4_line'] = s4_line
    df['slope_20'] = slope_20
    df['trigger'] = cond

    return df


def analyze_stock(df: pd.DataFrame, stock_code: str):
    df = calc_signals(df, stock_code)
    if df.empty or not df['trigger'].any():
        return []

    triggers = df[df['trigger']].index.tolist()
    close_vals = df['close'].values
    recs = []

    for idx in triggers:
        base_price = close_vals[idx]
        if base_price == 0 or np.isnan(base_price):
            continue
        rec = {
            'stock': stock_code,
            'date': df.loc[idx, 'date'],
            'base_price': base_price,
            'maab': df.loc[idx, 'maab'],
            's4_line': df.loc[idx, 's4_line'],
            'slope_20': df.loc[idx, 'slope_20'],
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
    print(f"Found {len(files)} stocks. Processing with X={X}...")

    all_recs = []
    processed = 0
    for fname in files:
        path = os.path.join(DATA_DIR, fname)
        stock_code = fname.replace('.csv', '')
        try:
            df = pd.read_csv(path, encoding='utf-8', dtype=str, low_memory=False)
            df.columns = [f'col_{i}' for i in range(len(df.columns))]
            recs = analyze_stock(df, stock_code)
            all_recs.extend(recs)
            if recs:
                processed += 1
        except Exception:
            pass

    print(f"Done. Stocks with triggers: {processed}")
    print(f"Total trigger events: {len(all_recs)}")

    if not all_recs:
        print("No events found.")
        return

    result = pd.DataFrame(all_recs)
    result.to_csv('s4_slope_turn_positive.csv', index=False, encoding='utf-8-sig')

    print("\n========== Trigger: close < S4_line & 20d slope turns positive ==========")
    for h in (5, 10, 20, 60):
        col = f'ret_{h}d'
        valid = result[col].dropna()
        print(f"\n--- After {h} days ---")
        print(f"  samples : {len(valid)}")
        print(f"  mean    : {valid.mean():.2f}%")
        print(f"  median  : {valid.median():.2f}%")
        print(f"  win rate: {(valid > 0).mean()*100:.1f}%")
        print(f"  std     : {valid.std():.2f}%")
        print(f"  min/max : {valid.min():.2f}% / {valid.max():.2f}%")

    # 年度
    result['year'] = pd.to_datetime(result['date']).dt.year
    print("\n--- Annual 20d mean ---")
    for yr, grp in sorted(result.groupby('year')):
        valid = grp['ret_20d'].dropna()
        if len(valid):
            print(f"  {yr}: n={len(valid):>6}, mean={valid.mean():>6.2f}%, win={(valid>0).mean()*100:>5.1f}%")


if __name__ == '__main__':
    main()
