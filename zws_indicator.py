"""
通达信指标 zws.txt 的 Python 实现
目标：观察 S4 结束后的趋势

zws.txt 核心逻辑（X=20）:
- a  = MA(close, 80)
- b  = MAX( MIN(MAX(A,B),MAX(B,C)), MAX(MIN(A,B),MIN(B,C)) )
      其中 A=close, B=REF(close,20), C=REF(close,40)
- bb = MA(b, 2)
- maab = MA(b, 200)
- S4 = low < maab and b > maab
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ---------------------------
# 参数
# ---------------------------
X = 20
DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
USE_ADJUSTED = True  # 使用后复权价格

# ---------------------------
# 指标计算
# ---------------------------
def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['date'] = pd.to_datetime(df.iloc[:, 0])
    df = df.sort_values('date').reset_index(drop=True)

    if USE_ADJUSTED and len(df.columns) >= 16:
        # 后复权列位置: 12开盘, 13最高, 14最低, 15收盘
        o = df.iloc[:, 12].astype(float)
        h = df.iloc[:, 13].astype(float)
        l = df.iloc[:, 14].astype(float)
        c = df.iloc[:, 15].astype(float)
    else:
        o = df.iloc[:, 1].astype(float)
        h = df.iloc[:, 2].astype(float)
        l = df.iloc[:, 3].astype(float)
        c = df.iloc[:, 4].astype(float)

    # a = MA(c, X*4)
    a = c.rolling(window=X * 4, min_periods=X * 4).mean()

    # A, B, Cc
    A = c
    B = c.shift(X)
    Cc = c.shift(X * 2)

    # b 的通达信原逻辑
    MAXAB = np.maximum(A, B)
    MAXBC = np.maximum(B, Cc)
    MINMAX = np.minimum(MAXAB, MAXBC)

    MINAB = np.minimum(A, B)
    MINBC = np.minimum(B, Cc)
    MAXMIN = np.maximum(MINAB, MINBC)

    b = np.maximum(MINMAX, MAXMIN)
    bb = b.rolling(window=2, min_periods=2).mean()
    maab = b.rolling(window=X * 10, min_periods=X * 10).mean()

    # S 信号 (布尔)
    S0 = (a <= b) & (a >= maab)
    S1 = (a > maab) & (maab > b)
    body = (c - o) / o
    lc = c.shift(1).rolling(window=3, min_periods=3).min()
    S2 = (body > 0.02) & (lc <= b) & (c > b) & (b.shift(1) < maab.shift(1))
    S3 = (c < maab) & (b < maab)
    S4 = (l < maab) & (b > maab)

    year_line = c.rolling(window=255, min_periods=255).mean()
    ma25 = c.rolling(window=25, min_periods=25).mean()

    df['open'] = o
    df['high'] = h
    df['low'] = l
    df['close'] = c
    df['a'] = a
    df['b'] = b
    df['bb'] = bb
    df['maab'] = maab
    df['S0'] = S0
    df['S1'] = S1
    df['S2'] = S2
    df['S3'] = S3
    df['S4'] = S4
    df['年线'] = year_line
    df['ma25'] = ma25
    return df


# ---------------------------
# S4 区间提取
# ---------------------------
def extract_s4_segments(df: pd.DataFrame, stock_code: str):
    """返回每个 S4 连续区间的 (start_idx, end_idx, start_date, end_date)"""
    s4 = df['S4'].fillna(False)
    if not s4.any():
        return []

    # 用 cumsum 给每个 True 块唯一编号
    group = (~s4).cumsum()
    segments = []
    for g_id, grp in df[s4].groupby(group[s4]):
        segments.append({
            'stock': stock_code,
            'start_idx': grp.index[0],
            'end_idx': grp.index[-1],
            'start_date': grp['date'].iloc[0],
            'end_date': grp['date'].iloc[-1],
        })
    return segments


# ---------------------------
# 收益统计
# ---------------------------
def calc_returns(df: pd.DataFrame, segments, horizons=(5, 10, 20, 60), mode='after_end'):
    """
    mode='after_end' : 以 S4 区间结束日收盘价为基准
    mode='after_start': 以 S4 区间开始日收盘价为基准
    """
    results = []
    close = df['close'].values
    for seg in segments:
        if mode == 'after_end':
            base_idx = int(seg['end_idx'])
        else:
            base_idx = int(seg['start_idx'])

        if base_idx >= len(df) - 1:
            continue
        base_price = close[base_idx]
        if base_price == 0 or np.isnan(base_price):
            continue

        rec = {
            'stock': seg['stock'],
            's4_start_date': seg['start_date'],
            's4_end_date': seg['end_date'],
            'base_date': seg['end_date'] if mode == 'after_end' else seg['start_date'],
            'base_price': base_price,
            'mode': mode,
        }
        for h in horizons:
            fut_idx = base_idx + h
            if fut_idx < len(df):
                ret = (close[fut_idx] - base_price) / base_price * 100
                rec[f'ret_{h}d'] = ret
            else:
                rec[f'ret_{h}d'] = np.nan
        results.append(rec)
    return results


def print_stats(df: pd.DataFrame, label: str):
    print(f"\n========== {label} ==========")
    for h in (5, 10, 20, 60):
        col = f'ret_{h}d'
        valid = df[col].dropna()
        if len(valid) == 0:
            continue
        print(f"\n--- {h} days ---")
        print(f"  samples : {len(valid)}")
        print(f"  mean    : {valid.mean():.2f}%")
        print(f"  median  : {valid.median():.2f}%")
        print(f"  win rate: {(valid > 0).mean()*100:.1f}%")
        print(f"  max     : {valid.max():.2f}%")
        print(f"  min     : {valid.min():.2f}%")
        print(f"  std     : {valid.std():.2f}%")

    # 按年汇总 (20天)
    df['year'] = pd.to_datetime(df['base_date']).dt.year
    print(f"\n--- Annual summary (20d mean return) ---")
    for yr, grp in sorted(df.groupby('year')):
        valid = grp['ret_20d'].dropna()
        if len(valid):
            print(f"  {yr}: n={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")


# ---------------------------
# 主流程
# ---------------------------
def main():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    print(f"Found {len(files)} stocks. Processing...")

    records_end = []
    records_start = []
    processed = 0

    for fname in files:
        path = os.path.join(DATA_DIR, fname)
        stock_code = fname.replace('.csv', '')
        try:
            df = pd.read_csv(path, encoding='utf-8', dtype=str, low_memory=False)
            if len(df) < X * 10 + 60:
                continue

            df.columns = [f'col_{i}' for i in range(len(df.columns))]
            df = calc_indicators(df)
            segs = extract_s4_segments(df, stock_code)
            if not segs:
                continue

            records_end.extend(calc_returns(df, segs, mode='after_end'))
            records_start.extend(calc_returns(df, segs, mode='after_start'))
            processed += 1
            if processed % 500 == 0:
                print(f"  processed {processed} stocks...")
        except Exception:
            pass

    print(f"Done. Valid stocks: {processed}")
    print(f"S4 segments total: {len(records_end)}")

    if not records_end:
        print("No S4 events found.")
        return

    df_end = pd.DataFrame(records_end)
    df_start = pd.DataFrame(records_start)

    df_end.to_csv('s4_after_end.csv', index=False, encoding='utf-8-sig')
    df_start.to_csv('s4_after_start.csv', index=False, encoding='utf-8-sig')

    print_stats(df_end, "Trend AFTER S4 ENDS (base = end-day close)")
    print_stats(df_start, "Trend AFTER S4 STARTS (base = start-day close)")


if __name__ == '__main__':
    main()
