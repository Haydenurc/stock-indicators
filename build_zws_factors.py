"""
ZWS 因子批量计算
输出格式兼容 D:\KimiCode\因子库 规范:
  code(int), date(int YYYYMMDD), factor_1, ..., future_ret_5d
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
OUTPUT_DIR = r'D:\KimiCode\因子库'
USE_ADJUSTED = True
X = 20
SLOPE_WINDOW = 10


def rolling_slope(series, window):
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def build_market_index():
    cache = os.path.join(os.path.dirname(__file__), 'market_index.csv')
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=['date'])
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_dates = {}
    print("Building market index...")
    for i, fname in enumerate(files):
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8',
                             dtype=str, usecols=[0, 15])
            df.columns = ['date', 'close']
            df['date'] = pd.to_datetime(df['date'])
            df['close'] = df['close'].astype(float)
            for _, row in df.iterrows():
                if pd.notna(row['close']):
                    all_dates.setdefault(row['date'], []).append(row['close'])
        except Exception:
            pass
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}")
    dates = sorted(all_dates.keys())
    vals = [np.median(all_dates[d]) for d in dates]
    df_idx = pd.DataFrame({'date': dates, 'close': vals})
    df_idx = df_idx.sort_values('date').reset_index(drop=True)
    df_idx['ma20'] = df_idx['close'].rolling(20, min_periods=20).mean()
    df_idx.to_csv(cache, index=False)
    return df_idx


def process_stock(fname, market_dict):
    stock = fname.replace('.csv', '')
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8',
                         dtype=str, low_memory=False)
        if len(df) < X * 10 + 20:
            return None
        df.columns = [f'col_{j}' for j in range(len(df.columns))]
        df['date'] = pd.to_datetime(df.iloc[:, 0])
        df = df.sort_values('date').reset_index(drop=True)

        c = df.iloc[:, 15].astype(float) if USE_ADJUSTED and len(df.columns) >= 16 else df.iloc[:, 4].astype(float)

        # ZWS 指标
        A, B, Cc = c, c.shift(X), c.shift(X * 2)
        MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
        MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
        b = np.maximum(MINMAX, MAXMIN)
        maab = b.rolling(window=X * 10, min_periods=X * 10).mean()
        s4_line = maab * 0.98
        slope = rolling_slope(c, SLOPE_WINDOW)

        # Zone / Trend / State
        zone = pd.Series(np.nan, index=df.index, dtype=float)
        zone[c < s4_line] = -1
        zone[(c >= s4_line) & (c < maab)] = 0
        zone[c >= maab] = 1

        trend = pd.Series(np.nan, index=df.index, dtype=float)
        trend[slope < 0] = -1
        trend[slope >= 0] = 1

        state = pd.Series(np.nan, index=df.index, dtype=float)
        state[(zone == -1) & (trend == -1)] = 1
        state[(zone == -1) & (trend == 1)] = 2
        state[(zone == 0) & (trend == -1)] = 3
        state[(zone == 0) & (trend == 1)] = 4
        state[(zone == 1) & (trend == -1)] = 5
        state[(zone == 1) & (trend == 1)] = 6

        # 距离因子
        dist = (c - maab) / maab

        # S4 触发与持续天数
        s4_flag = ((df.iloc[:, 3 if not USE_ADJUSTED else 14].astype(float) < maab) & (b > maab)).astype(int)
        s4_days = s4_flag * (s4_flag.groupby((s4_flag.diff() != 0).cumsum()).cumcount() + 1)

        # 状态转换标记
        state_change = (state.diff().fillna(0) != 0).astype(int)
        to_s2 = ((state == 2) & (state.shift(1) != 2)).astype(int)
        to_s4 = ((state == 4) & (state.shift(1) != 4)).astype(int)
        to_s5 = ((state == 5) & (state.shift(1) != 5)).astype(int)

        # 大盘共振
        idx_above_ma20 = df['date'].map(lambda d: market_dict.get(d.strftime('%Y-%m-%d'), {}).get('above_ma20', 0))

        # 未来 5 天收益
        future_ret_5d = c.shift(-5) / c - 1

        # 组装输出
        out = pd.DataFrame({
            'code': int(stock),
            'date': df['date'].dt.strftime('%Y%m%d').astype(int),
            'ZWS_State': state,
            'ZWS_Zone': zone,
            'ZWS_Trend': trend,
            'ZWS_Dist': dist,
            'ZWS_Slope': slope,
            'ZWS_S4Flag': s4_flag,
            'ZWS_S4Days': s4_days,
            'ZWS_StateChange': state_change,
            'ZWS_ToS2': to_s2,
            'ZWS_ToS4': to_s4,
            'ZWS_ToS5': to_s5,
            'ZWS_Resonance': idx_above_ma20,
            'future_ret_5d': future_ret_5d,
        })
        return out.dropna(subset=['ZWS_State'])
    except Exception as e:
        return None


def main():
    market = build_market_index()
    market_dict = {}
    for _, row in market.iterrows():
        d = row['date'].strftime('%Y-%m-%d')
        market_dict[d] = {
            'close': row['close'],
            'ma20': row['ma20'],
            'above_ma20': 1 if row['close'] > row['ma20'] else 0,
        }

    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    chunks = []
    print(f"Processing {len(files)} stocks...")
    for i, fname in enumerate(files):
        df = process_stock(fname, market_dict)
        if df is not None:
            chunks.append(df)
        if (i + 1) % 500 == 0:
            print(f"  done {i+1}, rows={sum(len(c) for c in chunks)}")

    if not chunks:
        print("No data generated.")
        return

    result = pd.concat(chunks, ignore_index=True)
    output_path = os.path.join(OUTPUT_DIR, 'zws_factors_daily.csv')
    result.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {output_path}")
    print(f"Total rows: {len(result)}")
    print(f"Date range: {result['date'].min()} ~ {result['date'].max()}")
    print(f"Stocks: {result['code'].nunique()}")

    # 简单统计
    print("\n=== ZWS_State 分布 ===")
    print(result['ZWS_State'].value_counts().sort_index())
    print("\n=== 各状态 future_ret_5d 均值 ===")
    print(result.groupby('ZWS_State')['future_ret_5d'].mean())
    print("\n=== ZWS_Resonance=1 vs 0 的 future_ret_5d 均值 ===")
    print(result.groupby('ZWS_Resonance')['future_ret_5d'].mean())


if __name__ == '__main__':
    main()
