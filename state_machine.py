"""
把 S4/maab + 斜率体系转化为市场状态机（Market Regime Filter）
状态定义：
  Zone: 价格相对 maab 的位置
    -1: close < maab*0.98    (S4深区)
     0: maab*0.98 <= close < maab  (过渡区)
    +1: close >= maab         (maab上方)
  Trend: 10天线性回归斜率方向
    -1: slope < 0
    +1: slope >= 0
  组合成6个状态: S1~S6
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
USE_ADJUSTED = True
X = 20


def rolling_slope(series, window):
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def calc_states(df, stock_code):
    df = df.copy()
    df['date'] = pd.to_datetime(df.iloc[:, 0])
    df = df.sort_values('date').reset_index(drop=True)
    if len(df) < X * 10 + 30:
        return None
    if USE_ADJUSTED and len(df.columns) >= 16:
        c = df.iloc[:, 15].astype(float)
    else:
        c = df.iloc[:, 4].astype(float)
    A, B, Cc = c, c.shift(X), c.shift(X * 2)
    MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
    MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
    b = np.maximum(MINMAX, MAXMIN)
    maab = b.rolling(window=X * 10, min_periods=X * 10).mean()
    slope10 = rolling_slope(c, 10)
    zone = pd.Series(np.nan, index=df.index)
    zone[c < maab * 0.98] = -1
    zone[(c >= maab * 0.98) & (c < maab)] = 0
    zone[c >= maab] = 1
    trend = pd.Series(np.nan, index=df.index)
    trend[slope10 < 0] = -1
    trend[slope10 >= 0] = 1
    state = pd.Series(np.nan, index=df.index)
    state[(zone == -1) & (trend == -1)] = 1
    state[(zone == -1) & (trend == 1)] = 2
    state[(zone == 0) & (trend == -1)] = 3
    state[(zone == 0) & (trend == 1)] = 4
    state[(zone == 1) & (trend == -1)] = 5
    state[(zone == 1) & (trend == 1)] = 6
    df['close'] = c
    df['maab'] = maab
    df['slope10'] = slope10
    df['state'] = state
    return df


def extract_segments(df, stock_code):
    s = df['state']
    valid = s.dropna()
    if len(valid) == 0:
        return []
    change = valid.diff().fillna(0) != 0
    groups = change.cumsum()
    segs = []
    for g_id, grp in valid.groupby(groups):
        idx_start = grp.index[0]
        idx_end = grp.index[-1]
        segs.append({
            'stock': stock_code,
            'state': int(grp.iloc[0]),
            'start_idx': idx_start,
            'end_idx': idx_end,
            'start_date': df.loc[idx_start, 'date'],
            'end_date': df.loc[idx_end, 'date'],
            'days': idx_end - idx_start + 1,
            'start_close': df.loc[idx_start, 'close'],
            'end_close': df.loc[idx_end, 'close'],
        })
    return segs


def main():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    all_segments = []
    print(f"Processing {len(files)} stocks...")
    for i, fname in enumerate(files):
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, low_memory=False)
            df.columns = [f'col_{j}' for j in range(len(df.columns))]
            df = calc_states(df, stock)
            if df is not None:
                segs = extract_segments(df, stock)
                all_segments.extend(segs)
        except Exception:
            pass
        if (i + 1) % 500 == 0:
            print(f"  done {i+1}")

    df_seg = pd.DataFrame(all_segments)
    if df_seg.empty:
        print("No segments.")
        return

    print("\n========== 各状态区间统计 ==========")
    state_names = {
        1: "S1 深跌下行 (zone=-1, trend=-1)",
        2: "S2 深跌反弹 (zone=-1, trend=+1)",
        3: "S3 过渡下行 (zone= 0, trend=-1)",
        4: "S4 过渡上行 (zone= 0, trend=+1)",
        5: "S5 高位下行 (zone=+1, trend=-1)",
        6: "S6 高位上行 (zone=+1, trend=+1)",
    }
    for st in sorted(df_seg['state'].unique()):
        sub = df_seg[df_seg['state'] == st]
        sub_ret = (sub['end_close'] - sub['start_close']) / sub['start_close'] * 100
        print(f"\n{state_names.get(int(st), 'Unknown')}:")
        print(f"  样本={len(sub)}, 平均持续={sub['days'].mean():.1f}天")
        print(f"  区间收益: mean={sub_ret.mean():.2f}%, win={(sub_ret>0).mean()*100:.1f}%")

    # 完整周期: S2起点 -> S5终点
    print("\n========== 完整周期: S2起点 -> S5终点 ==========")
    cycles = []
    for stock, grp in df_seg.groupby('stock'):
        grp = grp.sort_values('start_idx').reset_index(drop=True)
        in_cycle = False
        cycle_start = None
        for _, row in grp.iterrows():
            if not in_cycle and row['state'] == 2:
                in_cycle = True
                cycle_start = row
            elif in_cycle and row['state'] == 5:
                if cycle_start is not None:
                    cycles.append({
                        'stock': stock,
                        'start_date': cycle_start['start_date'],
                        'end_date': row['end_date'],
                        'start_close': cycle_start['start_close'],
                        'end_close': row['end_close'],
                        'days': row['end_idx'] - cycle_start['start_idx'] + 1,
                    })
                in_cycle = False
                cycle_start = None
            elif in_cycle and row['state'] == 1:
                in_cycle = False
                cycle_start = None

    if cycles:
        df_cycle = pd.DataFrame(cycles)
        df_cycle['return'] = (df_cycle['end_close'] - df_cycle['start_close']) / df_cycle['start_close'] * 100
        print(f"完整周期样本: {len(df_cycle)}")
        print(f"平均持有天数: {df_cycle['days'].mean():.1f}")
        print(f"平均收益: {df_cycle['return'].mean():.2f}%")
        print(f"胜率: {(df_cycle['return'] > 0).mean()*100:.1f}%")
        print(f"最大收益: {df_cycle['return'].max():.2f}%")
        print(f"最小收益: {df_cycle['return'].min():.2f}%")
        # 年度
        df_cycle['year'] = pd.to_datetime(df_cycle['start_date']).dt.year
        print("\n  按年统计:")
        for yr, grp in sorted(df_cycle.groupby('year')):
            print(f"    {yr}: n={len(grp)}, mean={grp['return'].mean():.2f}%, win={(grp['return']>0).mean()*100:.1f}%")
        df_cycle.to_csv('full_cycles.csv', index=False, encoding='utf-8-sig')

    # 状态转换统计
    print("\n========== 状态转换后20天收益 ==========")
    trans_records = []
    for stock, grp in df_seg.groupby('stock'):
        grp = grp.sort_values('start_idx').reset_index(drop=True)
        for i in range(len(grp) - 1):
            cur = grp.iloc[i]
            nxt = grp.iloc[i+1]
            trans_records.append({
                'stock': stock,
                'from_state': cur['state'],
                'to_state': nxt['state'],
                'date': cur['end_date'],
                'close': cur['end_close'],
            })
    trans_df = pd.DataFrame(trans_records)

    key_trans = [
        (1, 2, "S1深跌下行 -> S2深跌反弹"),
        (2, 4, "S2深跌反弹 -> S4过渡上行"),
        (2, 1, "S2深跌反弹 -> S1深跌下行 (反弹失败)"),
        (4, 6, "S4过渡上行 -> S6高位上行"),
        (4, 3, "S4过渡上行 -> S3过渡下行 (上攻失败)"),
        (6, 5, "S6高位上行 -> S5高位下行 (顶部转折)"),
        (5, 3, "S5高位下行 -> S3过渡下行"),
        (3, 1, "S3过渡下行 -> S1深跌下行"),
    ]
    for fr, to, desc in key_trans:
        sub = trans_df[(trans_df['from_state'] == fr) & (trans_df['to_state'] == to)]
        if len(sub) == 0:
            continue
        print(f"\n{desc}: n={len(sub)}")

    df_seg.to_csv('state_segments.csv', index=False, encoding='utf-8-sig')
    print("\n状态区间明细: state_segments.csv")


if __name__ == '__main__':
    main()
