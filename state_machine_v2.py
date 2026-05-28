"""
状态机 v2：更精细分析 S2 进场点的实战价值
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
    if len(df) < X * 10 + 60:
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
    df['state'] = state
    return df


def main():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    s2_entries = []  # 所有 S2 起点
    full_cycles = []  # 成功到达 S5 的
    failed_cycles = []  # 从 S2 回到 S1 的
    print(f"Processing {len(files)} stocks...")

    for i, fname in enumerate(files):
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(os.path.join(DATA_DIR, fname), encoding='utf-8', dtype=str, low_memory=False)
            df.columns = [f'col_{j}' for j in range(len(df.columns))]
            df = calc_states(df, stock)
            if df is None or df['state'].isna().all():
                continue

            # 找所有 S2 起点
            s2_mask = (df['state'] == 2) & (df['state'].shift(1) != 2)
            s2_idx = df[s2_mask].index.tolist()

            for idx in s2_idx:
                close_vals = df['close'].values
                start_price = close_vals[idx]
                if start_price == 0 or np.isnan(start_price):
                    continue

                # 查找未来状态变化
                future_states = df.loc[idx:, 'state'].values
                # 找到第一个非2的状态
                end_state = 2
                end_idx = idx
                for j in range(1, len(future_states)):
                    if future_states[j] != 2:
                        end_state = future_states[j]
                        end_idx = idx + j
                        break

                # 记录 S2 起点信息
                rec = {
                    'stock': stock,
                    'date': df.loc[idx, 'date'],
                    'start_price': start_price,
                    'end_state': end_state,
                    'hold_days': end_idx - idx,
                }
                for h in (5, 10, 20, 40, 60):
                    fut = idx + h
                    if fut < len(df):
                        rec[f'ret_{h}d'] = (close_vals[fut] - start_price) / start_price * 100
                    else:
                        rec[f'ret_{h}d'] = np.nan
                s2_entries.append(rec)

                # 区分成功/失败
                if end_state == 5:
                    rec_cycle = rec.copy()
                    rec_cycle['cycle_end_price'] = close_vals[end_idx]
                    rec_cycle['cycle_return'] = (close_vals[end_idx] - start_price) / start_price * 100
                    full_cycles.append(rec_cycle)
                elif end_state == 1:
                    rec_fail = rec.copy()
                    rec_fail['cycle_end_price'] = close_vals[end_idx]
                    rec_fail['cycle_return'] = (close_vals[end_idx] - start_price) / start_price * 100
                    failed_cycles.append(rec_fail)

        except Exception:
            pass
        if (i + 1) % 500 == 0:
            print(f"  done {i+1}")

    df_all = pd.DataFrame(s2_entries)
    df_success = pd.DataFrame(full_cycles)
    df_fail = pd.DataFrame(failed_cycles)

    print(f"\n========== S2 起点总览 ==========")
    print(f"总样本: {len(df_all)}")
    print(f"成功到 S5: {len(df_success)} ({len(df_success)/len(df_all)*100:.1f}%)")
    print(f"失败回 S1: {len(df_fail)} ({len(df_fail)/len(df_all)*100:.1f}%)")
    print(f"其他去向: {len(df_all) - len(df_success) - len(df_fail)} ({(len(df_all)-len(df_success)-len(df_fail))/len(df_all)*100:.1f}%)")

    print(f"\n========== 所有 S2 起点买入后收益 ==========")
    for h in (5, 10, 20, 40, 60):
        valid = df_all[f'ret_{h}d'].dropna()
        print(f"  {h}d: n={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")

    print(f"\n========== 成功到 S5 的 S2 收益 ==========")
    for h in (5, 10, 20, 40, 60):
        valid = df_success[f'ret_{h}d'].dropna()
        print(f"  {h}d: n={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")

    print(f"\n========== 失败回 S1 的 S2 收益 ==========")
    for h in (5, 10, 20, 40, 60):
        valid = df_fail[f'ret_{h}d'].dropna()
        print(f"  {h}d: n={len(valid)}, mean={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%")

    # 年度
    df_all['year'] = pd.to_datetime(df_all['date']).dt.year
    print(f"\n========== 按年统计 (所有S2, 20d收益) ==========")
    for yr, grp in sorted(df_all.groupby('year')):
        valid = grp['ret_20d'].dropna()
        if len(valid):
            success_rate = len(df_success[pd.to_datetime(df_success['date']).dt.year == yr]) / len(grp) * 100
            print(f"  {yr}: n={len(valid)}, 20d={valid.mean():.2f}%, win={(valid>0).mean()*100:.1f}%, 到S5比例={success_rate:.1f}%")

    df_all.to_csv('s2_all_entries.csv', index=False, encoding='utf-8-sig')
    df_success.to_csv('s2_success.csv', index=False, encoding='utf-8-sig')
    df_fail.to_csv('s2_failed.csv', index=False, encoding='utf-8-sig')
    print("\n数据已保存: s2_all_entries.csv / s2_success.csv / s2_failed.csv")


if __name__ == '__main__':
    main()
