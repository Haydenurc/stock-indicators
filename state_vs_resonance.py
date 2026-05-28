"""
对比：状态选择 vs 大盘过滤 vs 组合效果
基于已生成的 zws_factors_daily.csv 做分组统计与 IC 分析
"""
import pandas as pd
import numpy as np

FACTOR_PATH = r'D:\KimiCode\因子库\zws_factors_daily.csv'

def main():
    print("Loading factor data...")
    df = pd.read_csv(FACTOR_PATH, low_memory=False)
    df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
    print(f"Loaded: {len(df)} rows, {df['code'].nunique()} stocks, {df['date'].nunique()} dates")

    # -------------------------------------------------
    # 1. 纯状态选择：各状态 future_ret_5d 表现
    # -------------------------------------------------
    print("\n" + "="*60)
    print("【1】纯状态选择：各 ZWS_State 的 future_ret_5d")
    print("="*60)
    state_names = {1:"S1深跌下行", 2:"S2深跌反弹", 3:"S3过渡下行",
                   4:"S4过渡上行", 5:"S5高位下行", 6:"S6高位上行"}
    for st in sorted(df['ZWS_State'].dropna().unique()):
        sub = df[df['ZWS_State'] == st]
        ret = sub['future_ret_5d'].dropna()
        print(f"  {int(st)} {state_names.get(int(st),''):<10}: n={len(ret):>8}, mean={ret.mean()*100:>6.3f}%, win={(ret>0).mean()*100:>5.1f}%, std={ret.std()*100:>5.2f}%")

    # -------------------------------------------------
    # 2. 纯大盘过滤：Resonance=0/1 整体表现
    # -------------------------------------------------
    print("\n" + "="*60)
    print("【2】纯大盘过滤：ZWS_Resonance 对全部样本的区分度")
    print("="*60)
    for r in [0, 1]:
        sub = df[df['ZWS_Resonance'] == r]
        ret = sub['future_ret_5d'].dropna()
        print(f"  Resonance={r}: n={len(ret):>8}, mean={ret.mean()*100:>6.3f}%, win={(ret>0).mean()*100:>5.1f}%")

    # -------------------------------------------------
    # 3. 状态 × 共振 交叉表
    # -------------------------------------------------
    print("\n" + "="*60)
    print("【3】状态 × 共振 交叉：future_ret_5d 均值")
    print("="*60)
    cross = df.groupby(['ZWS_State', 'ZWS_Resonance'])['future_ret_5d'].agg(['count','mean']).unstack()
    print(cross['mean'] * 100)

    # -------------------------------------------------
    # 4. 策略模拟：每日等权买入满足条件的股票，持有5日
    # -------------------------------------------------
    print("\n" + "="*60)
    print("【4】策略模拟：每日等权买入，持有5日")
    print("="*60)

    strategies = {
        "ALL_ALL":         (df, "全市场全部股票"),
        "ALL_RESONANCE1":  (df[df['ZWS_Resonance']==1], "全市场 + 共振=1"),
        "S2_ALL":          (df[df['ZWS_State']==2], "仅 S2 状态"),
        "S2_RESONANCE1":   (df[(df['ZWS_State']==2) & (df['ZWS_Resonance']==1)], "S2 + 共振=1"),
        "S4_ALL":          (df[df['ZWS_State']==4], "仅 S4 状态"),
        "S4_RESONANCE1":   (df[(df['ZWS_State']==4) & (df['ZWS_Resonance']==1)], "S4 + 共振=1"),
        "S6_ALL":          (df[df['ZWS_State']==6], "仅 S6 状态"),
        "S6_RESONANCE1":   (df[(df['ZWS_State']==6) & (df['ZWS_Resonance']==1)], "S6 + 共振=1"),
        "S2S4S6_ALL":      (df[df['ZWS_State'].isin([2,4,6])], "S2/S4/S6 做多状态"),
        "S2S4S6_RESONANCE1": (df[(df['ZWS_State'].isin([2,4,6])) & (df['ZWS_Resonance']==1)], "S2/S4/S6 + 共振=1"),
        "ToS2_ALL":        (df[df['ZWS_ToS2']==1], "仅 ZWS_ToS2 拐点"),
        "ToS2_RESONANCE1": (df[(df['ZWS_ToS2']==1) & (df['ZWS_Resonance']==1)], "ToS2 + 共振=1"),
        "ToS4_ALL":        (df[df['ZWS_ToS4']==1], "仅 ZWS_ToS4 拐点"),
        "ToS4_RESONANCE1": (df[(df['ZWS_ToS4']==1) & (df['ZWS_Resonance']==1)], "ToS4 + 共振=1"),
    }

    for name, (sub, desc) in strategies.items():
        if len(sub) == 0:
            continue
        # 按日等权平均收益
        daily = sub.groupby('date')['future_ret_5d'].mean().dropna()
        if len(daily) == 0:
            continue
        cum_ret = (1 + daily).cumprod().iloc[-1] - 1
        ann_ret = (1 + daily.mean()) ** 252 - 1
        sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
        max_dd = ((1+daily).cumprod() / (1+daily).cumprod().cummax() - 1).min()
        win_rate = (daily > 0).mean()
        print(f"\n  {desc}")
        print(f"    样本={len(sub)}, 交易日={len(daily)}")
        print(f"    累计收益={cum_ret*100:.2f}%, 年化={ann_ret*100:.2f}%, 夏普={sharpe:.2f}")
        print(f"    胜率={win_rate*100:.1f}%, 最大回撤={max_dd*100:.2f}%")

    # -------------------------------------------------
    # 5. IC 分析（信息系数）
    # -------------------------------------------------
    print("\n" + "="*60)
    print("【5】IC 分析（日频 Rank IC）")
    print("="*60)

    def calc_ic(group):
        # Rank IC：因子排名与未来收益排名的相关系数
        if len(group) < 10:
            return np.nan
        return group[['ZWS_State', 'ZWS_Dist', 'ZWS_Slope', 'future_ret_5d']].corr(method='spearman')['future_ret_5d']

    ic = df.groupby('date').apply(calc_ic)
    print("\n  ZWS_State Rank IC:")
    print(f"    mean={ic['ZWS_State'].mean():.4f}, std={ic['ZWS_State'].std():.4f}, IR={ic['ZWS_State'].mean()/ic['ZWS_State'].std():.4f}")
    print(f"    >0 比例={(ic['ZWS_State']>0).mean()*100:.1f}%")

    print("\n  ZWS_Dist Rank IC:")
    print(f"    mean={ic['ZWS_Dist'].mean():.4f}, std={ic['ZWS_Dist'].std():.4f}, IR={ic['ZWS_Dist'].mean()/ic['ZWS_Dist'].std():.4f}")
    print(f"    >0 比例={(ic['ZWS_Dist']>0).mean()*100:.1f}%")

    print("\n  ZWS_Slope Rank IC:")
    print(f"    mean={ic['ZWS_Slope'].mean():.4f}, std={ic['ZWS_Slope'].std():.4f}, IR={ic['ZWS_Slope'].mean()/ic['ZWS_Slope'].std():.4f}")
    print(f"    >0 比例={(ic['ZWS_Slope']>0).mean()*100:.1f}%")

    # -------------------------------------------------
    # 6. 分层测试（按 ZWS_Dist 五分组）
    # -------------------------------------------------
    print("\n" + "="*60)
    print("【6】ZWS_Dist 分层测试（每日五分组，等权）")
    print("="*60)
    df['dist_quintile'] = df.groupby('date')['ZWS_Dist'].transform(lambda x: pd.qcut(x.rank(method='first'), 5, labels=[1,2,3,4,5], duplicates='drop'))
    for q in [1, 2, 3, 4, 5]:
        sub = df[df['dist_quintile'] == q]
        daily = sub.groupby('date')['future_ret_5d'].mean().dropna()
        if len(daily) > 0:
            ann = (1 + daily.mean()) ** 252 - 1
            print(f"  Q{q} (ZWS_Dist 从最低到最高): 年化={ann*100:.2f}%, 日均={(daily.mean())*100:.3f}%")


if __name__ == '__main__':
    main()
