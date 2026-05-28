"""
ZWS 市场状态翻译器 (Market State Translator)
基于通达信 ZWS 指标体系，将股价行为翻译为六状态交易许可信号。
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# 常量：状态定义与交易建议
# ---------------------------------------------------------------------------
STATE_DEFINITIONS = {
    1: {"name": "S1_深跌下行", "zone": -1, "trend": -1,
        "desc": "价格低于S4线且短期斜率向下", "action": "STOP"},
    2: {"name": "S2_深跌反弹", "zone": -1, "trend": 1,
        "desc": "价格低于S4线但短期斜率转正", "action": "ENTER_LIGHT"},
    3: {"name": "S3_过渡下行", "zone": 0, "trend": -1,
        "desc": "价格处于S4线与maab之间且斜率向下", "action": "STOP"},
    4: {"name": "S4_过渡上行", "zone": 0, "trend": 1,
        "desc": "价格处于S4线与maab之间且斜率向上", "action": "ENTER_FULL"},
    5: {"name": "S5_高位下行", "zone": 1, "trend": -1,
        "desc": "价格站上maab但斜率转负", "action": "REDUCE"},
    6: {"name": "S6_高位上行", "zone": 1, "trend": 1,
        "desc": "价格站上maab且斜率向上", "action": "ENTER_FULL"},
}

ACTION_MAP = {
    "STOP": "🚫 禁止做多 / 空仓观望 / 止损离场",
    "ENTER_LIGHT": "🟡 左侧关注区：允许小仓位试多",
    "ENTER_FULL": "🟢 右侧趋势区：允许正常仓位做多或持有",
    "REDUCE": "🔴 减仓预警：禁止新开多仓，现有持仓应减仓",
}


# ---------------------------------------------------------------------------
# 核心计算
# ---------------------------------------------------------------------------
def rolling_slope(series: pd.Series, window: int):
    """滚动线性回归斜率"""
    x = np.arange(window) - (window - 1) / 2.0
    denom = np.sum(x ** 2)
    return series.rolling(window=window, min_periods=window).apply(
        lambda s: np.dot(s, x) / denom, raw=True
    )


def compute_states(df: pd.DataFrame, x: int = 20, slope_window: int = 10,
                   price_col: str = "close") -> pd.DataFrame:
    """
    对单只股票计算每日市场状态。
    
    Parameters
    ----------
    df : DataFrame
        必须包含列：date, open, high, low, close（或指定 price_col）
    x : int
        ZWS 指标参数，默认 20
    slope_window : int
        斜率计算窗口，默认 10
    price_col : str
        使用的收盘价列名
    
    Returns
    -------
    DataFrame
        原始数据 + maab / s4_line / slope / zone / trend / state / action 等列
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    c = df[price_col].astype(float)
    o = df.get('open', c).astype(float)
    h = df.get('high', c).astype(float)
    l = df.get('low', c).astype(float)

    # ZWS 核心指标
    A, B, Cc = c, c.shift(x), c.shift(x * 2)
    MINMAX = np.minimum(np.maximum(A, B), np.maximum(B, Cc))
    MAXMIN = np.maximum(np.minimum(A, B), np.minimum(B, Cc))
    b = np.maximum(MINMAX, MAXMIN)
    maab = b.rolling(window=x * 10, min_periods=x * 10).mean()
    s4_line = maab * 0.98

    # 短期斜率
    slope = rolling_slope(c, slope_window)

    # Zone
    zone = pd.Series(np.nan, index=df.index, dtype=float)
    zone[c < s4_line] = -1
    zone[(c >= s4_line) & (c < maab)] = 0
    zone[c >= maab] = 1

    # Trend
    trend = pd.Series(np.nan, index=df.index, dtype=float)
    trend[slope < 0] = -1
    trend[slope >= 0] = 1

    # State
    state = pd.Series(np.nan, index=df.index, dtype=float)
    state[(zone == -1) & (trend == -1)] = 1
    state[(zone == -1) & (trend == 1)] = 2
    state[(zone == 0) & (trend == -1)] = 3
    state[(zone == 0) & (trend == 1)] = 4
    state[(zone == 1) & (trend == -1)] = 5
    state[(zone == 1) & (trend == 1)] = 6

    # 组装结果
    df['maab'] = maab
    df['s4_line'] = s4_line
    df['slope'] = slope
    df['zone'] = zone
    df['trend'] = trend
    df['state'] = state

    # 状态转换标记
    df['state_change'] = df['state'].diff().fillna(0) != 0
    df['prev_state'] = df['state'].shift(1)

    # 映射名称与建议
    df['state_name'] = df['state'].map({k: v['name'] for k, v in STATE_DEFINITIONS.items()})
    df['action'] = df['state'].map({k: v['action'] for k, v in STATE_DEFINITIONS.items()})
    df['action_desc'] = df['action'].map(ACTION_MAP)

    return df


# ---------------------------------------------------------------------------
# 大盘共振模块
# ---------------------------------------------------------------------------
def build_market_index(data_dir: str, cache_path: str = "market_index.csv") -> pd.DataFrame:
    """
    构建全A等权指数（每日所有有数据股票的后复权收盘价中位数）。
    如果缓存文件存在，直接读取。
    """
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, parse_dates=['date'])

    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    all_dates = {}
    print(f"Building market index from {len(files)} stocks...")
    for i, fname in enumerate(files):
        try:
            df = pd.read_csv(os.path.join(data_dir, fname), encoding='utf-8',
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
            print(f"  processed {i+1}")

    dates = sorted(all_dates.keys())
    index_vals = [np.median(all_dates[d]) for d in dates]
    df_idx = pd.DataFrame({'date': dates, 'close': index_vals})
    df_idx = df_idx.sort_values('date').reset_index(drop=True)
    df_idx['ma20'] = df_idx['close'].rolling(20, min_periods=20).mean()
    df_idx['ma60'] = df_idx['close'].rolling(60, min_periods=60).mean()
    df_idx.to_csv(cache_path, index=False)
    print(f"Market index saved to {cache_path}")
    return df_idx


def add_market_filter(df_stock: pd.DataFrame, df_market: pd.DataFrame) -> pd.DataFrame:
    """
    将大盘共振条件合并到个股状态表。
    共振规则：指数 close > MA20 时，才允许 ENTER_LIGHT / ENTER_FULL。
    """
    df = df_stock.merge(df_market[['date', 'close', 'ma20']], on='date', how='left', suffixes=('', '_idx'))
    df['index_above_ma20'] = df['close_idx'] > df['ma20']

    def adjust_action(row):
        base = row['action']
        if base in ('ENTER_LIGHT', 'ENTER_FULL') and not row['index_above_ma20']:
            return 'STOP'
        return base

    df['action_resonance'] = df.apply(adjust_action, axis=1)
    df['action_resonance_desc'] = df['action_resonance'].map(ACTION_MAP)
    return df


# ---------------------------------------------------------------------------
# 批量处理
# ---------------------------------------------------------------------------
def batch_process(data_dir: str, output_dir: str = None,
                  x: int = 20, slope_window: int = 10,
                  market_df: pd.DataFrame = None) -> dict:
    """
    批量处理目录下所有股票，返回 {stock_code: DataFrame}。
    如果提供 market_df，会自动叠加大盘共振过滤。
    """
    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    results = {}
    print(f"Batch processing {len(files)} stocks...")
    for i, fname in enumerate(files):
        stock = fname.replace('.csv', '')
        try:
            df = pd.read_csv(os.path.join(data_dir, fname), encoding='utf-8', dtype=str, low_memory=False)
            df.columns = [f'col_{j}' for j in range(len(df.columns))]
            df['date'] = pd.to_datetime(df.iloc[:, 0])
            # 标准列映射
            df['open'] = df['col_1'].astype(float)
            df['high'] = df['col_2'].astype(float)
            df['low'] = df['col_3'].astype(float)
            df['close'] = df['col_15'].astype(float) if len(df.columns) >= 16 else df['col_4'].astype(float)

            df = compute_states(df[['date', 'open', 'high', 'low', 'close']], x=x, slope_window=slope_window)
            if market_df is not None:
                df = add_market_filter(df, market_df)

            results[stock] = df
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                df.to_csv(os.path.join(output_dir, f"{stock}_state.csv"), index=False, encoding='utf-8-sig')
        except Exception as e:
            pass
        if (i + 1) % 500 == 0:
            print(f"  done {i+1}")
    print(f"Finished. Valid stocks: {len(results)}")
    return results


# ---------------------------------------------------------------------------
# 辅助：状态转换信号提取
# ---------------------------------------------------------------------------
def extract_transitions(df: pd.DataFrame, stock_code: str = None) -> pd.DataFrame:
    """提取股票的状态转换序列"""
    changes = df[df['state_change']].copy()
    changes['from_state'] = changes['prev_state']
    changes['to_state'] = changes['state']
    changes['from_name'] = changes['from_state'].map({k: v['name'] for k, v in STATE_DEFINITIONS.items()})
    changes['to_name'] = changes['to_state'].map({k: v['name'] for k, v in STATE_DEFINITIONS.items()})
    if stock_code:
        changes['stock'] = stock_code
    return changes[['date', 'stock', 'from_state', 'to_state', 'from_name', 'to_name', 'close']]


# ---------------------------------------------------------------------------
# 示例入口
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # 示例 1：单只股票
    DATA_DIR = r'D:\KimiCode\QMT-data-download\data_cleaned\全A股'
    sample_file = os.path.join(DATA_DIR, '000001.csv')
    df_raw = pd.read_csv(sample_file, encoding='utf-8', dtype=str, low_memory=False)
    df_raw.columns = [f'col_{j}' for j in range(len(df_raw.columns))]
    df_raw['date'] = pd.to_datetime(df_raw.iloc[:, 0])
    df_raw['open'] = df_raw['col_1'].astype(float)
    df_raw['high'] = df_raw['col_2'].astype(float)
    df_raw['low'] = df_raw['col_3'].astype(float)
    df_raw['close'] = df_raw['col_15'].astype(float)

    df_state = compute_states(df_raw[['date', 'open', 'high', 'low', 'close']])

    # 叠加大盘共振
    market = build_market_index(DATA_DIR)
    df_state = add_market_filter(df_state, market)

    # 只看最近 20 天
    print(df_state[['date', 'close', 'maab', 's4_line', 'slope',
                    'state_name', 'action', 'action_resonance']].tail(20).to_string(index=False))

    # 保存
    df_state.to_csv('demo_state.csv', index=False, encoding='utf-8-sig')
    print("\nDemo output saved: demo_state.csv")
