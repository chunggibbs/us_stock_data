import os
import numpy as np
import pandas as pd

DATA_DIR = "stock_data"
UNIVERSE_CSV = "config/us_universe.csv"
OUTPUT_DIR = "output"

BT_START = "2020-01-01"
BT_END = "2026-11-27"

BENCHMARK = "SPY"
MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 5_000_000
STOP_LOSS_PCT = -0.08
FEE_ONE_WAY = 0.001

def load_benchmark(bench_symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(DATA_DIR, f"{bench_symbol}.parquet"))
    df = df.sort_values("date").reset_index(drop=True)
    df["ma60"] = df["close"].rolling(60).mean()
    df["filter_c_ok"] = (df["close"].shift(1) > df["ma60"].shift(1))
    return df[["date", "close", "ma60", "filter_c_ok"]]

def compute_indicators_and_signals(df: pd.DataFrame, bench_df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    df["weighted"] = (df["high"] + df["low"] + 2 * df["close"]) / 4.0
    
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["dif"] = ema12 - ema26
    df["signal"] = df["dif"].ewm(span=9, adjust=False).mean()
    df["hist"] = df["dif"] - df["signal"]
    
    df["ma20"] = df["close"].rolling(20).mean()
    df["sd"] = df["close"].rolling(20).std(ddof=0)
    df["upper"] = df["ma20"] + 2.0 * df["sd"]
    df["lower"] = df["ma20"] - 2.0 * df["sd"]
    df["width"] = (df["upper"] - df["lower"]) / df["ma20"]
    
    df["dollar_vol"] = df["close"] * df["volume"]
    df["avg_dv_5d"] = df["dollar_vol"].rolling(5).mean()
    
    df = pd.merge(df, bench_df[["date", "filter_c_ok"]], on="date", how="left")
    df["filter_c_ok"] = df["filter_c_ok"].fillna(False)
    
    cond_trend = (df["close"] > df["ma20"]) & (df["ma20"] > df["ma20"].shift(1))
    cond_macd = (df["hist"] > 0) & (df["hist"].shift(1) <= 0)
    cond_bb = (
        (df["width"] > df["width"].shift(1)) &
        (df["upper"] > df["upper"].shift(1)) &
        (df["lower"] < df["lower"].shift(1))
    )
    cond_liq = (df["close"] >= MIN_PRICE) & (df["dollar_vol"] >= MIN_DOLLAR_VOL)
    
    df["entry_signal"] = df["filter_c_ok"] & cond_trend & cond_macd & cond_bb & cond_liq
    
    below_ma20 = (df["close"] < df["ma20"])
    df["exit_ma20_3d"] = below_ma20 & below_ma20.shift(1) & below_ma20.shift(2)
    
    return df

def simulate_single_stock_trades(symbol: str, df: pd.DataFrame) -> list:
    trades = []
    in_pos = False
    entry_date = None
    entry_price = 0.0
    pending_entry = False
    pending_exit_reason = None
    
    dates = df["date"].values
    opens = df["open"].values
    closes = df["close"].values
    signals = df["entry_signal"].values
    exit_3d = df["exit_ma20_3d"].values
    
    for i in range(len(df)):
        curr_date = pd.Timestamp(dates[i])
        if in_pos and pending_exit_reason is not None:
            exit_price = opens[i]
            gross_ret = (exit_price - entry_price) / entry_price
            net_ret = (exit_price * (1 - FEE_ONE_WAY)) / (entry_price * (1 + FEE_ONE_WAY)) - 1.0
            trades.append({
                "symbol": symbol,
                "entry_date": entry_date,
                "exit_date": curr_date,
                "entry_price": round(entry_price, 4),
                "exit_price": round(exit_price, 4),
                "hold_days": (curr_date - entry_date).days,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "exit_reason": pending_exit_reason
            })
            in_pos = False
            pending_exit_reason = None
        elif (not in_pos) and pending_entry:
            if pd.Timestamp(BT_START) <= curr_date <= pd.Timestamp(BT_END):
                in_pos = True
                entry_date = curr_date
                entry_price = opens[i]
            pending_entry = False
            
        if in_pos:
            if closes[i] <= entry_price * (1.0 + STOP_LOSS_PCT):
                pending_exit_reason = f"Stop{int(abs(STOP_LOSS_PCT)*100)}"
            elif exit_3d[i]:
                pending_exit_reason = "3D_Below_20MA"
        else:
            if signals[i] and (pd.Timestamp(BT_START) <= curr_date <= pd.Timestamp(BT_END)):
                pending_entry = True
                
    return trades

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    bench_df = load_benchmark(BENCHMARK)
    
    all_trades = []
    for symbol in universe["symbol"]:
        p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
        if not os.path.exists(p_path):
            continue
        df = pd.read_parquet(p_path)
        df = compute_indicators_and_signals(df, bench_df)
        trades = simulate_single_stock_trades(symbol, df)
        all_trades.extend(trades)
        
    trades_df = pd.DataFrame(all_trades)
    if trades_df.empty:
        print("[WARN] 回測區間內無任何觸發交易！")
        return
        
    trades_df = trades_df.sort_values("entry_date").reset_index(drop=True)
    out_csv = os.path.join(OUTPUT_DIR, f"single_trades_{BENCHMARK}_stop{int(abs(STOP_LOSS_PCT)*100)}.csv")
    trades_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    
    win_rate = (trades_df["net_ret"] > 0).mean() * 100
    avg_ret = trades_df["net_ret"].mean() * 100
    med_ret = trades_df["net_ret"].median() * 100
    avg_win = trades_df.loc[trades_df["net_ret"] > 0, "net_ret"].mean() * 100
    avg_loss = trades_df.loc[trades_df["net_ret"] <= 0, "net_ret"].mean() * 100
    profit_factor = abs(trades_df.loc[trades_df["net_ret"] > 0, "net_ret"].sum() / trades_df.loc[trades_df["net_ret"] <= 0, "net_ret"].sum())
    
    print("=" * 55)
    print(f"美股 Filter_C_Stop{int(abs(STOP_LOSS_PCT)*100)} 全市場單筆訊號統計 ({BT_START} ~ {BT_END})")
    print(f"大盤濾網基準: {BENCHMARK} | 單邊成本滑價: {FEE_ONE_WAY*100:.2f}%")
    print("-" * 55)
    print(f"總交易次數     : {len(trades_df)} 筆")
    print(f"單筆勝率       : {win_rate:.2f}%")
    print(f"平均淨報酬     : {avg_ret:.2f}% (中位數: {med_ret:.2f}%)")
    print(f"平均獲利 / 虧損: +{avg_win:.2f}% / {avg_loss:.2f}% (賺賠比: {abs(avg_win/avg_loss):.2f})")
    print(f"獲利因子 (PF)  : {profit_factor:.2f}")
    print(f"出場原因分布   :\n{trades_df['exit_reason'].value_counts().to_string()}")
    print("=" * 55)

if __name__ == "__main__":
    main()
