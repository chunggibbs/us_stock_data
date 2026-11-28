import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from backtest_us import (
    DATA_DIR, UNIVERSE_CSV, OUTPUT_DIR,
    load_benchmark, compute_indicators_and_signals
)

STOP_LOSS_PCT = -0.08
TOP_VOL_COUNT = 60

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    spy_df = load_benchmark("SPY")
    
    # 直接從 SPY 原始 Parquet 計算收盤價與 60MA，避免欄位命名差異
    spy_raw = pd.read_parquet(os.path.join(DATA_DIR, "SPY.parquet")).sort_values("date").reset_index(drop=True)
    spy_raw["ma60"] = spy_raw["close"].rolling(60).mean()
    latest_spy = spy_raw.iloc[-1]
    latest_date_str = pd.Timestamp(latest_spy["date"]).strftime("%Y-%m-%d")
    spy_close = float(latest_spy["close"])
    spy_ma60 = float(latest_spy["ma60"])
    spy_bullish = spy_close > spy_ma60

    records = []
    vol_map = {}

    # 第一階段：讀取全池最新指標與 60 日年化波動率
    for symbol in universe["symbol"]:
        p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
        if not os.path.exists(p_path):
            continue
        df = pd.read_parquet(p_path)
        if len(df) < 65:
            continue

        df = compute_indicators_and_signals(df, spy_df)
        df["rs_mom_20d"] = df["close"].pct_change(20)
        s_ret = df["close"].pct_change()
        df["vol_60d"] = s_ret.rolling(60).std() * np.sqrt(252)

        last_row = df.iloc[-1]
        if pd.notna(last_row["vol_60d"]):
            vol_map[symbol] = float(last_row["vol_60d"])

        records.append({
            "symbol": symbol,
            "date": pd.Timestamp(last_row["date"]).strftime("%Y-%m-%d"),
            "close": float(last_row["close"]),
            "ma20": float(last_row["ma20"]) if pd.notna(last_row["ma20"]) else np.nan,
            "vol_60d": float(last_row["vol_60d"]) if pd.notna(last_row["vol_60d"]) else np.nan,
            "rs_mom_20d": float(last_row["rs_mom_20d"]) if pd.notna(last_row["rs_mom_20d"]) else -999.0,
            "entry_signal": bool(last_row["entry_signal"]),
            "exit_ma20_3d": bool(last_row["exit_ma20_3d"])
        })

    # 第二階段：篩出 60 日波動率排名前 60 名（Pure_Top60_Vol）
    sorted_vols = sorted(vol_map.items(), key=lambda x: x[1], reverse=True)
    top60_symbols = {sym for sym, _ in sorted_vols[:TOP_VOL_COUNT]}
    vol_rank_lookup = {sym: idx + 1 for idx, (sym, _) in enumerate(sorted_vols)}

    buy_signals = []
    exit_alerts = []

    for r in records:
        sym = r["symbol"]
        in_top60 = sym in top60_symbols

        if r["exit_ma20_3d"]:
            exit_alerts.append({
                "Date": r["date"],
                "Symbol": sym,
                "Close": round(r["close"], 2),
                "MA20": round(r["ma20"], 2),
                "Action": "SELL_NEXT_OPEN (連3日跌破20MA)"
            })

        if in_top60 and r["entry_signal"]:
            buy_signals.append({
                "Date": r["date"],
                "Symbol": sym,
                "VolRank_60D": vol_rank_lookup.get(sym, 999),
                "AnnualVol(%)": round(r["vol_60d"] * 100, 1),
                "RS_Mom_20D(%)": round(r["rs_mom_20d"] * 100, 2),
                "LastClose": round(r["close"], 2),
                "Est_Stop8_Price": round(r["close"] * (1.0 + STOP_LOSS_PCT), 2),
                "TargetWeight": "10.0%"
            })

    buy_df = pd.DataFrame(buy_signals)
    if not buy_df.empty:
        buy_df = buy_df.sort_values("RS_Mom_20D(%)", ascending=False).reset_index(drop=True)
        buy_df.insert(0, "PriorityRank", buy_df.index + 1)

    exit_df = pd.DataFrame(exit_alerts)

    buy_csv_path = os.path.join(OUTPUT_DIR, "today_signals.csv")
    exit_csv_path = os.path.join(OUTPUT_DIR, "today_exits_20ma.csv")
    buy_df.to_csv(buy_csv_path, index=False, encoding="utf-8-sig")
    exit_df.to_csv(exit_csv_path, index=False, encoding="utf-8-sig")

    print("=" * 85)
    print(f"美股 Filter_C_Stop8_Pure60_US 每日實戰訊號掃描 ({latest_date_str})")
    print(f"大盤環境濾網 SPY ({round(spy_close, 2)} vs 60MA {round(spy_ma60, 2)}): {'[多頭開啟 ON]' if spy_bullish else '[空頭關閉 OFF - 禁止開新倉]'}")
    print("=" * 85)
    if buy_df.empty:
        print("今日無符合 Pure_Top60_Vol 突破買進訊號之標的。")
    else:
        print("【今日買進訊號排行（依 RS_Mom_20D 由高至低，次日開盤進場）】")
        print(buy_df.to_string(index=False))
    print("-" * 85)
    print(f"【全池觸發 連3日跌破20MA 警示檔數】：{len(exit_df)} 檔（明細已存至 output/today_exits_20ma.csv）")
    print("=" * 85)

if __name__ == "__main__":
    main()
