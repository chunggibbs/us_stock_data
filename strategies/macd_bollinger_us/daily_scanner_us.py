import os
import sys
import json
from datetime import datetime, timezone, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from backtest_us import (
    DATA_DIR, UNIVERSE_CSV, OUTPUT_DIR,
    load_benchmark, compute_indicators_and_signals
)

STOP_LOSS_PCT = -0.08
TOP_VOL_COUNT = 60


def normalize_parquet_df(df: pd.DataFrame) -> pd.DataFrame:
    """確保日期欄位統一轉為 Timestamp、移除空值、按日期排序並去重。"""
    if df.empty or "date" not in df.columns:
        return df
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = (
        df.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )
    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    spy_df = load_benchmark("SPY")

    # 1. 讀取並強制整理 SPY.parquet
    spy_path = os.path.join(DATA_DIR, "SPY.parquet")
    spy_raw = normalize_parquet_df(pd.read_parquet(spy_path))
    spy_raw["ma60"] = spy_raw["close"].rolling(60).mean()

    latest_spy = spy_raw.iloc[-1]
    latest_date_str = pd.Timestamp(latest_spy["date"]).strftime("%Y-%m-%d")
    spy_close = float(latest_spy["close"])
    spy_ma60 = float(latest_spy["ma60"])
    spy_bullish = bool(spy_close > spy_ma60)
    diff_ma60_pct = ((spy_close / spy_ma60) - 1.0) * 100 if spy_ma60 > 0 else 0.0

    # 2. 逐檔掃描美股
    records = []
    vol_map = {}

    for symbol in universe["symbol"]:
        p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
        if not os.path.exists(p_path):
            continue

        df = normalize_parquet_df(pd.read_parquet(p_path))
        if len(df) < 65:
            continue

        df = compute_indicators_and_signals(df, spy_df)
        df["rs_mom_20d"] = df["close"].pct_change(20)
        s_ret = df["close"].pct_change()
        df["vol_60d"] = s_ret.rolling(60).std() * np.sqrt(252)

        last_row = df.iloc[-1]
        prev_close = float(df.iloc[-2]["close"]) if len(df) >= 2 else float(last_row["close"])
        chg_pct = ((float(last_row["close"]) / prev_close) - 1.0) * 100 if prev_close > 0 else 0.0

        if pd.notna(last_row["vol_60d"]):
            vol_map[symbol] = float(last_row["vol_60d"])

        records.append({
            "symbol": symbol,
            "date": pd.Timestamp(last_row["date"]).strftime("%Y-%m-%d"),
            "close": float(last_row["close"]),
            "change_pct": chg_pct,
            "ma20": float(last_row["ma20"]) if pd.notna(last_row["ma20"]) else np.nan,
            "vol_60d": float(last_row["vol_60d"]) if pd.notna(last_row["vol_60d"]) else np.nan,
            "rs_mom_20d": float(last_row["rs_mom_20d"]) if pd.notna(last_row["rs_mom_20d"]) else -999.0,
            "entry_signal": bool(last_row["entry_signal"]),
            "exit_ma20_3d": bool(last_row["exit_ma20_3d"])
        })

    # 3. 動態篩選波動率前 60 名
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
                "ChangePct": round(r["change_pct"], 2),
                "MA20": round(r["ma20"], 2),
                "Est_Stop8_Price": round(r["close"] * (1.0 + STOP_LOSS_PCT), 2),
                "TargetWeight": "10.0%"
            })

    buy_df = pd.DataFrame(buy_signals)
    if not buy_df.empty:
        buy_df = buy_df.sort_values("RS_Mom_20D(%)", ascending=False).reset_index(drop=True)
        buy_df.insert(0, "PriorityRank", buy_df.index + 1)

    exit_df = pd.DataFrame(exit_alerts)

    buy_df.to_csv(os.path.join(OUTPUT_DIR, "today_signals.csv"), index=False, encoding="utf-8-sig")
    exit_df.to_csv(os.path.join(OUTPUT_DIR, "today_exits_20ma.csv"), index=False, encoding="utf-8-sig")

    # 4. 輸出給 gibbs-market-watch 儀表板讀取的 JSON
    tw_tz = timezone(timedelta(hours=8))
    now_tw = datetime.now(tw_tz).strftime("%Y-%m-%d %H:%M:%S CST")
    top10_list = []
    if not buy_df.empty:
        for _, row in buy_df.head(10).iterrows():
            top10_list.append({
                "rank": int(row["PriorityRank"]),
                "symbol": row["Symbol"],
                "close": float(row["LastClose"]),
                "change_pct": float(row["ChangePct"]),
                "vol_rank_60d": int(row["VolRank_60D"]),
                "annual_vol_pct": float(row["AnnualVol(%)"]),
                "rs_mom_20d_pct": float(row["RS_Mom_20D(%)"]),
                "ma20": float(row["MA20"]),
                "ref_stop8_price": float(row["Est_Stop8_Price"])
            })

    json_payload = {
        "strategy": "Filter_C_Stop8_Pure60_US",
        "updated_at": now_tw,
        "scanned_stocks": len(records),
        "pure_pool_count": len(top60_symbols),
        "total_signals": len(buy_df),
        "total_exits_20ma": len(exit_df),
        "market": {
            "symbol": "SPY",
            "market_date": latest_date_str,
            "is_green": spy_bullish,
            "regime_light": "🟢 綠燈（允許買進）" if spy_bullish else "🔴 紅燈（停止新買進）",
            "spy_close": round(spy_close, 2),
            "ma60": round(spy_ma60, 2),
            "diff_ma60_pct": round(diff_ma60_pct, 2)
        },
        "top10": top10_list
    }
    with open(os.path.join(OUTPUT_DIR, "us_strategy_data.json"), "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    print("=" * 85)
    print(f"美股 Filter_C_Stop8_Pure60_US 每日實戰訊號掃描 ({latest_date_str})")
    print(f"大盤環境濾網 SPY ({round(spy_close, 2)} vs 60MA {round(spy_ma60, 2)}): {'[多頭開啟 ON]' if spy_bullish else '[空頭關閉 OFF - 禁止開新倉]'}")
    print("=" * 85)


if __name__ == "__main__":
    main()
