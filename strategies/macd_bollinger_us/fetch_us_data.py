import os
import time
import pandas as pd
import yfinance as yf

EXCEL_PATH = "usstocklist.xlsx"
UNIVERSE_CSV = "config/us_universe.csv"
DATA_DIR = "stock_data"
START_DATE = "2019-09-01"
END_DATE = None  # 自動抓到最新交易日


def prepare_universe():
    os.makedirs("config", exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    
    df = pd.read_excel(EXCEL_PATH, sheet_name="工作表1")
    valid = df[df["交易所代碼"].notna()].copy()
    valid["symbol"] = valid["交易所代碼"].astype(str).str.strip()
    valid["yf_symbol"] = valid["symbol"].str.replace(".", "-", regex=False)
    valid = valid[["股票代號", "symbol", "yf_symbol", "英文名稱", "中文名稱"]].drop_duplicates(subset=["symbol"])
    valid.to_csv(UNIVERSE_CSV, index=False, encoding="utf-8-sig")
    print(f"[INFO] 已清洗並輸出 {len(valid)} 檔美股清單至 {UNIVERSE_CSV}")
    return valid


def download_one(symbol: str, yf_symbol: str):
    out_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
    try:
        df = yf.download(yf_symbol, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
        if df is None or df.empty:
            print(f"[WARN] {symbol} ({yf_symbol}) 無資料")
            return False
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df[["date", "open", "high", "low", "close", "volume"]].dropna()
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        
        df.to_parquet(out_path, index=False)
        return True
    except Exception as e:
        print(f"[ERROR] {symbol} 下載失敗: {e}")
        return False


def main():
    universe = prepare_universe()
    for bench in ["SPY", "QQQ"]:
        ok = download_one(bench, bench)
        print(f"[BENCH] {bench}: {'OK' if ok else 'FAIL'}")
        
    success_cnt = 0
    for idx, row in universe.iterrows():
        ok = download_one(row["symbol"], row["yf_symbol"])
        if ok:
            success_cnt += 1
        if (idx + 1) % 20 == 0:
            print(f"進度: {idx + 1}/{len(universe)} (成功 {success_cnt})")
        time.sleep(0.15)
        
    print(f"[DONE] 全部完成！成功下載 {success_cnt}/{len(universe)} 檔美股 Parquet。")


if __name__ == "__main__":
    main()
