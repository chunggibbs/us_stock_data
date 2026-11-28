import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from backtest_us import (
    DATA_DIR, UNIVERSE_CSV, OUTPUT_DIR,
    BT_START, BT_END, BENCHMARK, STOP_LOSS_PCT, FEE_ONE_WAY,
    load_benchmark, compute_indicators_and_signals
)

INITIAL_CAPITAL = 100_000.0
MAX_POSITIONS = 10
POSITION_WEIGHT = 0.10

def run_portfolio_simulation():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    bench_df = load_benchmark(BENCHMARK)
    
    stock_data = {}
    all_dates = set()
    for symbol in universe["symbol"]:
        p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
        if not os.path.exists(p_path):
            continue
        df = pd.read_parquet(p_path)
        df = compute_indicators_and_signals(df, bench_df)
        df = df[(df["date"] >= pd.Timestamp(BT_START)) & (df["date"] <= pd.Timestamp(BT_END))].copy()
        if not df.empty:
            df = df.set_index("date")
            stock_data[symbol] = df
            all_dates.update(df.index.tolist())
            
    trading_days = sorted(list(all_dates))
    print(f"[INFO] 載入 {len(stock_data)} 檔美股，回測交易日共 {len(trading_days)} 天")
    
    cash = INITIAL_CAPITAL
    positions = {}
    pending_exits = {}
    pending_entries = []
    
    equity_records = []
    trade_logs = []
    
    for curr_date in trading_days:
        for sym in list(pending_exits.keys()):
            if sym in positions and curr_date in stock_data[sym].index:
                row = stock_data[sym].loc[curr_date]
                exit_price = float(row["open"])
                pos = positions.pop(sym)
                
                proceeds = pos["shares"] * exit_price * (1.0 - FEE_ONE_WAY)
                cash += proceeds
                net_ret = (proceeds - pos["cost_basis"]) / pos["cost_basis"]
                
                trade_logs.append({
                    "symbol": sym,
                    "entry_date": pos["entry_date"],
                    "exit_date": curr_date,
                    "entry_price": round(pos["entry_price"], 4),
                    "exit_price": round(exit_price, 4),
                    "shares": round(pos["shares"], 4),
                    "pnl_usd": round(proceeds - pos["cost_basis"], 2),
                    "net_ret": net_ret,
                    "exit_reason": pending_exits[sym]
                })
        pending_exits.clear()
        
        pre_open_pos_val = 0.0
        for sym, pos in positions.items():
            px = float(stock_data[sym].loc[curr_date]["open"]) if curr_date in stock_data[sym].index else pos["last_close"]
            pre_open_pos_val += pos["shares"] * px
        pre_open_equity = cash + pre_open_pos_val
        target_alloc = pre_open_equity * POSITION_WEIGHT
        
        pending_entries.sort(key=lambda x: x["avg_dv_5d"], reverse=True)
        for cand in pending_entries:
            if len(positions) >= MAX_POSITIONS:
                break
            sym = cand["symbol"]
            if sym in positions or curr_date not in stock_data[sym].index:
                continue
            
            entry_price = float(stock_data[sym].loc[curr_date]["open"])
            if entry_price <= 0:
                continue
                
            alloc_budget = min(target_alloc, cash)
            if alloc_budget < 100.0:
                continue
                
            shares = alloc_budget / (entry_price * (1.0 + FEE_ONE_WAY))
            cost_basis = shares * entry_price * (1.0 + FEE_ONE_WAY)
            cash -= cost_basis
            
            positions[sym] = {
                "shares": shares,
                "entry_price": entry_price,
                "entry_date": curr_date,
                "cost_basis": cost_basis,
                "last_close": entry_price
            }
        pending_entries.clear()
        
        eod_pos_val = 0.0
        for sym, pos in list(positions.items()):
            if curr_date in stock_data[sym].index:
                row = stock_data[sym].loc[curr_date]
                close_px = float(row["close"])
                pos["last_close"] = close_px
                eod_pos_val += pos["shares"] * close_px
                
                if close_px <= pos["entry_price"] * (1.0 + STOP_LOSS_PCT):
                    pending_exits[sym] = f"Stop{int(abs(STOP_LOSS_PCT)*100)}"
                elif bool(row["exit_ma20_3d"]):
                    pending_exits[sym] = "3D_Below_20MA"
            else:
                eod_pos_val += pos["shares"] * pos["last_close"]
                
        total_equity = cash + eod_pos_val
        equity_records.append({
            "date": curr_date,
            "equity": total_equity,
            "cash": cash,
            "pos_val": eod_pos_val,
            "num_positions": len(positions)
        })
        
        for sym, df in stock_data.items():
            if sym in positions:
                continue
            if curr_date in df.index:
                row = df.loc[curr_date]
                if bool(row["entry_signal"]):
                    pending_entries.append({
                        "symbol": sym,
                        "avg_dv_5d": float(row["avg_dv_5d"]) if pd.notna(row["avg_dv_5d"]) else 0.0
                    })
                    
    eq_df = pd.DataFrame(equity_records)
    tr_df = pd.DataFrame(trade_logs)
    
    eq_df["cum_max"] = eq_df["equity"].cummax()
    eq_df["drawdown"] = (eq_df["equity"] - eq_df["cum_max"]) / eq_df["cum_max"]
    
    total_ret = (eq_df["equity"].iloc[-1] / INITIAL_CAPITAL - 1.0) * 100
    years = (eq_df["date"].iloc[-1] - eq_df["date"].iloc[0]).days / 365.25
    cagr = ((eq_df["equity"].iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100
    mdd = abs(eq_df["drawdown"].min()) * 100
    calmar = cagr / mdd if mdd > 0 else np.nan
    
    eq_df.to_csv(os.path.join(OUTPUT_DIR, f"portfolio_equity_{BENCHMARK}.csv"), index=False)
    tr_df.to_csv(os.path.join(OUTPUT_DIR, f"portfolio_trades_{BENCHMARK}.csv"), index=False, encoding="utf-8-sig")
    
    print("=" * 60)
    print(f"美股 Filter_C_Stop{int(abs(STOP_LOSS_PCT)*100)} 資金池模擬績效 ({BT_START} ~ {BT_END})")
    print(f"大盤基準: {BENCHMARK} | 最多持股: {MAX_POSITIONS} 檔 | 單邊成本: {FEE_ONE_WAY*100:.2f}%")
    print("-" * 60)
    print(f"期初資金         : ")
    print(f"期末淨值         : ")
    print(f"總報酬率         : {total_ret:+.2f}%")
    print(f"年化報酬 (CAGR)  : {cagr:+.2f}%")
    print(f"最大回撤 (MDD)   : -{mdd:.2f}%")
    print(f"卡瑪比率 (Calmar): {calmar:.2f}")
    print(f"資金池實際成交數 : {len(tr_df)} 筆 (勝率: {(tr_df['net_ret'] > 0).mean()*100:.2f}%)")
    print("=" * 60)

if __name__ == "__main__":
    run_portfolio_simulation()
