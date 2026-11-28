import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from backtest_us import (
    DATA_DIR, UNIVERSE_CSV, OUTPUT_DIR,
    BT_START, BT_END, FEE_ONE_WAY,
    load_benchmark, compute_indicators_and_signals
)

INITIAL_CAPITAL = 100_000.0
MAX_POSITIONS = 10
POSITION_WEIGHT = 0.10

def run_single_config(stock_dict, trading_days, bench_name, stop_loss_pct, rank_by):
    cash = INITIAL_CAPITAL
    positions = {}
    pending_exits = {}
    pending_entries = []
    equity_records = []
    trade_logs = []

    for curr_date in trading_days:
        # 1. 開盤出場
        for sym in list(pending_exits.keys()):
            if sym in positions and curr_date in stock_dict[sym].index:
                row = stock_dict[sym].loc[curr_date]
                exit_price = float(row["open"])
                pos = positions.pop(sym)
                proceeds = pos["shares"] * exit_price * (1.0 - FEE_ONE_WAY)
                cash += proceeds
                net_ret = (proceeds - pos["cost_basis"]) / pos["cost_basis"]
                trade_logs.append({"net_ret": net_ret, "exit_reason": pending_exits[sym]})
        pending_exits.clear()

        # 2. 開盤進場
        pre_open_pos_val = sum(
            pos["shares"] * (float(stock_dict[sym].loc[curr_date]["open"]) if curr_date in stock_dict[sym].index else pos["last_close"])
            for sym, pos in positions.items()
        )
        target_alloc = (cash + pre_open_pos_val) * POSITION_WEIGHT

        pending_entries.sort(key=lambda x: x["score"], reverse=True)
        for cand in pending_entries:
            if len(positions) >= MAX_POSITIONS:
                break
            sym = cand["symbol"]
            if sym in positions or curr_date not in stock_dict[sym].index:
                continue
            entry_price = float(stock_dict[sym].loc[curr_date]["open"])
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
                "cost_basis": cost_basis,
                "last_close": entry_price
            }
        pending_entries.clear()

        # 3. 收盤結算與明日訊號掃描
        eod_pos_val = 0.0
        for sym, pos in list(positions.items()):
            if curr_date in stock_dict[sym].index:
                row = stock_dict[sym].loc[curr_date]
                close_px = float(row["close"])
                pos["last_close"] = close_px
                eod_pos_val += pos["shares"] * close_px
                if close_px <= pos["entry_price"] * (1.0 + stop_loss_pct):
                    pending_exits[sym] = f"Stop{int(abs(stop_loss_pct)*100)}"
                elif bool(row["exit_ma20_3d"]):
                    pending_exits[sym] = "3D_Below_20MA"
            else:
                eod_pos_val += pos["shares"] * pos["last_close"]

        equity_records.append({"date": curr_date, "equity": cash + eod_pos_val})

        for sym, df in stock_dict.items():
            if sym in positions or curr_date not in df.index:
                continue
            row = df.loc[curr_date]
            if bool(row["entry_signal"]):
                score = float(row[rank_by]) if pd.notna(row[rank_by]) else -999.0
                pending_entries.append({"symbol": sym, "score": score})

    eq_df = pd.DataFrame(equity_records)
    tr_df = pd.DataFrame(trade_logs)
    eq_df["cum_max"] = eq_df["equity"].cummax()
    eq_df["drawdown"] = (eq_df["equity"] - eq_df["cum_max"]) / eq_df["cum_max"]

    total_ret = (eq_df["equity"].iloc[-1] / INITIAL_CAPITAL - 1.0) * 100
    years = (eq_df["date"].iloc[-1] - eq_df["date"].iloc[0]).days / 365.25
    cagr = ((eq_df["equity"].iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100
    mdd = abs(eq_df["drawdown"].min()) * 100
    calmar = cagr / mdd if mdd > 0 else 0.0
    win_rate = (tr_df["net_ret"] > 0).mean() * 100 if not tr_df.empty else 0.0

    return {
        "Benchmark": bench_name,
        "StopLoss": f"{int(stop_loss_pct*100)}%",
        "RankBy": "DollarVol_5D" if rank_by == "avg_dv_5d" else "RS_Mom_20D",
        "TotalRet(%)": round(total_ret, 2),
        "CAGR(%)": round(cagr, 2),
        "MDD(%)": round(-mdd, 2),
        "Calmar": round(calmar, 2),
        "Trades": len(tr_df),
        "WinRate(%)": round(win_rate, 2)
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    results = []

    for bench in ["SPY", "QQQ"]:
        bench_df = load_benchmark(bench)
        stock_dict = {}
        all_dates = set()
        for symbol in universe["symbol"]:
            p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
            if not os.path.exists(p_path):
                continue
            df = pd.read_parquet(p_path)
            df = compute_indicators_and_signals(df, bench_df)
            df["rs_mom_20d"] = df["close"].pct_change(20)
            df = df[(df["date"] >= pd.Timestamp(BT_START)) & (df["date"] <= pd.Timestamp(BT_END))].copy()
            if not df.empty:
                df = df.set_index("date")
                stock_dict[symbol] = df
                all_dates.update(df.index.tolist())
        trading_days = sorted(list(all_dates))

        for sl in [-0.08, -0.10, -0.12]:
            for rk in ["avg_dv_5d", "rs_mom_20d"]:
                res = run_single_config(stock_dict, trading_days, bench, sl, rk)
                results.append(res)

    res_df = pd.DataFrame(results).sort_values("Calmar", ascending=False).reset_index(drop=True)
    res_df.to_csv(os.path.join(OUTPUT_DIR, "param_sweep_summary.csv"), index=False, encoding="utf-8-sig")
    print("=" * 85)
    print("美股 Filter_C 參數敏感度矩陣掃描排行 (依 Calmar Ratio 排序)")
    print("=" * 85)
    print(res_df.to_string(index=False))
    print("=" * 85)

if __name__ == "__main__":
    main()
