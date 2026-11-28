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
BENCHMARK = "SPY"
STOP_LOSS_PCT = -0.08

def prepare_stock_data(universe_df, bench_df):
    stock_dict = {}
    all_dates = set()
    for symbol in universe_df["symbol"]:
        p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
        if not os.path.exists(p_path):
            continue
        df = pd.read_parquet(p_path)
        df = compute_indicators_and_signals(df, bench_df)
        df["rs_mom_20d"] = df["close"].pct_change(20)
        df["ma50"] = df["close"].rolling(50).mean()
        df["exit_20_and_50"] = (df["close"] < df["ma20"]) & (df["close"] < df["ma50"])
        df["exit_below_50"] = (df["close"] < df["ma50"])

        df = df[(df["date"] >= pd.Timestamp(BT_START)) & (df["date"] <= pd.Timestamp(BT_END))].copy()
        if not df.empty:
            df = df.set_index("date")
            stock_dict[symbol] = df
            all_dates.update(df.index.tolist())
    return stock_dict, sorted(list(all_dates))

def run_simulation(stock_dict, trading_days, max_positions, exit_mode):
    pos_weight = 1.0 / max_positions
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

        # 2. 開盤進場（依 RS_Mom_20D 由高到低排序）
        pre_open_pos_val = sum(
            pos["shares"] * (float(stock_dict[sym].loc[curr_date]["open"]) if curr_date in stock_dict[sym].index else pos["last_close"])
            for sym, pos in positions.items()
        )
        target_alloc = (cash + pre_open_pos_val) * pos_weight

        pending_entries.sort(key=lambda x: x["score"], reverse=True)
        for cand in pending_entries:
            if len(positions) >= max_positions:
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
                "peak_close": entry_price,
                "cost_basis": cost_basis,
                "last_close": entry_price
            }
        pending_entries.clear()

        # 3. 收盤結算與出場條件判定
        eod_pos_val = 0.0
        for sym, pos in list(positions.items()):
            if curr_date in stock_dict[sym].index:
                row = stock_dict[sym].loc[curr_date]
                close_px = float(row["close"])
                pos["last_close"] = close_px
                if close_px > pos["peak_close"]:
                    pos["peak_close"] = close_px
                eod_pos_val += pos["shares"] * close_px

                # 硬停損 -8%（所有模式共同底線）
                if close_px <= pos["entry_price"] * (1.0 + STOP_LOSS_PCT):
                    pending_exits[sym] = "Stop8"
                else:
                    if exit_mode == "3D_Below_20MA":
                        if bool(row["exit_ma20_3d"]):
                            pending_exits[sym] = "3D_Below_20MA"
                    elif exit_mode == "Below_20MA_and_50MA":
                        if bool(row["exit_20_and_50"]):
                            pending_exits[sym] = "Below_20&50MA"
                    elif exit_mode == "20MA_or_Trail15":
                        if close_px <= pos["peak_close"] * 0.85:
                            pending_exits[sym] = "Trail15"
                        elif bool(row["exit_ma20_3d"]):
                            pending_exits[sym] = "3D_Below_20MA"
                    elif exit_mode == "50MA_or_Trail15":
                        if close_px <= pos["peak_close"] * 0.85:
                            pending_exits[sym] = "Trail15"
                        elif bool(row["exit_below_50"]):
                            pending_exits[sym] = "Below_50MA"
            else:
                eod_pos_val += pos["shares"] * pos["last_close"]

        equity_records.append({"date": curr_date, "equity": cash + eod_pos_val})

        for sym, df in stock_dict.items():
            if sym in positions or curr_date not in df.index:
                continue
            row = df.loc[curr_date]
            if bool(row["entry_signal"]):
                score = float(row["rs_mom_20d"]) if pd.notna(row["rs_mom_20d"]) else -999.0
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

    wins = tr_df.loc[tr_df["net_ret"] > 0, "net_ret"]
    losses = tr_df.loc[tr_df["net_ret"] <= 0, "net_ret"]
    win_rate = (len(wins) / len(tr_df) * 100) if not tr_df.empty else 0.0
    payoff = abs(wins.mean() / losses.mean()) if (len(wins) > 0 and len(losses) > 0 and losses.mean() != 0) else 0.0

    return {
        "MaxPos": max_positions,
        "ExitRule": exit_mode,
        "TotalRet(%)": round(total_ret, 2),
        "CAGR(%)": round(cagr, 2),
        "MDD(%)": round(-mdd, 2),
        "Calmar": round(calmar, 2),
        "Trades": len(tr_df),
        "WinRate(%)": round(win_rate, 2),
        "PayoffRatio": round(payoff, 2)
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    bench_df = load_benchmark(BENCHMARK)
    stock_dict, trading_days = prepare_stock_data(universe, bench_df)

    results = []
    for max_pos in [5, 6, 10]:
        for exit_mode in ["3D_Below_20MA", "Below_20MA_and_50MA", "20MA_or_Trail15", "50MA_or_Trail15"]:
            res = run_simulation(stock_dict, trading_days, max_pos, exit_mode)
            results.append(res)

    res_df = pd.DataFrame(results).sort_values("Calmar", ascending=False).reset_index(drop=True)
    res_df.to_csv(os.path.join(OUTPUT_DIR, "matrix_pos_exit_summary.csv"), index=False, encoding="utf-8-sig")
    print("=" * 95)
    print("美股 SPY + Stop8 + RS_Mom_20D【持倉集中度 × 波段出場】12 組交叉比對排行")
    print("=" * 95)
    print(res_df.to_string(index=False))
    print("=" * 95)

if __name__ == "__main__":
    main()
