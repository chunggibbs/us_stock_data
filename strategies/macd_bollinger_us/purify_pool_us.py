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
STOP_LOSS_PCT = -0.08

def calc_buy_and_hold(bench_symbol):
    df = pd.read_parquet(os.path.join(DATA_DIR, f"{bench_symbol}.parquet"))
    df = df[(df["date"] >= pd.Timestamp(BT_START)) & (df["date"] <= pd.Timestamp(BT_END))].sort_values("date").reset_index(drop=True)
    df["cum_max"] = df["close"].cummax()
    df["drawdown"] = (df["close"] - df["cum_max"]) / df["cum_max"]
    total_ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1.0) * 100
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    cagr = ((df["close"].iloc[-1] / df["close"].iloc[0]) ** (1.0 / years) - 1.0) * 100
    mdd = abs(df["drawdown"].min()) * 100
    calmar = cagr / mdd if mdd > 0 else 0.0
    return {
        "PoolFilter": f"[ETF基準] Buy&Hold {bench_symbol}",
        "AvgEligibleStocks": 1,
        "TotalRet(%)": round(total_ret, 2),
        "CAGR(%)": round(cagr, 2),
        "MDD(%)": round(-mdd, 2),
        "Calmar": round(calmar, 2),
        "Trades": 1,
        "WinRate(%)": 100.0,
        "PayoffRatio": np.nan
    }

def prepare_universe_features(universe_df, spy_df, qqq_df):
    qqq_ret = qqq_df.set_index("date")["close"].pct_change()
    qqq_var = qqq_ret.rolling(60).var()

    stock_dict = {}
    all_dates = set()
    vol_panel = {}

    for symbol in universe_df["symbol"]:
        p_path = os.path.join(DATA_DIR, f"{symbol}.parquet")
        if not os.path.exists(p_path):
            continue
        df = pd.read_parquet(p_path)
        df = compute_indicators_and_signals(df, spy_df)
        df["rs_mom_20d"] = df["close"].pct_change(20)

        # 計算 ATR20% 與 60日年化波動率
        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - df["close"].shift(1)).abs()
        tr3 = (df["low"] - df["close"].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["atr20_pct"] = tr.rolling(20).mean() / df["close"]

        s_ret = df.set_index("date")["close"].pct_change()
        df["vol_60d"] = s_ret.rolling(60).std().values * np.sqrt(252)

        # 計算對 QQQ 的 60 日滾動 Beta
        cov_qqq = s_ret.rolling(60).cov(qqq_ret)
        beta_qqq = (cov_qqq / qqq_var).reindex(df["date"]).values
        df["beta_qqq"] = beta_qqq

        df = df[(df["date"] >= pd.Timestamp(BT_START)) & (df["date"] <= pd.Timestamp(BT_END))].copy()
        if not df.empty:
            df = df.set_index("date")
            stock_dict[symbol] = df
            all_dates.update(df.index.tolist())
            vol_panel[symbol] = df["vol_60d"]

    vol_df = pd.DataFrame(vol_panel)
    vol_rank_df = vol_df.rank(axis=1, ascending=False, method="min")
    return stock_dict, sorted(list(all_dates)), vol_rank_df

def run_purified_sim(stock_dict, trading_days, vol_rank_df, filter_mode):
    cash = INITIAL_CAPITAL
    positions = {}
    pending_exits = {}
    pending_entries = []
    equity_records = []
    trade_logs = []
    eligible_counts = []

    for curr_date in trading_days:
        # 1. 開盤出場
        for sym in list(pending_exits.keys()):
            if sym in positions and curr_date in stock_dict[sym].index:
                exit_price = float(stock_dict[sym].loc[curr_date]["open"])
                pos = positions.pop(sym)
                proceeds = pos["shares"] * exit_price * (1.0 - FEE_ONE_WAY)
                cash += proceeds
                net_ret = (proceeds - pos["cost_basis"]) / pos["cost_basis"]
                trade_logs.append({"net_ret": net_ret})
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

        # 3. 收盤結算與純化股票池訊號掃描
        eod_pos_val = 0.0
        for sym, pos in list(positions.items()):
            if curr_date in stock_dict[sym].index:
                row = stock_dict[sym].loc[curr_date]
                close_px = float(row["close"])
                pos["last_close"] = close_px
                eod_pos_val += pos["shares"] * close_px
                if close_px <= pos["entry_price"] * (1.0 + STOP_LOSS_PCT):
                    pending_exits[sym] = "Stop8"
                elif bool(row["exit_ma20_3d"]):
                    pending_exits[sym] = "3D_Below_20MA"
            else:
                eod_pos_val += pos["shares"] * pos["last_close"]

        equity_records.append({"date": curr_date, "equity": cash + eod_pos_val})

        day_eligible = 0
        for sym, df in stock_dict.items():
            if curr_date not in df.index:
                continue
            row = df.loc[curr_date]

            # 判定是否通過「高動能科技成長股」純化濾網
            in_pure_pool = False
            if filter_mode == "Baseline_All_192":
                in_pure_pool = True
            elif filter_mode == "Pure_Top60_Vol":
                rk = vol_rank_df.loc[curr_date, sym] if (curr_date in vol_rank_df.index and sym in vol_rank_df.columns) else np.nan
                in_pure_pool = pd.notna(rk) and (rk <= 60)
            elif filter_mode == "Pure_Beta1.1_ATR2.5":
                in_pure_pool = (pd.notna(row["beta_qqq"]) and row["beta_qqq"] >= 1.10) and (pd.notna(row["atr20_pct"]) and row["atr20_pct"] >= 0.025)
            elif filter_mode == "Pure_Beta1.2_ATR3.0":
                in_pure_pool = (pd.notna(row["beta_qqq"]) and row["beta_qqq"] >= 1.20) and (pd.notna(row["atr20_pct"]) and row["atr20_pct"] >= 0.030)

            if in_pure_pool:
                day_eligible += 1
                if sym not in positions and bool(row["entry_signal"]):
                    score = float(row["rs_mom_20d"]) if pd.notna(row["rs_mom_20d"]) else -999.0
                    pending_entries.append({"symbol": sym, "score": score})

        eligible_counts.append(day_eligible)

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
        "PoolFilter": filter_mode,
        "AvgEligibleStocks": int(round(np.mean(eligible_counts))),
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
    spy_df = load_benchmark("SPY")
    qqq_df = pd.read_parquet(os.path.join(DATA_DIR, "QQQ.parquet")).sort_values("date").reset_index(drop=True)

    stock_dict, trading_days, vol_rank_df = prepare_universe_features(universe, spy_df, qqq_df)

    results = [
        calc_buy_and_hold("SPY"),
        calc_buy_and_hold("QQQ")
    ]

    for mode in ["Baseline_All_192", "Pure_Top60_Vol", "Pure_Beta1.1_ATR2.5", "Pure_Beta1.2_ATR3.0"]:
        results.append(run_purified_sim(stock_dict, trading_days, vol_rank_df, mode))

    res_df = pd.DataFrame(results).sort_values("CAGR(%)", ascending=False).reset_index(drop=True)
    res_df.to_csv(os.path.join(OUTPUT_DIR, "purify_pool_summary.csv"), index=False, encoding="utf-8-sig")
    print("=" * 105)
    print("美股純化股票池（高動能科技成長股 vs 牛皮防禦股）與 SPY/QQQ 基準對照表 (2020-01-01 ~ 2026-11-27)")
    print("=" * 105)
    print(res_df.to_string(index=False))
    print("=" * 105)

if __name__ == "__main__":
    main()
