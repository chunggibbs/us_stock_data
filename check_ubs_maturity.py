import json
import math
from datetime import date
from pathlib import Path
import pandas as pd

DATA_DIR = Path("stock_data")
OUT_CSV = Path("ubs_latest_maturity_check.csv")
OUT_JSON = Path("ubs_latest_maturity_check.json")

MATURITY_DATE = date(2027, 2, 19)
CLEANUP_REMINDER_DATE = date(2027, 2, 20)  # 到期日後一天提醒
FILES_TO_DELETE = [
    "check_ubs_maturity.py",
    "ubs_latest_maturity_check.csv",
    "ubs_latest_maturity_check.json",
]

INVESTMENT = 50_000.0
UNIT_FACE = 10_000.0
UNITS = int(INVESTMENT / UNIT_FACE)  # 5 單位

TERMS = {
    "MU":   {"name": "美光",     "initial": 1063.9600, "strike": 851.1680, "barrier": 744.7720},
    "LITE": {"name": "魯門特姆", "initial": 1091.6700, "strike": 873.3360, "barrier": 764.1690},
    "INTC": {"name": "英特爾",   "initial": 116.1900,  "strike": 92.9520,  "barrier": 81.3330},
}


def load_latest_closes(data_dir: Path) -> tuple[str, dict[str, float]]:
    latest_rows = {}
    dates = []

    for sym in TERMS:
        path = data_dir / f"{sym}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"找不到檔案: {path}")

        df = pd.read_parquet(path)[["date", "close"]].copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df.dropna(subset=["close"]).sort_values("date").drop_duplicates("date", keep="last")

        last_row = df.iloc[-1]
        dates.append(last_row["date"])
        latest_rows[sym] = float(last_row["close"])

    as_of_date = min(dates).strftime("%Y-%m-%d")
    return as_of_date, latest_rows


def main():
    today = date.today()
    is_expired = today >= CLEANUP_REMINDER_DATE
    as_of_date, closes = load_latest_closes(DATA_DIR)

    perfs = {sym: closes[sym] / TERMS[sym]["initial"] for sym in TERMS}
    worst_sym = min(perfs, key=perfs.get)
    worst_term = TERMS[worst_sym]
    worst_close = closes[worst_sym]
    strike_px = worst_term["strike"]

    hit_barrier = any(closes[sym] < TERMS[sym]["barrier"] for sym in TERMS)

    if not hit_barrier:
        received_stock = False
        assigned_stock = None
        strike_out = None
        shares_total = 0
        cash_remainder = INVESTMENT
        payout_value = INVESTMENT
        loss_usd = 0.0
        loss_pct = 0.0
    else:
        received_stock = True
        assigned_stock = worst_sym
        strike_out = strike_px

        exact_per_unit = UNIT_FACE / strike_px
        shares_per_unit = math.floor(exact_per_unit)
        frac_per_unit = exact_per_unit - shares_per_unit

        shares_total = shares_per_unit * UNITS
        cash_remainder = frac_per_unit * worst_close * UNITS
        stock_value = shares_total * worst_close
        payout_value = stock_value + cash_remainder

        loss_usd = payout_value - INVESTMENT
        loss_pct = (loss_usd / INVESTMENT) * 100.0

    cleanup_reminder = None
    if is_expired:
        cleanup_reminder = (
            f"已到期（到期日 {MATURITY_DATE}），請刪除相關程式與檔案："
            + "、".join(FILES_TO_DELETE)
        )

    result = {
        "as_of_date": as_of_date,
        "maturity_date": MATURITY_DATE.isoformat(),
        "cleanup_reminder_date": CLEANUP_REMINDER_DATE.isoformat(),
        "is_expired": is_expired,
        "cleanup_reminder": cleanup_reminder,
        "files_to_delete": FILES_TO_DELETE if is_expired else [],
        "investment_usd": INVESTMENT,
        "received_stock": received_stock,
        "assigned_stock": assigned_stock,
        "strike_price": strike_out,
        "current_price": round(worst_close, 4),
        "shares_5u": shares_total,
        "cash_remainder_usd": round(cash_remainder, 2),
        "payout_value_usd": round(payout_value, 2),
        "loss_usd": round(loss_usd, 2),
        "loss_pct": round(loss_pct, 2),
        "closes": {k: round(v, 4) for k, v in closes.items()},
        "perf_vs_initial_pct": {k: round(v * 100, 2) for k, v in perfs.items()},
    }

    print(f"到期假設日期: {as_of_date}")
    print(f"是否接到股票: {'是' if received_stock else '否'}")
    print(f"接到哪支: {assigned_stock or '無'}")
    print(f"承接價位: {f'{strike_out:.4f}' if strike_out is not None else 'N/A'}")
    print(f"現在價格 ({worst_sym}): {worst_close:.4f}")
    print(f"損失金額: {loss_usd:,.2f} USD")
    print(f"損失 %: {loss_pct:.2f}%")

    if is_expired:
        print("\n=== 到期清理提醒 ===")
        print(f"此結構型債券已於 {MATURITY_DATE} 到期，請移除以下相關程式與輸出檔：")
        for f in FILES_TO_DELETE:
            print(f"  - {f}")

    pd.DataFrame([result]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
