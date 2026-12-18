
import os
import time
import json
import math
import requests
import pandas as pd

from datetime import datetime, timezone, timedelta, time as dt_time
from dateutil.relativedelta import relativedelta
from zoneinfo import ZoneInfo


# ============================================================
# CONFIG
# ============================================================

BASE_URL = "https://fapi.xt.com/future/market/v1/public/q/kline"

SYMBOLS = {
    "BTC": "btc_usdt",
    "SOL": "sol_usdt",
}

INTERVAL = "5m"
INTERVAL_MS = 5 * 60 * 1000
INTERVAL_MINUTES = 5
LIMIT = 1500

STOP_LOSSES = [0.340, 0.500, 1.000]

# Three management scenarios:
# fixed:       trade 1 = 3R, trade 2 = 3R
# after_tp:    trade 1 = 3R, trade 2 = 2R
# after_sl:    trade 1 = 3R, trade 2 = 4R

SCENARIOS = {
    "FIXED_3R": "fixed",
    "AFTER_TP_2R": "after_tp",
    "AFTER_SL_4R": "after_sl",
}

LONDON_TZ = ZoneInfo("Europe/London")
TOKYO_TZ = ZoneInfo("Asia/Tokyo")

OUTPUT_DIR = "output"
CACHE_DIR = "data_cache"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Current six calendar months, ending at the last
# fully completed 5-minute candle.
NOW = datetime.now(timezone.utc)
END_TIME = NOW.replace(
    minute=(NOW.minute // 5) * 5,
    second=0,
    microsecond=0
)

START_TIME = END_TIME - relativedelta(months=6)

START_MS = int(START_TIME.timestamp() * 1000)
END_MS = int(END_TIME.timestamp() * 1000)


# ============================================================
# API
# ============================================================

def api_request(symbol, start_ms, end_ms):

    params = {
        "symbol": symbol,
        "interval": INTERVAL,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": LIMIT,
    }

    for attempt in range(6):

        try:
            response = requests.get(
                BASE_URL,
                params=params,
                timeout=30
            )

            if response.status_code == 429:
                time.sleep(2 ** attempt)
                continue

            response.raise_for_status()
            payload = response.json()

            if payload.get("returnCode", 0) not in (0, "0"):
                raise RuntimeError(
                    f"XT API error: {payload}"
                )

            if payload.get("error", {}).get("code"):
                raise RuntimeError(
                    f"XT API error: {payload['error']}"
                )

            result = payload.get("result")

            if not isinstance(result, list):
                raise RuntimeError(
                    f"Unexpected XT response: {payload}"
                )

            return result

        except Exception as exc:

            if attempt == 5:
                raise RuntimeError(
                    f"XT request failed for {symbol}: {exc}"
                )

            print(f"API retry {attempt + 1}: {exc}")
            time.sleep(2 ** attempt)

    return []


def download_data(symbol, start_ms, end_ms):

    filename = os.path.join(
        CACHE_DIR,
        f"{symbol}_5m.csv"
    )

    # Reuse cached data when it fully covers requested range.
    if os.path.exists(filename):

        cached = pd.read_csv(filename)

        if not cached.empty:

            cached["timestamp"] = pd.to_datetime(
                cached["timestamp"],
                utc=True
            )

            cached_start = int(
                cached["timestamp"].min().timestamp() * 1000
            )

            cached_end = int(
                cached["timestamp"].max().timestamp() * 1000
            )

            if cached_start <= start_ms and cached_end >= end_ms - INTERVAL_MS:
                print(f"Using cache: {symbol}")
                return cached

    print(f"Downloading {symbol}...")

    all_rows = []
    cursor = start_ms

    while cursor < end_ms:

        rows = api_request(
            symbol,
            cursor,
            end_ms - 1
        )

        if not rows:
            break

        parsed = []

        for row in rows:

            try:
                timestamp = int(row["t"])

                # XT timestamps are normally milliseconds.
                if timestamp < 10**12:
                    timestamp *= 1000

                if start_ms <= timestamp < end_ms:

                    parsed.append({
                        "timestamp": timestamp,
                        "open": float(row["o"]),
                        "high": float(row["h"]),
                        "low": float(row["l"]),
                        "close": float(row["c"]),
                        "volume": float(row.get("a", 0)),
                    })

            except (KeyError, TypeError, ValueError):
                continue

        if not parsed:
            break

        all_rows.extend(parsed)

        latest = max(x["timestamp"] for x in parsed)

        if latest < cursor:
            raise RuntimeError(
                f"Pagination did not advance: {symbol}"
            )

        next_cursor = latest + INTERVAL_MS

        if next_cursor <= cursor:
            raise RuntimeError("Invalid pagination cursor")

        cursor = next_cursor

        print(
            f"{symbol}: "
            f"{len(all_rows)} candles downloaded"
        )

        if len(rows) < LIMIT:
            break

        time.sleep(0.15)

    if not all_rows:
        raise RuntimeError(
            f"No data received for {symbol}"
        )

    df = pd.DataFrame(all_rows)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True
    )

    df = (
        df.drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Validate OHLC data.
    valid = (
        (df["open"] > 0) &
        (df["high"] > 0) &
        (df["low"] > 0) &
        (df["close"] > 0) &
        (df["high"] >= df["low"]) &
        (df["high"] >= df["open"]) &
        (df["high"] >= df["close"]) &
        (df["low"] <= df["open"]) &
        (df["low"] <= df["close"])
    )

    if not valid.all():
        raise RuntimeError(
            f"Invalid OHLC candles found for {symbol}"
        )

    df.to_csv(filename, index=False)

    return df


# ============================================================
# TIME AND SESSION HELPERS
# ============================================================

def get_session_times(day):

    london_start = datetime.combine(
        day,
        dt_time(8, 0),
        tzinfo=LONDON_TZ
    )

    tokyo_start = datetime.combine(
        day,
        dt_time(9, 0),
        tzinfo=TOKYO_TZ
    )

    next_tokyo = datetime.combine(
        day + timedelta(days=1),
        dt_time(9, 0),
        tzinfo=TOKYO_TZ
    )

    return (
        pd.Timestamp(tokyo_start).tz_convert("UTC"),
        pd.Timestamp(london_start).tz_convert("UTC"),
        pd.Timestamp(next_tokyo).tz_convert("UTC")
    )


def timestamp_ms(ts):
    return int(ts.timestamp() * 1000)


def build_setups(df):

    indexed = df.set_index("timestamp")

    first_day = START_TIME.date()
    last_day = END_TIME.date()

    setups = []
    skipped = []

    day = first_day

    while day <= last_day:

        tokyo_start, london_start, expiry = (
            get_session_times(day)
        )

        # Only candles before London start belong
        # to the Tokyo range.
        tokyo = indexed.loc[
            (indexed.index >= tokyo_start) &
            (indexed.index < london_start)
        ]

        expected_count = int(
            (london_start - tokyo_start).total_seconds()
            / 300
        )

        # Require a complete Tokyo range.
        complete = (
            len(tokyo) == expected_count and
            len(tokyo) > 0 and
            tokyo.index[0] == tokyo_start and
            tokyo.index[-1] == (
                london_start - pd.Timedelta(minutes=5)
            )
        )

        if not complete:

            skipped.append({
                "date": str(day),
                "reason": "INCOMPLETE_TOKYO_DATA"
            })

            day += timedelta(days=1)
            continue

        if london_start not in indexed.index:

            skipped.append({
                "date": str(day),
                "reason": "MISSING_LONDON_CANDLE"
            })

            day += timedelta(days=1)
            continue

        london_candle = indexed.loc[london_start]

        high = float(tokyo["high"].max())
        low = float(tokyo["low"].min())
        london_open = float(london_candle["open"])

        if not low < high:

            skipped.append({
                "date": str(day),
                "reason": "INVALID_TOKYO_RANGE"
            })

            day += timedelta(days=1)
            continue

        # Price must be inside Tokyo range at London open.
        if not (low <= london_open <= high):

            skipped.append({
                "date": str(day),
                "reason": "PRICE_OUTSIDE_TOKYO_RANGE"
            })

            day += timedelta(days=1)
            continue

        setups.append({
            "date": str(day),
            "start": london_start,
            "expiry": expiry,
            "high": high,
            "low": low,
            "london_open": london_open,
        })

        day += timedelta(days=1)

    return setups, skipped


# ============================================================
# TRADE SIMULATION
# ============================================================

def get_second_rr(scenario, first_result):

    if scenario == "fixed":
        return 3.0

    if scenario == "after_tp":
        return 2.0 if first_result == "TP" else 3.0

    if scenario == "after_sl":
        return 4.0 if first_result == "SL" else 3.0

    raise ValueError("Unknown scenario")


def simulate(
    df,
    setups,
    symbol,
    stop_pct,
    scenario_name,
    scenario_mode
):

    candles = df.set_index("timestamp")

    setup_by_time = {
        x["start"]: x for x in setups
    }

    trades = []
    events = []

    active_setup = None
    position = None

    last_timestamp = None

    def close_trade(candle, result, exit_price, rr):

        nonlocal position, active_setup

        pnl_r = rr if result == "TP" else -1.0

        trades.append({
            "symbol": symbol,
            "stop_pct": stop_pct,
            "scenario": scenario_name,
            "date": position["date"],
            "trade_number": position["trade_number"],
            "side": position["side"],
            "entry_time": position["entry_time"],
            "exit_time": candle,
            "entry_price": position["entry"],
            "exit_price": exit_price,
            "stop_price": position["sl"],
            "target_price": position["tp"],
            "rr": rr,
            "result": result,
            "pnl_r": pnl_r,
        })

        if position["trade_number"] == 1:

            active_setup["first_result"] = result
            active_setup["next_rr"] = get_second_rr(
                scenario_mode,
                result
            )

        else:
            active_setup["finished"] = True

        position = None

    for timestamp, candle in candles.iterrows():

        o = float(candle["open"])
        h = float(candle["high"])
        l = float(candle["low"])

        # ----------------------------------------------------
        # Detect missing candles.
        # Never invent a path across a data gap.
        # ----------------------------------------------------

        if last_timestamp is not None:

            elapsed = (
                timestamp - last_timestamp
            ).total_seconds()

            if elapsed > INTERVAL_MINUTES * 60:

                if position is not None:

                    trades.append({
                        "symbol": symbol,
                        "stop_pct": stop_pct,
                        "scenario": scenario_name,
                        "date": position["date"],
                        "trade_number": position["trade_number"],
                        "side": position["side"],
                        "entry_time": position["entry_time"],
                        "exit_time": timestamp,
                        "entry_price": position["entry"],
                        "exit_price": None,
                        "stop_price": position["sl"],
                        "target_price": position["tp"],
                        "rr": position["rr"],
                        "result": "DATA_GAP",
                        "pnl_r": None,
                    })

                    position = None
                    active_setup = None

                elif active_setup is not None:

                    active_setup = None

        last_timestamp = timestamp

        # ----------------------------------------------------
        # Expire pending orders.
        # Open positions are NOT automatically closed.
        # ----------------------------------------------------

        if (
            active_setup is not None and
            timestamp >= active_setup["expiry"] and
            position is None
        ):
            active_setup = None

        # ----------------------------------------------------
        # New London setup.
        # Only one active setup at a time.
        # ----------------------------------------------------

        if timestamp in setup_by_time:

            if position is None and active_setup is None:

                new_setup = setup_by_time[timestamp].copy()

                new_setup.update({
                    "first_result": None,
                    "next_rr": None,
                    "trade_count": 0,
                    "used": set(),
                    "finished": False,
                })

                active_setup = new_setup

            else:

                events.append({
                    "symbol": symbol,
                    "date": str(timestamp.date()),
                    "event": "LONDON_SETUP_SKIPPED",
                    "reason": "PREVIOUS_SETUP_OR_POSITION_ACTIVE",
                })

        # ----------------------------------------------------
        # Manage an open position.
        # SL has priority if SL and TP are both touched.
        # ----------------------------------------------------

        if position is not None:

            side = position["side"]
            sl = position["sl"]
            tp = position["tp"]
            rr = position["rr"]

            if side == "LONG":

                sl_hit = l <= sl
                tp_hit = h >= tp

            else:

                sl_hit = h >= sl
                tp_hit = l <= tp

            if sl_hit:

                exit_price = (
                    min(o, sl) if side == "LONG"
                    else max(o, sl)
                )

                close_trade(
                    timestamp,
                    "SL",
                    exit_price,
                    rr
                )

            elif tp_hit:

                exit_price = (
                    max(o, tp) if side == "LONG"
                    else min(o, tp)
                )

                close_trade(
                    timestamp,
                    "TP",
                    exit_price,
                    rr
                )

            # Never open trade two on the same candle
            # that closed trade one.
            continue

        # ----------------------------------------------------
        # Check pending orders.
        # Trade 2 is eligible only after trade 1 closes.
        # ----------------------------------------------------

        if active_setup is None:
            continue

        if active_setup["finished"]:
            active_setup = None
            continue

        if timestamp >= active_setup["expiry"]:
            active_setup = None
            continue

        if active_setup["trade_count"] >= 2:
            active_setup = None
            continue

        high_level = active_setup["high"]
        low_level = active_setup["low"]

        trade_number = active_setup["trade_count"] + 1

        # First trade: both sides are eligible.
        # Second trade: only the opposite side remains.
        if trade_number == 1:

            long_allowed = "LONG" not in active_setup["used"]
            short_allowed = "SHORT" not in active_setup["used"]

        else:

            first_side = active_setup["first_side"]

            long_allowed = (
                first_side == "SHORT" and
                "LONG" not in active_setup["used"]
            )

            short_allowed = (
                first_side == "LONG" and
                "SHORT" not in active_setup["used"]
            )

        long_hit = long_allowed and h >= high_level
        short_hit = short_allowed and l <= low_level

        # If both orders are hit inside the same 5m candle,
        # their actual order cannot be known from OHLC.
        if long_hit and short_hit:

            events.append({
                "symbol": symbol,
                "date": active_setup["date"],
                "event": "AMBIGUOUS_DUAL_TRIGGER",
            })

            active_setup = None
            continue

        if not long_hit and not short_hit:
            continue

        side = "LONG" if long_hit else "SHORT"
        level = high_level if side == "LONG" else low_level

        # Stop-market fill:
        # If candle opens beyond the trigger, use open.
        if side == "LONG":
            entry = max(o, level)
        else:
            entry = min(o, level)

        distance = stop_pct / 100.0

        if side == "LONG":

            sl = entry * (1 - distance)

        else:

            sl = entry * (1 + distance)

        if trade_number == 1:
            rr = 3.0
            active_setup["first_side"] = side
        else:
            rr = active_setup["next_rr"]

        risk_distance = abs(entry - sl)

        if side == "LONG":
            tp = entry + risk_distance * rr
        else:
            tp = entry - risk_distance * rr

        active_setup["trade_count"] += 1
        active_setup["used"].add(side)

        position = {
            "date": active_setup["date"],
            "trade_number": trade_number,
            "side": side,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rr": rr,
            "entry_time": timestamp,
        }

        # Check the entry candle too.
        # Conservative rule: SL first.
        if side == "LONG":

            sl_hit = l <= sl
            tp_hit = h >= tp

        else:

            sl_hit = h >= sl
            tp_hit = l <= tp

        if sl_hit:

            exit_price = (
                min(o, sl) if side == "LONG"
                else max(o, sl)
            )

            close_trade(timestamp, "SL", exit_price, rr)

        elif tp_hit:

            exit_price = (
                max(o, tp) if side == "LONG"
                else min(o, tp)
            )

            close_trade(timestamp, "TP", exit_price, rr)

    # Report trades still open at the end of the dataset.
    if position is not None:

        trades.append({
            "symbol": symbol,
            "stop_pct": stop_pct,
            "scenario": scenario_name,
            "date": position["date"],
            "trade_number": position["trade_number"],
            "side": position["side"],
            "entry_time": position["entry_time"],
            "exit_time": None,
            "entry_price": position["entry"],
            "exit_price": None,
            "stop_price": position["sl"],
            "target_price": position["tp"],
            "rr": position["rr"],
            "result": "OPEN_AT_END",
            "pnl_r": None,
        })

    return trades, events


# ============================================================
# STATISTICS
# ============================================================

def calculate_metrics(trades):

    df = pd.DataFrame(trades)

    if df.empty:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "net_r": 0,
            "profit_factor": 0,
            "max_drawdown_r": 0,
            "average_r": 0,
            "data_gap": 0,
            "open_at_end": 0,
        }

    valid = df[
        df["result"].isin(["TP", "SL"])
    ].copy()

    wins = int((valid["result"] == "TP").sum())
    losses = int((valid["result"] == "SL").sum())

    total = len(valid)

    net_r = float(valid["pnl_r"].sum()) if total else 0.0

    positive = valid.loc[
        valid["pnl_r"] > 0, "pnl_r"
    ].sum()

    negative = abs(
        valid.loc[valid["pnl_r"] < 0, "pnl_r"].sum()
    )

    profit_factor = (
        float(positive / negative)
        if negative > 0
        else (float("inf") if positive > 0 else 0.0)
    )

    equity = valid["pnl_r"].cumsum()

    if len(equity):

        peak = equity.cummax()
        drawdown = peak - equity
        max_drawdown = float(drawdown.max())

    else:
        max_drawdown = 0.0

    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(
            wins / total * 100, 2
        ) if total else 0,
        "net_r": round(net_r, 4),
        "profit_factor": (
            round(profit_factor, 4)
            if math.isfinite(profit_factor)
            else "Infinity"
        ),
        "max_drawdown_r": round(max_drawdown, 4),
        "average_r": round(
            net_r / total, 4
        ) if total else 0,
        "data_gap": int(
            (df["result"] == "DATA_GAP").sum()
        ),
        "open_at_end": int(
            (df["result"] == "OPEN_AT_END").sum()
        ),
    }


# ============================================================
# MONTHLY REPORT
# ============================================================

def make_monthly_results(all_trades):

    df = pd.DataFrame(all_trades)

    if df.empty:
        return pd.DataFrame()

    df = df[
        df["result"].isin(["TP", "SL"])
    ].copy()

    if df.empty:
        return pd.DataFrame()

    df["month"] = pd.to_datetime(
        df["entry_time"], utc=True
    ).dt.strftime("%Y-%m")

    return (
        df.groupby(
            ["symbol", "stop_pct", "scenario", "month"]
        )
        .agg(
            trades=("pnl_r", "count"),
            wins=("result", lambda x: (x == "TP").sum()),
            losses=("result", lambda x: (x == "SL").sum()),
            net_r=("pnl_r", "sum"),
            average_r=("pnl_r", "mean"),
        )
        .reset_index()
        .round(4)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("XT LONDON / TOKYO BREAKOUT BACKTEST")
    print("=" * 60)

    print("Start:", START_TIME)
    print("End:  ", END_TIME)

    print("Symbols:", list(SYMBOLS.keys()))
    print("Stops:", STOP_LOSSES)

    all_trades = []
    all_events = []
    all_skipped = []
    all_summaries = []

    for name, xt_symbol in SYMBOLS.items():

        print("\n" + "=" * 50)
        print("SYMBOL:", name)
        print("=" * 50)

        data = download_data(
            xt_symbol,
            START_MS,
            END_MS
        )

        data = data[
            (data["timestamp"] >= START_TIME) &
            (data["timestamp"] < END_TIME)
        ].copy()

        if data.empty:
            print("No candles in requested range.")
            continue

        data = data.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        first_candle = data["timestamp"].min()
        last_candle = data["timestamp"].max()

        expected = (
            END_MS - START_MS
        ) // INTERVAL_MS

        actual = len(data)

        missing_estimate = max(
            0,
            expected - actual
        )

        print("First candle:", first_candle)
        print("Last candle:", last_candle)
        print("Received candles:", actual)
        print("Expected candles:", expected)
        print("Missing estimate:", missing_estimate)

        setups, skipped = build_setups(data)

        for item in skipped:
            item["symbol"] = name

        all_skipped.extend(skipped)

        print("Valid London setups:", len(setups))
        print("Skipped sessions:", len(skipped))

        for stop in STOP_LOSSES:

            for scenario_name, scenario_mode in SCENARIOS.items():

                print(
                    f"\nTesting {name} | "
                    f"SL {stop}% | {scenario_name}"
                )

                trades, events = simulate(
                    data,
                    setups,
                    name,
                    stop,
                    scenario_name,
                    scenario_mode
                )

                all_trades.extend(trades)

                for event in events:
                    all_events.append(event)

                metrics = calculate_metrics(trades)

                all_summaries.append({
                    "symbol": name,
                    "stop_pct": stop,
                    "scenario": scenario_name,
                    **metrics,
                })

                print(
                    f"Trades: {metrics['trades']} | "
                    f"Winrate: {metrics['win_rate']}% | "
                    f"Net R: {metrics['net_r']} | "
                    f"Max DD: {metrics['max_drawdown_r']}R"
                )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    summary = pd.DataFrame(all_summaries)
    trades_df = pd.DataFrame(all_trades)
    events_df = pd.DataFrame(all_events)
    skipped_df = pd.DataFrame(all_skipped)

    summary.to_csv(
        f"{OUTPUT_DIR}/summary.csv",
        index=False
    )

    trades_df.to_csv(
        f"{OUTPUT_DIR}/trades.csv",
        index=False
    )

    events_df.to_csv(
        f"{OUTPUT_DIR}/events.csv",
        index=False
    )

    skipped_df.to_csv(
        f"{OUTPUT_DIR}/skipped_sessions.csv",
        index=False
    )

    monthly = make_monthly_results(all_trades)

    monthly.to_csv(
        f"{OUTPUT_DIR}/monthly_results.csv",
        index=False
    )

    comparison = summary.pivot_table(
        index=["symbol", "stop_pct"],
        columns="scenario",
        values=["win_rate", "net_r", "profit_factor"],
        aggfunc="first"
    )

    comparison.to_csv(
        f"{OUTPUT_DIR}/comparison.csv"
    )

    report = {
        "period": {
            "start": START_TIME.isoformat(),
            "end": END_TIME.isoformat(),
        },
        "symbols": list(SYMBOLS.keys()),
        "timeframe": INTERVAL,
        "stop_losses": STOP_LOSSES,
        "scenarios": list(SCENARIOS.keys()),
        "assumptions": [
            "R-based results; no account sizing assumed.",
            "Fees and slippage are not included.",
            "SL is prioritized when SL and TP are both touched.",
            "Ambiguous simultaneous first triggers are skipped.",
            "Missing data during a setup or open trade invalidates it.",
            "Open positions at the end are excluded from performance.",
            "Only one position can be open at a time.",
        ],
        "summary": all_summaries,
    }

    with open(
        f"{OUTPUT_DIR}/report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print("\n" + "=" * 60)
    print("BACKTEST FINISHED")
    print("=" * 60)

    print(summary.to_string(index=False))

    print("\nFiles saved in:", OUTPUT_DIR)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nBacktest interrupted by user.")

    except Exception as error:

        print("\nFATAL ERROR:")
        print(error)

        raise
