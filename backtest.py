
import os
import time
import json
import math
import requests
import pandas as pd

from datetime import datetime, timedelta, time as dt_time
from dateutil.relativedelta import relativedelta
from zoneinfo import ZoneInfo


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_URL = (
    "https://fapi.xt.com/future/market/v1/public/q/kline"
)

SYMBOLS = {
    "BTC": "btc_usdt",
    "SOL": "sol_usdt",
}

INTERVAL = "5m"
INTERVAL_MS = 300_000
LIMIT = 1500

STOP_LOSSES = [0.340, 0.500, 1.000]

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

# End at the latest fully completed 5-minute candle.
NOW = datetime.now(ZoneInfo("UTC"))

END_TIME = NOW.replace(
    minute=(NOW.minute // 5) * 5,
    second=0,
    microsecond=0,
)

START_TIME = END_TIME - relativedelta(months=6)

START_MS = int(START_TIME.timestamp() * 1000)
END_MS = int(END_TIME.timestamp() * 1000)

# Six equal calendar-month sections.
PART_BOUNDARIES = [
    START_TIME + relativedelta(months=i)
    for i in range(7)
]


# ============================================================
# 2. XT API
# ============================================================

SESSION = requests.Session()

SESSION.headers.update({
    "Content-Type": "application/x-www-form-urlencoded",
    "Accept": "application/json",
    "User-Agent": "XT-London-Tokyo-Backtest/2.0",
})


def api_request(symbol, start_ms, end_ms):

    params = {
        "symbol": symbol,
        "interval": INTERVAL,
        "startTime": int(start_ms),
        "endTime": int(end_ms),
        "limit": LIMIT,
    }

    for attempt in range(6):

        try:

            response = SESSION.get(
                BASE_URL,
                params=params,
                timeout=45,
            )

            if response.status_code == 429:

                wait = 2 ** (attempt + 1)

                print(
                    f"XT rate limit. Waiting {wait}s..."
                )

                time.sleep(wait)
                continue

            response.raise_for_status()

            try:
                payload = response.json()

            except ValueError:

                raise RuntimeError(
                    "XT returned invalid JSON: "
                    + response.text[:1000]
                )

            if not isinstance(payload, dict):

                raise RuntimeError(
                    "Unexpected response type: "
                    + str(type(payload))
                )

            # IMPORTANT:
            # XT may return error = null.
            error_info = payload.get("error") or {}

            if not isinstance(error_info, dict):
                error_info = {}

            return_code = payload.get("returnCode")

            if return_code not in (None, 0, "0"):

                raise RuntimeError(
                    f"XT returnCode={return_code}; "
                    f"error={error_info}; "
                    f"message={payload.get('msgInfo')}"
                )

            error_code = error_info.get("code")

            if error_code not in (None, ""):

                raise RuntimeError(
                    f"XT error: {error_code} "
                    f"{error_info.get('msg', '')}"
                )

            result = payload.get("result")

            if not isinstance(result, list):

                raise RuntimeError(
                    "XT result is not a list. "
                    f"Result={str(result)[:500]}; "
                    f"Response={response.text[:1000]}"
                )

            return result

        except Exception as exc:

            if attempt == 5:

                raise RuntimeError(
                    f"XT request failed for {symbol}: {exc}"
                ) from exc

            wait = 2 ** attempt

            print(
                f"API retry {attempt + 1}/6: {exc}"
            )

            time.sleep(wait)

    return []


# ============================================================
# 3. CANDLE PARSING
# ============================================================

def parse_candle(row):

    required = ["t", "o", "h", "l", "c"]

    for key in required:

        if key not in row:
            raise ValueError(
                f"Missing candle field: {key}"
            )

    timestamp = int(row["t"])

    # Convert seconds to milliseconds if necessary.
    if timestamp < 10**12:
        timestamp *= 1000

    return {
        "timestamp": timestamp,
        "open": float(row["o"]),
        "high": float(row["h"]),
        "low": float(row["l"]),
        "close": float(row["c"]),
        "volume": float(row.get("a") or 0),
        "turnover": float(row.get("v") or 0),
    }


def validate_candles(df):

    if df.empty:
        raise RuntimeError("Empty candle dataframe")

    numeric = [
        "open", "high", "low", "close"
    ]

    for col in numeric:

        if not pd.api.types.is_numeric_dtype(df[col]):
            raise RuntimeError(
                f"Invalid numeric column: {col}"
            )

        if not df[col].map(math.isfinite).all():
            raise RuntimeError(
                f"Non-finite values in {col}"
            )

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
            "Invalid OHLC candles detected"
        )


# ============================================================
# 4. DOWNLOAD HISTORICAL DATA
# ============================================================

def download_data(symbol, start_ms, end_ms):

    filename = os.path.join(
        CACHE_DIR,
        f"{symbol}_5m.csv"
    )

    # Reuse cache only if its coverage is sufficient.
    if os.path.exists(filename):

        try:

            cached = pd.read_csv(filename)

            if not cached.empty:

                cached["timestamp"] = pd.to_datetime(
                    cached["timestamp"],
                    utc=True
                )

                first = int(
                    cached["timestamp"].min().timestamp()
                    * 1000
                )

                last = int(
                    cached["timestamp"].max().timestamp()
                    * 1000
                )

                if (
                    first <= start_ms and
                    last >= end_ms - INTERVAL_MS
                ):

                    print(
                        f"Using cached data: {symbol}"
                    )

                    return cached.sort_values(
                        "timestamp"
                    ).reset_index(drop=True)

        except Exception as exc:

            print(
                f"Cache ignored: {exc}"
            )

    print(f"\nDownloading {symbol}...")

    all_rows = []

    # Each request covers no more than 1500 candles.
    chunk_ms = LIMIT * INTERVAL_MS

    cursor = start_ms

    request_number = 0

    while cursor < end_ms:

        chunk_end = min(
            cursor + chunk_ms,
            end_ms
        )

        request_number += 1

        print(
            f"{symbol}: request {request_number} | "
            f"{pd.to_datetime(cursor, unit='ms', utc=True)}"
        )

        rows = api_request(
            symbol,
            cursor,
            chunk_end - 1
        )

        if not rows:

            print(
                f"{symbol}: empty response in this interval"
            )

            cursor = chunk_end
            continue

        parsed = []

        for row in rows:

            try:

                candle = parse_candle(row)

                ts = candle["timestamp"]

                if cursor <= ts < chunk_end:

                    parsed.append(candle)

            except Exception as exc:

                raise RuntimeError(
                    f"Invalid XT candle: {exc}"
                ) from exc

        all_rows.extend(parsed)

        cursor = chunk_end

        print(
            f"{symbol}: received {len(parsed)} candles"
        )

        time.sleep(0.15)

    if not all_rows:

        raise RuntimeError(
            f"No historical data received for {symbol}"
        )

    df = pd.DataFrame(all_rows)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True
    )

    df = (
        df.drop_duplicates(
            subset=["timestamp"],
            keep="last"
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    df = df[
        (df["timestamp"] >= START_TIME) &
        (df["timestamp"] < END_TIME)
    ].copy()

    validate_candles(df)

    df.to_csv(filename, index=False)

    print(
        f"\n{symbol} download completed."
    )

    print(
        f"Total candles: {len(df)}"
    )

    return df


# ============================================================
# 5. DATA QUALITY
# ============================================================

def analyze_data_quality(df, symbol):

    expected = (
        END_MS - START_MS
    ) // INTERVAL_MS

    actual = len(df)

    missing = max(0, expected - actual)

    gaps = []

    timestamps = df["timestamp"].tolist()

    for i in range(1, len(timestamps)):

        delta = (
            timestamps[i] - timestamps[i - 1]
        ).total_seconds()

        if delta > 300:

            gaps.append({
                "symbol": symbol,
                "start": timestamps[i - 1],
                "end": timestamps[i],
                "missing_candles": int(
                    delta / 300
                ) - 1,
            })

    return {
        "symbol": symbol,
        "expected_candles": expected,
        "actual_candles": actual,
        "missing_estimate": missing,
        "gap_count": len(gaps),
        "first_candle": str(df["timestamp"].min()),
        "last_candle": str(df["timestamp"].max()),
    }, gaps


# ============================================================
# 6. SESSION TIMES
# ============================================================

def get_session_times(day):

    tokyo_start = datetime.combine(
        day,
        dt_time(9, 0),
        tzinfo=TOKYO_TZ
    )

    london_start = datetime.combine(
        day,
        dt_time(8, 0),
        tzinfo=LONDON_TZ
    )

    next_tokyo = datetime.combine(
        day + timedelta(days=1),
        dt_time(9, 0),
        tzinfo=TOKYO_TZ
    )

    return (
        pd.Timestamp(tokyo_start).tz_convert("UTC"),
        pd.Timestamp(london_start).tz_convert("UTC"),
        pd.Timestamp(next_tokyo).tz_convert("UTC"),
    )


# ============================================================
# 7. BUILD LONDON SETUPS
# ============================================================

def build_setups(df, symbol):

    indexed = df.set_index("timestamp")

    setups = []
    skipped = []

    day = START_TIME.date()
    last_day = END_TIME.date()

    while day <= last_day:

        tokyo_start, london_start, expiry = (
            get_session_times(day)
        )

        tokyo = indexed.loc[
            (indexed.index >= tokyo_start) &
            (indexed.index < london_start)
        ]

        expected_count = int(
            (
                london_start - tokyo_start
            ).total_seconds() / 300
        )

        # A complete Tokyo range is mandatory.
        complete = (
            len(tokyo) == expected_count and
            len(tokyo) > 0 and
            tokyo.index[0] == tokyo_start and
            tokyo.index[-1] ==
            london_start - pd.Timedelta(minutes=5)
        )

        if not complete:

            skipped.append({
                "symbol": symbol,
                "date": str(day),
                "reason": "INCOMPLETE_TOKYO_DATA",
                "expected": expected_count,
                "actual": len(tokyo),
            })

            day += timedelta(days=1)
            continue

        if london_start not in indexed.index:

            skipped.append({
                "symbol": symbol,
                "date": str(day),
                "reason": "MISSING_LONDON_CANDLE",
            })

            day += timedelta(days=1)
            continue

        london_candle = indexed.loc[london_start]

        high = float(tokyo["high"].max())
        low = float(tokyo["low"].min())

        # At the London start, use the opening price
        # of the first London candle.
        london_price = float(london_candle["open"])

        if high <= low:

            skipped.append({
                "symbol": symbol,
                "date": str(day),
                "reason": "INVALID_TOKYO_RANGE",
            })

            day += timedelta(days=1)
            continue

        # Price must be inside Tokyo range.
        if not (low <= london_price <= high):

            skipped.append({
                "symbol": symbol,
                "date": str(day),
                "reason": "PRICE_OUTSIDE_TOKYO_RANGE",
            })

            day += timedelta(days=1)
            continue

        setups.append({
            "symbol": symbol,
            "date": str(day),
            "start": london_start,
            "expiry": expiry,
            "high": high,
            "low": low,
            "london_price": london_price,
        })

        day += timedelta(days=1)

    return setups, skipped


# ============================================================
# 8. SECOND TRADE R:R
# ============================================================

def get_second_rr(scenario, first_result):

    if scenario == "fixed":
        return 3.0

    if scenario == "after_tp":

        if first_result == "TP":
            return 2.0

        return 3.0

    if scenario == "after_sl":

        if first_result == "SL":
            return 4.0

        return 3.0

    raise ValueError(
        f"Unknown scenario: {scenario}"
    )


# ============================================================
# 9. SIMULATION
# ============================================================

def simulate(
    df,
    setups,
    symbol,
    stop_pct,
    scenario_name,
    scenario_mode,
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

    def append_event(date, event, reason=""):

        events.append({
            "symbol": symbol,
            "date": str(date),
            "stop_pct": stop_pct,
            "scenario": scenario_name,
            "event": event,
            "reason": reason,
        })

    def close_trade(timestamp, result, exit_price):

        nonlocal position, active_setup

        risk_distance = abs(
            position["entry"] - position["sl"]
        )

        if position["side"] == "LONG":

            pnl_r = (
                exit_price - position["entry"]
            ) / risk_distance

        else:

            pnl_r = (
                position["entry"] - exit_price
            ) / risk_distance

        trade = {
            "symbol": symbol,
            "stop_pct": stop_pct,
            "scenario": scenario_name,
            "date": position["date"],
            "trade_number": position["trade_number"],
            "side": position["side"],
            "entry_time": position["entry_time"],
            "exit_time": timestamp,
            "entry_price": position["entry"],
            "exit_price": exit_price,
            "stop_price": position["sl"],
            "target_price": position["tp"],
            "rr": position["rr"],
            "result": result,
            "pnl_r": pnl_r,
        }

        trades.append(trade)

        if position["trade_number"] == 1:

            active_setup["first_result"] = result

            active_setup["next_rr"] = get_second_rr(
                scenario_mode,
                result
            )

        else:

            active_setup["finished"] = True

        position = None

        return trade

    # --------------------------------------------------------
    # Main candle loop
    # --------------------------------------------------------

    for timestamp, candle in candles.iterrows():

        o = float(candle["open"])
        h = float(candle["high"])
        l = float(candle["low"])

        # ----------------------------------------------------
        # Detect missing candles.
        # An active setup or position becomes unreliable.
        # ----------------------------------------------------

        if last_timestamp is not None:

            elapsed = (
                timestamp - last_timestamp
            ).total_seconds()

            if elapsed > 300:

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

                    append_event(
                        position["date"],
                        "TRADE_INVALIDATED",
                        "MISSING_CANDLES_DURING_POSITION",
                    )

                    position = None
                    active_setup = None

                elif active_setup is not None:

                    append_event(
                        active_setup["date"],
                        "SETUP_INVALIDATED",
                        "MISSING_CANDLES_DURING_PENDING_ORDERS",
                    )

                    active_setup = None

        last_timestamp = timestamp

        # ----------------------------------------------------
        # Expire pending orders at next Tokyo session.
        # An open trade is not forcibly closed.
        # ----------------------------------------------------

        if (
            active_setup is not None and
            timestamp >= active_setup["expiry"] and
            position is None
        ):

            append_event(
                active_setup["date"],
                "ORDERS_EXPIRED",
                "NEXT_TOKYO_SESSION_STARTED",
            )

            active_setup = None

        # ----------------------------------------------------
        # New London setup.
        # ----------------------------------------------------

        if timestamp in setup_by_time:

            if (
                position is None and
                active_setup is None
            ):

                active_setup = setup_by_time[
                    timestamp
                ].copy()

                active_setup.update({
                    "first_result": None,
                    "first_side": None,
                    "next_rr": None,
                    "trade_count": 0,
                    "used": set(),
                    "finished": False,
                })

            else:

                append_event(
                    timestamp,
                    "LONDON_SETUP_SKIPPED",
                    "PREVIOUS_SETUP_OR_POSITION_ACTIVE",
                )

        # ----------------------------------------------------
        # Manage an existing position.
        # ----------------------------------------------------

        if position is not None:

            side = position["side"]

            sl = position["sl"]
            tp = position["tp"]

            if side == "LONG":

                sl_hit = l <= sl
                tp_hit = h >= tp

            else:

                sl_hit = h >= sl
                tp_hit = l <= tp

            if sl_hit or tp_hit:

                # Conservative: SL first if both touched.
                if sl_hit:

                    result = "SL"

                    if side == "LONG":
                        exit_price = min(o, sl)
                    else:
                        exit_price = max(o, sl)

                else:

                    result = "TP"

                    if side == "LONG":
                        exit_price = max(o, tp)
                    else:
                        exit_price = min(o, tp)

                was_first_trade = (
                    position["trade_number"] == 1
                )

                first_side = position["side"]

                close_trade(
                    timestamp,
                    result,
                    exit_price,
                )

                # If the opposite entry level was also
                # touched in the same candle, its order of
                # execution cannot be established from OHLC.
                if (
                    was_first_trade and
                    active_setup is not None
                ):

                    opposite_level_hit = (
                        l <= active_setup["low"]
                        if first_side == "LONG"
                        else h >= active_setup["high"]
                    )

                    if opposite_level_hit:

                        append_event(
                            active_setup["date"],
                            "SECOND_ORDER_AMBIGUOUS",
                            "OPPOSITE_LEVEL_TOUCHED_ON_FIRST_EXIT_CANDLE",
                        )

                        active_setup["finished"] = True

                continue

            # Position still open.
            continue

        # ----------------------------------------------------
        # No active setup.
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

        # ----------------------------------------------------
        # First or second order eligibility.
        # ----------------------------------------------------

        trade_number = (
            active_setup["trade_count"] + 1
        )

        if trade_number == 1:

            long_allowed = (
                "LONG" not in active_setup["used"]
            )

            short_allowed = (
                "SHORT" not in active_setup["used"]
            )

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

        high_level = active_setup["high"]
        low_level = active_setup["low"]

        long_hit = (
            long_allowed and
            h >= high_level
        )

        short_hit = (
            short_allowed and
            l <= low_level
        )

        # Cannot determine which order triggered first
        # inside a single 5-minute candle.
        if long_hit and short_hit:

            append_event(
                active_setup["date"],
                "AMBIGUOUS_DUAL_TRIGGER",
                "BOTH_ORDERS_TOUCHED_IN_SAME_CANDLE",
            )

            active_setup = None
            continue

        if not long_hit and not short_hit:
            continue

        side = (
            "LONG" if long_hit else "SHORT"
        )

        level = (
            high_level if side == "LONG"
            else low_level
        )

        # Stop-market entry.
        # A gap beyond the trigger is filled at candle open.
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

        # Check entry candle too.
        if side == "LONG":

            sl_hit = l <= sl
            tp_hit = h >= tp

        else:

            sl_hit = h >= sl
            tp_hit = l <= tp

        if sl_hit or tp_hit:

            if sl_hit:

                result = "SL"

                if side == "LONG":
                    exit_price = min(o, sl)
                else:
                    exit_price = max(o, sl)

            else:

                result = "TP"

                if side == "LONG":
                    exit_price = max(o, tp)
                else:
                    exit_price = min(o, tp)

            close_trade(
                timestamp,
                result,
                exit_price,
            )

    # --------------------------------------------------------
    # End of dataset.
    # Do not invent a closing price.
    # --------------------------------------------------------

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
# 10. METRICS
# ============================================================

def calculate_metrics(trades):

    df = pd.DataFrame(trades)

    empty_result = {
        "trades": 0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "net_r": 0.0,
        "profit_factor": 0.0,
        "max_drawdown_r": 0.0,
        "average_r": 0.0,
        "data_gap": 0,
        "open_at_end": 0,
    }

    if df.empty:
        return empty_result

    valid = df[
        df["result"].isin(["TP", "SL"])
    ].copy()

    wins = int(
        (valid["result"] == "TP").sum()
    )

    losses = int(
        (valid["result"] == "SL").sum()
    )

    total = len(valid)

    if total:

        pnl = valid["pnl_r"].astype(float)

        net_r = float(pnl.sum())

        positive = float(
            pnl[pnl > 0].sum()
        )

        negative = abs(float(
            pnl[pnl < 0].sum()
        ))

        if negative > 0:

            profit_factor = positive / negative

        elif positive > 0:

            profit_factor = float("inf")

        else:

            profit_factor = 0.0

        # Trade-by-trade equity curve.
        equity = pnl.cumsum()

        # Include starting equity = 0.
        peak = pd.concat([
            pd.Series([0.0]),
            equity.reset_index(drop=True)
        ]).cummax()

        equity_with_start = pd.concat([
            pd.Series([0.0]),
            equity.reset_index(drop=True)
        ])

        drawdown = peak - equity_with_start

        max_drawdown = float(
            drawdown.max()
        )

        average_r = net_r / total

    else:

        net_r = 0.0
        profit_factor = 0.0
        max_drawdown = 0.0
        average_r = 0.0

    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(
            wins / total * 100, 2
        ) if total else 0.0,
        "net_r": round(net_r, 4),
        "profit_factor": (
            round(profit_factor, 4)
            if math.isfinite(profit_factor)
            else "Infinity"
        ),
        "max_drawdown_r": round(
            max_drawdown, 4
        ),
        "average_r": round(
            average_r, 4
        ),
        "data_gap": int(
            (df["result"] == "DATA_GAP").sum()
        ),
        "open_at_end": int(
            (df["result"] == "OPEN_AT_END").sum()
        ),
    }


# ============================================================
# 11. SIX-PART REPORT
# ============================================================

def get_part(timestamp):

    timestamp = pd.Timestamp(timestamp)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    for i in range(6):

        if (
            PART_BOUNDARIES[i] <= timestamp <
            PART_BOUNDARIES[i + 1]
        ):

            return f"PART_{i + 1}"

    return "OUTSIDE"


def make_part_results(all_trades):

    df = pd.DataFrame(all_trades)

    if df.empty:
        return pd.DataFrame()

    df = df[
        df["result"].isin(["TP", "SL"])
    ].copy()

    if df.empty:
        return pd.DataFrame()

    df["entry_time"] = pd.to_datetime(
        df["entry_time"],
        utc=True
    )

    df["part"] = df["entry_time"].apply(
        get_part
    )

    result = (
        df.groupby(
            ["symbol", "stop_pct", "scenario", "part"]
        )
        .agg(
            trades=("pnl_r", "count"),
            wins=("result", lambda x: (x == "TP").sum()),
            losses=("result", lambda x: (x == "SL").sum()),
            net_r=("pnl_r", "sum"),
            average_r=("pnl_r", "mean"),
        )
        .reset_index()
    )

    result["win_rate"] = (
        result["wins"] /
        result["trades"] * 100
    ).round(2)

    return result.round(4)


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("XT LONDON / TOKYO BREAKOUT BACKTEST")
    print("=" * 65)

    print("Start UTC:", START_TIME)
    print("End UTC:  ", END_TIME)

    print("Timeframe:", INTERVAL)
    print("Symbols:", list(SYMBOLS.keys()))
    print("Stop losses:", STOP_LOSSES)
    print("Scenarios:", list(SCENARIOS.keys()))

    all_trades = []
    all_events = []
    all_skipped = []
    all_summaries = []
    all_quality = []
    all_gaps = []

    for name, xt_symbol in SYMBOLS.items():

        print("\n" + "=" * 65)
        print("SYMBOL:", name)
        print("=" * 65)

        data = download_data(
            xt_symbol,
            START_MS,
            END_MS
        )

        quality, gaps = analyze_data_quality(
            data,
            name
        )

        all_quality.append(quality)
        all_gaps.extend(gaps)

        print("\nDATA QUALITY:")
        print(json.dumps(
            quality,
            indent=2,
            ensure_ascii=False
        ))

        setups, skipped = build_setups(
            data,
            name
        )

        all_skipped.extend(skipped)

        print("\nValid London setups:", len(setups))
        print("Skipped sessions:", len(skipped))

        for stop in STOP_LOSSES:

            for scenario_name, scenario_mode in SCENARIOS.items():

                print("\n" + "-" * 50)

                print(
                    f"Testing {name} | "
                    f"SL={stop}% | "
                    f"{scenario_name}"
                )

                trades, events = simulate(
                    data,
                    setups,
                    name,
                    stop,
                    scenario_name,
                    scenario_mode,
                )

                all_trades.extend(trades)
                all_events.extend(events)

                metrics = calculate_metrics(
                    trades
                )

                all_summaries.append({
                    "symbol": name,
                    "stop_pct": stop,
                    "scenario": scenario_name,
                    **metrics,
                })

                print(
                    f"Trades: {metrics['trades']} | "
                    f"Wins: {metrics['wins']} | "
                    f"Losses: {metrics['losses']} | "
                    f"Winrate: {metrics['win_rate']}% | "
                    f"Net R: {metrics['net_r']} | "
                    f"Max DD: {metrics['max_drawdown_r']}R"
                )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    summary = pd.DataFrame(all_summaries)

    trades_df = pd.DataFrame(all_trades)

    events_df = pd.DataFrame(all_events)

    skipped_df = pd.DataFrame(all_skipped)

    quality_df = pd.DataFrame(all_quality)

    gaps_df = pd.DataFrame(all_gaps)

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

    quality_df.to_csv(
        f"{OUTPUT_DIR}/data_quality.csv",
        index=False
    )

    gaps_df.to_csv(
        f"{OUTPUT_DIR}/data_gaps.csv",
        index=False
    )

    parts = make_part_results(
        all_trades
    )

    parts.to_csv(
        f"{OUTPUT_DIR}/monthly_results.csv",
        index=False
    )

    comparison = summary.pivot_table(
        index=["symbol", "stop_pct"],
        columns="scenario",
        values=[
            "win_rate",
            "net_r",
            "profit_factor",
            "max_drawdown_r",
        ],
        aggfunc="first"
    )

    comparison.to_csv(
        f"{OUTPUT_DIR}/comparison.csv"
    )

    # ========================================================
    # JSON REPORT
    # ========================================================

    report = {
        "project": "XT London Tokyo Breakout",
        "period": {
            "start_utc": START_TIME.isoformat(),
            "end_utc": END_TIME.isoformat(),
        },
        "timeframe": INTERVAL,
        "symbols": list(SYMBOLS.keys()),
        "stop_losses": STOP_LOSSES,
        "scenarios": list(SCENARIOS.keys()),
        "six_part_boundaries": [
            x.isoformat()
            for x in PART_BOUNDARIES
        ],
        "assumptions": [
            "Tokyo range: 09:00 Tokyo time until London 08:00 London time.",
            "London entry condition uses first London candle open.",
            "Buy Stop at Tokyo high and Sell Stop at Tokyo low.",
            "Only one position may be open at a time.",
            "Second trade is allowed only after first trade closes.",
            "Second trade uses the opposite side.",
            "Pending orders expire at next Tokyo 09:00.",
            "Maximum two trades per setup day.",
            "SL is prioritized if SL and TP are both touched.",
            "Simultaneous first triggers are skipped.",
            "Second trigger on first exit candle is considered ambiguous.",
            "Missing candles during an active setup invalidate that setup.",
            "Missing candles during an open trade invalidate that trade.",
            "Open positions at dataset end are excluded from performance.",
            "Fees and slippage are not included.",
            "Results are measured in R, not account currency.",
        ],
        "data_quality": all_quality,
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
            default=str,
        )

    # ========================================================
    # FINAL CONSOLE REPORT
    # ========================================================

    print("\n" + "=" * 65)
    print("BACKTEST FINISHED")
    print("=" * 65)

    if not summary.empty:

        print(
            summary.to_string(index=False)
        )

    print("\nOutput files:")

    for filename in sorted(
        os.listdir(OUTPUT_DIR)
    ):

        print(" -", filename)

    print("\nAll results saved in:", OUTPUT_DIR)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nBacktest interrupted.")

        raise

    except Exception as error:

        print("\n" + "=" * 65)
        print("FATAL ERROR")
        print("=" * 65)

        print(type(error).__name__)
        print(str(error))

        raise
