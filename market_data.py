import signal
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from tvDatafeed import Interval, TvDatafeed


def _timeout_handler(signum, frame):
    raise TimeoutError("Vypršel časový limit připojení.")


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-10)
    return 100 - (100 / (1 + rs))


def to_prague_dt(ts):
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("Europe/Prague")


def format_prague_time(ts) -> str:
    return to_prague_dt(ts).strftime("%d.%m. %H:%M")


def to_chart_timestamp(ts) -> int:
    """Posune Unix timestamp o CET/CEST offset, aby Lightweight Charts ukazoval pražský čas."""
    dt = to_prague_dt(ts)
    offset = int(dt.utcoffset().total_seconds()) if dt.utcoffset() else 0
    return int(dt.timestamp()) + offset


def fetch_candles(tv: TvDatafeed | None, tv_interval: Interval, yf_interval: str, yf_period: str):
    """Primárně stahuje 600 svíček FX:NGAS z TradingView (max 10s), při záseku přepne na Yahoo NG=F."""
    if tv is not None:
        try:
            print(f"Stahuji TradingView FX:NGAS ({yf_interval}, 600 svíček)...", flush=True)
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(10)
            df = tv.get_hist(
                symbol="NGAS",
                exchange="FX",
                interval=tv_interval,
                n_bars=600,
            )
            signal.alarm(0)
            if df is not None and len(df) >= 55:
                df = df.rename(
                    columns={
                        "open": "Open",
                        "high": "High",
                        "low": "Low",
                        "close": "Close",
                        "volume": "Volume",
                    }
                )
                print(f"TradingView OK ({len(df)} svíček).", flush=True)
                return df, "TradingView (FX:NGAS)"
        except Exception as e:
            signal.alarm(0)
            print(f"TradingView selhal/vypršel limit: {e}", flush=True)

    print(f"Přepínám na záložní Yahoo Finance NG=F ({yf_interval}, {yf_period})...", flush=True)
    df = yf.download("NG=F", period=yf_period, interval=yf_interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df, "Yahoo Finance (NG=F – záloha)"


def detect_pattern(last, prev) -> str:
    body = abs(last["Close"] - last["Open"])
    candle_range = max(last["High"] - last["Low"], 1e-6)
    upper_wick = last["High"] - max(last["Close"], last["Open"])
    lower_wick = min(last["Close"], last["Open"]) - last["Low"]

    prev_bull = prev["Close"] > prev["Open"]
    curr_bull = last["Close"] > last["Open"]

    if curr_bull and not prev_bull and last["Close"] > prev["Open"] and last["Open"] < prev["Close"]:
        return "Býčí Engulfing (silný obrat nahoru)"
    if not curr_bull and prev_bull and last["Close"] < prev["Open"] and last["Open"] > prev["Close"]:
        return "Medvědí Engulfing (silný obrat dolů)"
    if lower_wick > body * 2 and upper_wick < body:
        return "Býčí Pin Bar / Kladivo (odmítnutí nižších cen)"
    if upper_wick > body * 2 and lower_wick < body:
        return "Medvědí Pin Bar (odmítnutí vyšších cen)"
    if body / candle_range < 0.15:
        return "Doji (nerozhodnost trhu)"
    return "Standardní býčí svíčka" if curr_bull else "Standardní medvědí svíčka"


def _rsi_zone(rsi_val: float) -> str:
    if rsi_val >= 65:
        return "vysoké RSI (>=65)"
    if rsi_val <= 35:
        return "nízké RSI (<=35)"
    return "střední RSI (35–65)"


def backtest_current_pattern(closed_df: pd.DataFrame, horizon: int = 10) -> dict | None:
    """Provede zpětný test aktuální svíčkové formace na historických svíčkách (výsledek po 10 svíčkách)."""
    if len(closed_df) < 70:
        return None

    rows = closed_df[["Open", "High", "Low", "Close", "EMA20", "RSI"]].to_dict("records")
    curr = rows[-1]
    prev = rows[-2]

    target_pattern = detect_pattern(curr, prev)
    target_above_ema = curr["Close"] > curr["EMA20"]
    target_rsi_zone = _rsi_zone(float(curr["RSI"]))
    ema_label = "nad EMA20" if target_above_ema else "pod EMA20"

    end_idx = len(rows) - horizon - 1
    if end_idx <= 51:
        return None

    exact_matches = []
    ema_matches = []
    pattern_matches = []

    for i in range(51, end_idx):
        row_i = rows[i]
        row_prev = rows[i - 1]
        if detect_pattern(row_i, row_prev) != target_pattern:
            continue

        entry_close = float(row_i["Close"])
        future = rows[i + 1 : i + 1 + horizon]
        exit_close = float(future[-1]["Close"])
        exit_5 = float(future[min(4, len(future) - 1)]["Close"])
        max_high = max(float(f["High"]) for f in future)
        min_low = min(float(f["Low"]) for f in future)

        outcome = {
            "move_10": exit_close - entry_close,
            "move_5": exit_5 - entry_close,
            "max_up": max_high - entry_close,
            "max_down": min_low - entry_close,
        }

        pattern_matches.append(outcome)
        if (row_i["Close"] > row_i["EMA20"]) == target_above_ema:
            ema_matches.append(outcome)
            if _rsi_zone(float(row_i["RSI"])) == target_rsi_zone:
                exact_matches.append(outcome)

    if len(exact_matches) >= 5:
        selected = exact_matches
        filter_desc = f"{target_pattern} + {ema_label} + {target_rsi_zone}"
    elif len(ema_matches) >= 5:
        selected = ema_matches
        filter_desc = f"{target_pattern} + {ema_label}"
    elif len(pattern_matches) >= 3:
        selected = pattern_matches
        filter_desc = f"{target_pattern} (všechny pozice vůči EMA)"
    else:
        return {
            "count": len(pattern_matches),
            "filter_desc": target_pattern,
            "summary_short": f"Málo historických výskytů ({len(pattern_matches)}×) pro spolehlivou statistiku.",
            "prompt_summary": (
                f"Aktuální formace '{target_pattern}' se v dostupné historii ({len(rows)} svíček) "
                f"vyskytla pouze {len(pattern_matches)}× – nedostatečný vzorek pro zpětný test."
            ),
        }

    count = len(selected)
    up_count = sum(1 for x in selected if x["move_10"] > 0)
    down_count = sum(1 for x in selected if x["move_10"] < 0)
    up_pct = (up_count / count) * 100
    down_pct = (down_count / count) * 100

    avg_move_10 = sum(x["move_10"] for x in selected) / count
    avg_move_5 = sum(x["move_5"] for x in selected) / count
    avg_max_up = sum(x["max_up"] for x in selected) / count
    avg_max_down = sum(x["max_down"] for x in selected) / count

    summary_short = (
        f"Vzorek {count}× ({filter_desc}): "
        f"Nahoru {up_count}× ({up_pct:.0f}%) / Dolů {down_count}× ({down_pct:.0f}%) | "
        f"Prům. po 10 svíčkách: {avg_move_10:+.3f} | "
        f"Max rozptyl: +{avg_max_up:.3f} / {avg_max_down:.3f}"
    )

    prompt_summary = (
        f"Zpětný test na {len(rows)} historických svíčkách pro situaci [{filter_desc}]: "
        f"nalezeno {count} historických výskytů. "
        f"Po {horizon} svíčkách cena rostla v {up_count} případech ({up_pct:.0f} %) a klesala v {down_count} případech ({down_pct:.0f} %). "
        f"Průměrný posun po 5 svíčkách: {avg_move_5:+.3f}, po {horizon} svíčkách: {avg_move_10:+.3f}. "
        f"Průměrný maximální výkyv během {horizon} svíček: nahoru +{avg_max_up:.3f}, dolů {avg_max_down:.3f}."
    )

    return {
        "count": count,
        "up_count": up_count,
        "down_count": down_count,
        "up_pct": round(up_pct, 1),
        "down_pct": round(down_pct, 1),
        "avg_move_10": round(avg_move_10, 4),
        "avg_max_up": round(avg_max_up, 4),
        "avg_max_down": round(avg_max_down, 4),
        "filter_desc": filter_desc,
        "summary_short": summary_short,
        "prompt_summary": prompt_summary,
    }


def analyze_timeframe(
    tv: TvDatafeed | None,
    tv_interval: Interval,
    yf_interval: str,
    yf_period: str,
    label: str,
    step_seconds: int,
) -> dict:
    df, source = fetch_candles(tv, tv_interval, yf_interval, yf_period)
    if df is None or df.empty or len(df) < 55:
        return {
            "label": label,
            "error": "Data momentálně nejsou dostupná.",
            "candles": [],
            "chart_candles": [],
            "all_closed_candles": [],
            "ema20_line": [],
            "ema50_line": [],
            "bb_upper_line": [],
            "bb_lower_line": [],
            "rsi_line": [],
            "macd_line": [],
            "macd_signal_line": [],
            "macd_hist_line": [],
            "ta_markers": [],
            "backtest": None,
            "step_seconds": step_seconds,
            "source": source,
        }

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["RSI"] = calculate_rsi(df["Close"], 14)

    bb_mid = df["Close"].rolling(window=20).mean()
    bb_std = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = bb_mid + 2 * bb_std
    df["BB_Lower"] = bb_mid - 2 * bb_std

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Posledních 60 uzavřených svíček pro grafy, 20 pro tabulku a AI (-1 se ještě tvoří)
    closed_df = df.iloc[:-1]
    chart_df = closed_df.iloc[-60:]
    last_20 = closed_df.iloc[-20:]
    last = closed_df.iloc[-1]
    prev = closed_df.iloc[-2]

    backtest = backtest_current_pattern(closed_df, horizon=10)

    price = float(last["Close"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    rsi = float(last["RSI"])
    macd = float(last["MACD"])
    macd_sig = float(last["MACD_Signal"])

    support = float(closed_df["Low"].iloc[-20:].min())
    resistance = float(closed_df["High"].iloc[-20:].max())
    pattern = detect_pattern(last, prev)

    # Bodování směru (-4 až +4)
    score = 0
    score += 1 if price > ema20 else -1
    score += 1 if ema20 > ema50 else -1
    score += 1 if macd > macd_sig else -1
    if 55 < rsi < 80:
        score += 1
    elif 20 < rsi < 45:
        score -= 1

    if rsi >= 80:
        bias = "PŘEKOUPENO – Riziko korekce dolů"
        color = "#f59e0b"
        outlook = f"Cena je natažená (RSI {rsi:.1f}). Sleduj rezistenci {resistance:.3f} pro možné odmítnutí."
        direction = "NEUTRAL"
    elif rsi <= 20:
        bias = "PŘEPRODÁNO – Riziko odrazu nahoru"
        color = "#f59e0b"
        outlook = f"Cena je přeprodaná (RSI {rsi:.1f}). Sleduj support {support:.3f} pro možný odraz."
        direction = "NEUTRAL"
    elif score >= 2:
        bias = "BÝČÍ (Long) – Pravděpodobné pokračování nahoru"
        color = "#10b981"
        outlook = f"Trend drží nad EMA. Nejbližší cíl: {resistance:.3f}, invalidace pod: {ema20:.3f}."
        direction = "UP"
    elif score <= -2:
        bias = "MEDVĚDÍ (Short) – Pravděpodobné pokračování dolů"
        color = "#ef4444"
        outlook = f"Prodejci mají převahu pod EMA. Nejbližší cíl: {support:.3f}, invalidace nad: {ema20:.3f}."
        direction = "DOWN"
    else:
        bias = "NEUTRÁLNÍ / KONSOLIDACE"
        color = "#94a3b8"
        outlook = f"Trh jde do strany mezi {support:.3f} a {resistance:.3f}. Čekat na průraz."
        direction = "NEUTRAL"

    candles = []
    for idx, row in last_20.iterrows():
        is_bull = float(row["Close"]) >= float(row["Open"])
        candles.append({
            "time": format_prague_time(idx),
            "open": f"{float(row['Open']):.3f}",
            "high": f"{float(row['High']):.3f}",
            "low": f"{float(row['Low']):.3f}",
            "close": f"{float(row['Close']):.3f}",
            "rsi": f"{float(row['RSI']):.1f}",
            "type": "Býčí" if is_bull else "Medvědí",
            "is_bull": is_bull,
        })

    all_closed_candles = []
    seen_all = set()
    for idx, row in closed_df.iterrows():
        ts_int = to_chart_timestamp(idx)
        if ts_int in seen_all:
            continue
        seen_all.add(ts_int)
        all_closed_candles.append({
            "time": ts_int,
            "open": round(float(row["Open"]), 4),
            "high": round(float(row["High"]), 4),
            "low": round(float(row["Low"]), 4),
            "close": round(float(row["Close"]), 4),
        })

    chart_candles = []
    ema20_line = []
    ema50_line = []
    bb_upper_line = []
    bb_lower_line = []
    rsi_line = []
    macd_line = []
    macd_signal_line = []
    macd_hist_line = []
    ta_markers = []

    seen_ts = set()
    prev_row = None
    for idx, row in chart_df.iterrows():
        ts_int = to_chart_timestamp(idx)
        if ts_int in seen_ts:
            continue
        seen_ts.add(ts_int)

        chart_candles.append({
            "time": ts_int,
            "open": round(float(row["Open"]), 4),
            "high": round(float(row["High"]), 4),
            "low": round(float(row["Low"]), 4),
            "close": round(float(row["Close"]), 4),
        })
        ema20_line.append({"time": ts_int, "value": round(float(row["EMA20"]), 4)})
        ema50_line.append({"time": ts_int, "value": round(float(row["EMA50"]), 4)})

        if pd.notna(row["BB_Upper"]) and pd.notna(row["BB_Lower"]):
            bb_upper_line.append({"time": ts_int, "value": round(float(row["BB_Upper"]), 4)})
            bb_lower_line.append({"time": ts_int, "value": round(float(row["BB_Lower"]), 4)})

        if pd.notna(row["RSI"]):
            rsi_line.append({"time": ts_int, "value": round(float(row["RSI"]), 2)})

        if pd.notna(row["MACD"]) and pd.notna(row["MACD_Signal"]):
            hist_val = round(float(row["MACD_Hist"]), 5)
            macd_line.append({"time": ts_int, "value": round(float(row["MACD"]), 5)})
            macd_signal_line.append({"time": ts_int, "value": round(float(row["MACD_Signal"]), 5)})
            macd_hist_line.append({
                "time": ts_int,
                "value": hist_val,
                "color": "rgba(16, 185, 129, 0.55)" if hist_val >= 0 else "rgba(239, 68, 68, 0.55)",
            })

        if prev_row is not None:
            ema_cross_up = prev_row["EMA20"] <= prev_row["EMA50"] and row["EMA20"] > row["EMA50"]
            ema_cross_down = prev_row["EMA20"] >= prev_row["EMA50"] and row["EMA20"] < row["EMA50"]
            pat = detect_pattern(row, prev_row)

            if ema_cross_up:
                ta_markers.append({
                    "time": ts_int, "position": "belowBar", "color": "#38bdf8",
                    "shape": "arrowUp", "text": "EMA ↑",
                })
            elif ema_cross_down:
                ta_markers.append({
                    "time": ts_int, "position": "aboveBar", "color": "#f59e0b",
                    "shape": "arrowDown", "text": "EMA ↓",
                })
            elif "Býčí Engulfing" in pat:
                ta_markers.append({
                    "time": ts_int, "position": "belowBar", "color": "#10b981",
                    "shape": "arrowUp", "text": "Engulf",
                })
            elif "Medvědí Engulfing" in pat:
                ta_markers.append({
                    "time": ts_int, "position": "aboveBar", "color": "#ef4444",
                    "shape": "arrowDown", "text": "Engulf",
                })
            elif "Býčí Pin Bar" in pat:
                ta_markers.append({
                    "time": ts_int, "position": "belowBar", "color": "#10b981",
                    "shape": "circle", "text": "Pin ↑",
                })
            elif "Medvědí Pin Bar" in pat:
                ta_markers.append({
                    "time": ts_int, "position": "aboveBar", "color": "#ef4444",
                    "shape": "circle", "text": "Pin ↓",
                })

        prev_row = row

    return {
        "label": label,
        "source": source,
        "error": None,
        "candle_time": format_prague_time(last.name),
        "price": f"{price:.3f}",
        "price_num": round(price, 4),
        "ema20": f"{ema20:.3f}",
        "ema50": f"{ema50:.3f}",
        "rsi": f"{rsi:.1f}",
        "macd": "Býčí 🟢" if macd > macd_sig else "Medvědí 🔴",
        "support": f"{support:.3f}",
        "support_num": round(support, 4),
        "resistance": f"{resistance:.3f}",
        "resistance_num": round(resistance, 4),
        "pattern": pattern,
        "backtest": backtest,
        "bias": bias,
        "color": color,
        "outlook": outlook,
        "direction": direction,
        "candles": candles,
        "chart_candles": chart_candles,
        "all_closed_candles": all_closed_candles,
        "ema20_line": ema20_line,
        "ema50_line": ema50_line,
        "bb_upper_line": bb_upper_line,
        "bb_lower_line": bb_lower_line,
        "rsi_line": rsi_line,
        "macd_line": macd_line,
        "macd_signal_line": macd_signal_line,
        "macd_hist_line": macd_hist_line,
        "ta_markers": ta_markers,
        "step_seconds": step_seconds,
    }


def load_all_timeframes() -> tuple[dict, dict]:
    """Načte a zanalyzuje 15M i 1H timeframe."""
    try:
        tv = TvDatafeed()
    except Exception as e:
        print(f"Nepodařilo se inicializovat TvDatafeed: {e}", flush=True)
        tv = None

    m15 = analyze_timeframe(tv, Interval.in_15_minute, "15m", "1mo", "15M Timeframe (Intradenní)", 900)
    h1 = analyze_timeframe(tv, Interval.in_1_hour, "1h", "3mo", "1H Timeframe (Hlavní směr)", 3600)

    if m15.get("backtest"):
        print(f"Zpětný test 15M: {m15['backtest']['summary_short']}", flush=True)
    if h1.get("backtest"):
        print(f"Zpětný test 1H: {h1['backtest']['summary_short']}", flush=True)

    return m15, h1
