import html
import json
import os
import re
import signal
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
from tvDatafeed import Interval, TvDatafeed

HISTORY_FILE = "prediction_history.json"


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


def load_history() -> dict:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                m15_hist = data.get("m15", [])
                h1_hist = data.get("h1", [])
                print(
                    f"Načtena historie predikcí z {HISTORY_FILE}: 15M={len(m15_hist)}, 1H={len(h1_hist)} záznamů.",
                    flush=True,
                )
                return {"m15": m15_hist, "h1": h1_hist}
        except Exception as e:
            print(f"Chyba při čtení {HISTORY_FILE}: {e}", flush=True)
    else:
        print(f"Soubor {HISTORY_FILE} zatím neexistuje (první běh nebo prázdná cache).", flush=True)
    return {"m15": [], "h1": []}


def save_history(history: dict, m15: dict, h1: dict, ai_result: dict):
    now_str = datetime.now(ZoneInfo("Europe/Prague")).strftime("%d.%m. %H:%M")

    for key, tf_data in (("m15", m15), ("h1", h1)):
        if tf_data.get("error") or not tf_data.get("chart_candles"):
            continue
        ai = ai_result.get(key) or {}
        forecast = ai.get("forecast") or []
        if not forecast:
            continue

        last_candle = tf_data["chart_candles"][-1]
        anchor_ts = last_candle["time"]
        anchor_price = last_candle["close"]
        step = tf_data["step_seconds"]

        points = [{"time": anchor_ts, "value": anchor_price}]
        for idx, val in enumerate(forecast, start=1):
            points.append({"time": anchor_ts + step * idx, "value": val})

        entry = {
            "saved_at": now_str,
            "candle_time": anchor_ts,
            "candle_label": tf_data["candle_time"],
            "anchor_price": anchor_price,
            "direction": ai.get("direction", "NEUTRAL"),
            "target": ai.get("target"),
            "invalidation": ai.get("invalidation"),
            "points": points,
        }

        items = [x for x in history.get(key, []) if x.get("candle_time") != anchor_ts]
        items.append(entry)
        items.sort(key=lambda x: x.get("candle_time", 0))
        history[key] = items[-30:]

    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        print(
            f"Historie predikcí uložena do {HISTORY_FILE} "
            f"(15M={len(history.get('m15', []))}, 1H={len(history.get('h1', []))}).",
            flush=True,
        )
    except Exception as e:
        print(f"Chyba při ukládání {HISTORY_FILE}: {e}", flush=True)


def evaluate_past_prediction(history_items: list, tf_data: dict) -> dict | None:
    """Najde vhodný minulý odhad a porovná ho se skutečným vývojem svíček."""
    if tf_data.get("error") or not tf_data.get("all_closed_candles") or not history_items:
        return None

    all_candles = tf_data["all_closed_candles"]
    visible_start_ts = tf_data["chart_candles"][0]["time"]
    current_last_ts = all_candles[-1]["time"]
    step = tf_data["step_seconds"]

    candidates = [
        p for p in history_items
        if visible_start_ts <= p.get("candle_time", 0) < current_last_ts and p.get("points")
    ]
    if not candidates:
        return None

    ideal = [
        p for p in candidates
        if 4 <= round((current_last_ts - p["candle_time"]) / step) <= 10
    ]
    chosen = ideal[-1] if ideal else candidates[-1]

    anchor_ts = chosen["candle_time"]
    anchor_price = float(chosen["anchor_price"])
    direction = chosen.get("direction", "NEUTRAL")
    target = chosen.get("target")
    invalidation = chosen.get("invalidation")

    candle_by_ts = {c["time"]: c for c in all_candles}
    subsequent = [c for c in all_candles if c["time"] > anchor_ts][:10]
    if not subsequent:
        return None

    errors = []
    matched_count = 0
    for pt in chosen["points"][1:]:
        actual_c = candle_by_ts.get(pt["time"])
        if actual_c:
            errors.append(abs(actual_c["close"] - float(pt["value"])))
            matched_count += 1

    last_actual = subsequent[-1]
    actual_move = last_actual["close"] - anchor_price
    mae = (sum(errors) / len(errors)) if errors else None

    tp_hit = False
    sl_hit = False
    for c in subsequent:
        if direction == "UP":
            if target is not None and c["high"] >= target:
                tp_hit = True
            if invalidation is not None and c["low"] <= invalidation:
                sl_hit = True
        elif direction == "DOWN":
            if target is not None and c["low"] <= target:
                tp_hit = True
            if invalidation is not None and c["high"] >= invalidation:
                sl_hit = True

    if sl_hit and not tp_hit:
        verdict = "CHYBA (zasažen Stop Loss)"
        ok = False
    elif tp_hit and not sl_hit:
        verdict = "ÚSPĚCH (dosažen Cíl / TP)"
        ok = True
    elif direction == "UP":
        ok = actual_move > 0
        verdict = "ÚSPĚCH (směr nahoru vyšel)" if ok else "CHYBA (trh šel dolů proti odhadu UP)"
    elif direction == "DOWN":
        ok = actual_move < 0
        verdict = "ÚSPĚCH (směr dolů vyšel)" if ok else "CHYBA (trh šel nahoru proti odhadu DOWN)"
    else:
        ok = abs(actual_move) <= anchor_price * 0.008
        verdict = "ÚSPĚCH (trh zůstal v konsolidaci)" if ok else "CHYBA (trh se výrazně pohnul z pásma)"

    pred_end = float(chosen["points"][min(len(subsequent), len(chosen["points"]) - 1)]["value"])
    mae_str = f"{mae:.4f}" if mae is not None else "n/a"

    prompt_summary = (
        f"Odhad ze svíčky {chosen.get('candle_label', '?')} (cena {anchor_price:.3f}): "
        f"AI predikovala {direction} (TP: {target}, SL: {invalidation}, odhadovaná cena po {len(subsequent)} svíčkách: {pred_end:.3f}). "
        f"Skutečná cena: {last_actual['close']:.3f} (změna {actual_move:+.3f}), průměrná odchylka: {mae_str}. "
        f"Vyhodnocení: {verdict}."
    )

    clean_points = []
    last_t = -1
    for pt in chosen["points"]:
        t = int(pt["time"])
        if t > last_t:
            clean_points.append({"time": t, "value": round(float(pt["value"]), 4)})
            last_t = t

    return {
        "candle_label": chosen.get("candle_label", ""),
        "direction": direction,
        "verdict": verdict,
        "ok": ok,
        "actual_move": round(actual_move, 4),
        "candles_elapsed": len(subsequent),
        "matched_count": matched_count,
        "mae": round(mae, 4) if mae is not None else None,
        "points": clean_points,
        "prompt_summary": prompt_summary,
    }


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
        pat_i = detect_pattern(row_i, row_prev)
        if pat_i != target_pattern:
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
        same_ema = (row_i["Close"] > row_i["EMA20"]) == target_above_ema
        if same_ema:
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

        # Značky technických událostí v grafu (EMA křížení + klíčové svíčkové formace)
        if prev_row is not None:
            ema_cross_up = prev_row["EMA20"] <= prev_row["EMA50"] and row["EMA20"] > row["EMA50"]
            ema_cross_down = prev_row["EMA20"] >= prev_row["EMA50"] and row["EMA20"] < row["EMA50"]
            pat = detect_pattern(row, prev_row)

            if ema_cross_up:
                ta_markers.append({
                    "time": ts_int,
                    "position": "belowBar",
                    "color": "#38bdf8",
                    "shape": "arrowUp",
                    "text": "EMA ↑",
                })
            elif ema_cross_down:
                ta_markers.append({
                    "time": ts_int,
                    "position": "aboveBar",
                    "color": "#f59e0b",
                    "shape": "arrowDown",
                    "text": "EMA ↓",
                })
            elif "Býčí Engulfing" in pat:
                ta_markers.append({
                    "time": ts_int,
                    "position": "belowBar",
                    "color": "#10b981",
                    "shape": "arrowUp",
                    "text": "Engulf",
                })
            elif "Medvědí Engulfing" in pat:
                ta_markers.append({
                    "time": ts_int,
                    "position": "aboveBar",
                    "color": "#ef4444",
                    "shape": "arrowDown",
                    "text": "Engulf",
                })
            elif "Býčí Pin Bar" in pat:
                ta_markers.append({
                    "time": ts_int,
                    "position": "belowBar",
                    "color": "#10b981",
                    "shape": "circle",
                    "text": "Pin ↑",
                })
            elif "Medvědí Pin Bar" in pat:
                ta_markers.append({
                    "time": ts_int,
                    "position": "aboveBar",
                    "color": "#ef4444",
                    "shape": "circle",
                    "text": "Pin ↓",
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


def format_candles_for_prompt(candles: list) -> str:
    return "\n".join(
        f"{c['time']} | O:{c['open']} H:{c['high']} L:{c['low']} C:{c['close']} | RSI:{c['rsi']} ({c['type']})"
        for c in candles
    )


def build_ai_prompt(
    m15: dict,
    h1: dict,
    eval_m15: dict | None,
    eval_h1: dict | None,
    filename: str = "prompt.txt",
) -> str:
    """Načte šablonu promptu z externího souboru a doplní tržní data, sebereflexi i zpětný test formací."""
    reflection_lines = []
    if eval_m15:
        reflection_lines.append(f"15M: {eval_m15['prompt_summary']}")
    if eval_h1:
        reflection_lines.append(f"1H: {eval_h1['prompt_summary']}")

    reflection_block = ""
    if reflection_lines:
        reflection_block = (
            "--- AUTOMATICKÁ SEBEREFLEXE (POROVNÁNÍ TVÉHO MINULÉHO ODHADU S REALITOU) ---\n"
            + "\n".join(reflection_lines)
            + "\nPouč se z případné chyby (např. falešný průraz, příliš těsný SL, ignorování odporu) a zohledni ji v nové analýze.\n\n"
        )

    bt_lines = []
    if m15.get("backtest"):
        bt_lines.append(f"15M: {m15['backtest']['prompt_summary']}")
    if h1.get("backtest"):
        bt_lines.append(f"1H: {h1['backtest']['prompt_summary']}")

    backtest_block = ""
    if bt_lines:
        backtest_block = (
            "--- ZPĚTNÝ TEST AKTUÁLNÍCH SVÍČKOVÝCH FORMACÍ NA HISTORII FX:NGAS ---\n"
            + "\n".join(bt_lines)
            + "\nZohledni tuto historickou úspěšnost i průměrné maximální výkyvy při volbě směru, TP a SL.\n\n"
        )

    market_data = f"""{reflection_block}{backtest_block}--- 15M SOUHRN ({m15['source']}) ---
Cena: {m15['price']} | EMA20: {m15['ema20']} | EMA50: {m15['ema50']} | RSI: {m15['rsi']} | MACD: {m15['macd']}
Support: {m15['support']} | Rezistence: {m15['resistance']} | Poslední formace: {m15['pattern']}
Posledních 20 uzavřených 15M svíček (od nejstarší po nejnovější):
{format_candles_for_prompt(m15['candles'])}

--- 1H SOUHRN ({h1['source']}) ---
Cena: {h1['price']} | EMA20: {h1['ema20']} | EMA50: {h1['ema50']} | RSI: {h1['rsi']} | MACD: {h1['macd']}
Support: {h1['support']} | Rezistence: {h1['resistance']} | Poslední formace: {h1['pattern']}
Posledních 20 uzavřených 1H svíček (od nejstarší po nejnovější):
{format_candles_for_prompt(h1['candles'])}"""

    prompt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if os.path.exists(prompt_path):
        with open(prompt_path, "r", encoding="utf-8") as f:
            template = f.read().strip()
        print(f"Načten prompt ze souboru {filename}.", flush=True)
    else:
        print(f"Soubor {filename} nebyl nalezen, používám záložní prompt.", flush=True)
        template = (
            'Jsi zkušený intradenní technický analytik NGAS. Vrať výhradně platný JSON '
            's klíči "commentary", "m15" a "h1" (direction, target, invalidation, confirmation, forecast s 10 hodnotami).\n\n'
            "[[MARKET_DATA]]"
        )

    if "[[MARKET_DATA]]" in template:
        return template.replace("[[MARKET_DATA]]", market_data)
    return f"{template}\n\n{market_data}"


def sanitize_ai_levels(raw: dict | None, tf_data: dict) -> dict:
    """Ověří čísla z AI, aby graf nikdy nedostal neplatné nebo nesmyslné hodnoty."""
    if tf_data.get("error"):
        return {"direction": "NEUTRAL", "target": None, "invalidation": None, "confirmation": None, "forecast": []}

    price = tf_data["price_num"]
    low_bound = price * 0.75
    high_bound = price * 1.25

    def valid_num(val):
        try:
            num = float(val)
            if low_bound <= num <= high_bound:
                return round(num, 4)
        except (TypeError, ValueError):
            pass
        return None

    raw = raw if isinstance(raw, dict) else {}
    direction = str(raw.get("direction", tf_data["direction"])).upper()
    if direction not in {"UP", "DOWN", "NEUTRAL"}:
        direction = tf_data["direction"]

    target = valid_num(raw.get("target"))
    invalidation = valid_num(raw.get("invalidation"))
    confirmation = valid_num(raw.get("confirmation"))

    raw_forecast = raw.get("forecast", [])
    forecast = []
    if isinstance(raw_forecast, list):
        for item in raw_forecast[:10]:
            num = valid_num(item)
            if num is not None:
                forecast.append(num)

    if target is None:
        target = tf_data["resistance_num"] if direction == "UP" else tf_data["support_num"]
    if invalidation is None:
        invalidation = tf_data["support_num"] if direction == "UP" else tf_data["resistance_num"]

    return {
        "direction": direction,
        "target": target,
        "invalidation": invalidation,
        "confirmation": confirmation,
        "forecast": forecast,
    }


def log_ai_prediction(ai_result: dict, raw_commentary: str):
    """Vypíše novou AI predikci přehledně do logu GitHub Actions."""
    print(f"=== NOVÁ AI PREDIKCE ({ai_result.get('model_used', '?')}) ===", flush=True)
    for label, key in (("15M", "m15"), ("1H", "h1")):
        d = ai_result.get(key, {})
        print(
            f"[{label}] Směr: {d.get('direction')} | TP: {d.get('target')} | "
            f"SL: {d.get('invalidation')} | Potvrzení: {d.get('confirmation')}",
            flush=True,
        )
        print(f"[{label}] Forecast (+10 svíček): {d.get('forecast')}", flush=True)
    print(f"Komentář: {raw_commentary}", flush=True)
    print("========================================", flush=True)


def get_ai_analysis(m15: dict, h1: dict, eval_m15: dict | None, eval_h1: dict | None) -> dict:
    """Vrátí textový komentář, použitý model i strukturované hladiny a projekci pro graf."""
    fallback = {
        "commentary": "",
        "model_used": "Nedostupný",
        "m15": sanitize_ai_levels(None, m15),
        "h1": sanitize_ai_levels(None, h1),
    }

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        fallback["commentary"] = "AI komentář není aktivní – chybí tajný klíč GEMINI_API_KEY v GitHub Secrets."
        return fallback

    if m15.get("error") or h1.get("error"):
        fallback["commentary"] = "AI komentář nebyl vygenerován, protože chybí aktuální tržní data."
        return fallback

    prompt = build_ai_prompt(m15, h1, eval_m15, eval_h1)

    models_to_try = [
        (
            "gemini-3.8-flash",
            "gemini-3.8-flash (MEDIUM)",
            {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "MEDIUM"},
            },
        ),
        (
            "gemini-3.8-flash",
            "gemini-3.8-flash (LOW)",
            {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        ),
        (
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite (záloha)",
            {"responseMimeType": "application/json"},
        ),
    ]

    last_error = "Neznámá chyba"
    for attempt, (model_name, model_label, gen_config) in enumerate(models_to_try, start=1):
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }

        try:
            print(f"Pokus {attempt}: Volám {model_label} (JSON mód)...", flush=True)
            resp = requests.post(url, json=payload, timeout=(10, 90))
            print(f"HTTP status ({model_label}): {resp.status_code}", flush=True)

            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()
                    parsed = json.loads(raw_text)

                    commentary = str(parsed.get("commentary", "")).strip()
                    safe_text = html.escape(commentary)
                    safe_text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe_text)
                    safe_text = safe_text.replace("\n", "<br>")

                    result = {
                        "commentary": safe_text or "AI nevrátila textový komentář.",
                        "model_used": model_label,
                        "m15": sanitize_ai_levels(parsed.get("m15"), m15),
                        "h1": sanitize_ai_levels(parsed.get("h1"), h1),
                    }
                    log_ai_prediction(result, commentary)
                    return result

            last_error = f"HTTP {resp.status_code} ({model_label}): {resp.text[:200]}"
            print(f"Gemini chyba: {last_error}", flush=True)
        except Exception as e:
            last_error = f"{model_label}: {e}"
            print(f"Gemini AI výjimka: {last_error}", flush=True)

        time.sleep(3)

    fallback["commentary"] = f"AI komentář je dočasně nedostupný: {html.escape(last_error)}"
    return fallback


def render_card(data: dict) -> str:
    if data.get("error"):
        return f'<div class="card"><h2>{data["label"]}</h2><p>{data["error"]}</p></div>'

    bt = data.get("backtest")
    bt_html = ""
    if bt:
        bt_html = (
            f'<div class="backtest-box">'
            f'<strong>📊 Zpětný test formace (10 svíček):</strong> {html.escape(bt["summary_short"])}'
            f'</div>'
        )

    return f"""
    <div class="card" style="border-top: 4px solid {data['color']};">
      <div class="card-header">
        <div>
          <h2>{data['label']}</h2>
          <div class="source">Zdroj: {data['source']}</div>
        </div>
        <span class="time">Svíčka: {data['candle_time']}</span>
      </div>
      <div class="badge" style="background: {data['color']}22; color: {data['color']}; border: 1px solid {data['color']};">
        {data['bias']}
      </div>
      <p class="outlook">{data['outlook']}</p>
      <div class="grid-metrics">
        <div><span>Close cena</span><strong>{data['price']}</strong></div>
        <div><span>RSI (14)</span><strong>{data['rsi']}</strong></div>
        <div><span>EMA 20 / 50</span><strong>{data['ema20']} / {data['ema50']}</strong></div>
        <div><span>MACD</span><strong>{data['macd']}</strong></div>
        <div><span>Support</span><strong>{data['support']}</strong></div>
        <div><span>Rezistence</span><strong>{data['resistance']}</strong></div>
      </div>
      <div class="pattern"><strong>Poslední formace:</strong> {data['pattern']}</div>
      {bt_html}
    </div>
    """


def render_candles_table(data: dict) -> str:
    if not data.get("candles"):
        return ""

    rows = []
    for c in reversed(data["candles"]):
        cls = "bull" if c["is_bull"] else "bear"
        icon = "🟩" if c["is_bull"] else "🟥"
        rows.append(f"""
        <tr>
          <td>{c['time']}</td>
          <td>{c['open']}</td>
          <td>{c['high']}</td>
          <td>{c['low']}</td>
          <td class="{cls}"><strong>{c['close']}</strong></td>
          <td>{c['rsi']}</td>
          <td>{icon}</td>
        </tr>
        """)

    return f"""
    <div class="card table-card">
      <h3>{data['label']} – Posledních 20 svíček</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Čas</th>
              <th>Open</th>
              <th>High</th>
              <th>Low</th>
              <th>Close</th>
              <th>RSI</th>
              <th>Směr</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
    </div>
    """


def build_html():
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

    history = load_history()
    eval_m15 = evaluate_past_prediction(history.get("m15", []), m15)
    eval_h1 = evaluate_past_prediction(history.get("h1", []), h1)

    if eval_m15:
        print(f"Sebereflexe 15M: {eval_m15['prompt_summary']}", flush=True)
    else:
        print("Sebereflexe 15M: Zatím chybí starší uzavřená svíčka k porovnání.", flush=True)

    if eval_h1:
        print(f"Sebereflexe 1H: {eval_h1['prompt_summary']}", flush=True)
    else:
        print("Sebereflexe 1H: Zatím chybí starší uzavřená svíčka k porovnání.", flush=True)

    ai_result = get_ai_analysis(m15, h1, eval_m15, eval_h1)
    save_history(history, m15, h1, ai_result)

    if m15.get("direction") == "UP" and h1.get("direction") == "UP":
        summary = "🟢 SILNÁ SHODA NAHORU – Oba timeframe (15m i 1H) potvrzují býčí trend."
        sum_color = "#10b981"
    elif m15.get("direction") == "DOWN" and h1.get("direction") == "DOWN":
        summary = "🔴 SILNÁ SHODA DOLŮ – Oba timeframe (15m i 1H) potvrzují medvědí trend."
        sum_color = "#ef4444"
    else:
        summary = "🟡 SMÍŠENÉ SIGNÁLY – 15m a 1H nejsou ve shodě. Vyšší riziko falešných pohybů."
        sum_color = "#f59e0b"

    chart_payload = {
        "m15": {
            "candles": m15.get("chart_candles", []),
            "ema20": m15.get("ema20_line", []),
            "ema50": m15.get("ema50_line", []),
            "bb_upper": m15.get("bb_upper_line", []),
            "bb_lower": m15.get("bb_lower_line", []),
            "rsi": m15.get("rsi_line", []),
            "macd": m15.get("macd_line", []),
            "macd_signal": m15.get("macd_signal_line", []),
            "macd_hist": m15.get("macd_hist_line", []),
            "markers": m15.get("ta_markers", []),
            "support": m15.get("support_num"),
            "resistance": m15.get("resistance_num"),
            "bias": m15.get("bias", ""),
            "step": m15.get("step_seconds", 900),
            "ai": ai_result["m15"],
            "prev": eval_m15,
            "source": m15.get("source", ""),
        },
        "h1": {
            "candles": h1.get("chart_candles", []),
            "ema20": h1.get("ema20_line", []),
            "ema50": h1.get("ema50_line", []),
            "bb_upper": h1.get("bb_upper_line", []),
            "bb_lower": h1.get("bb_lower_line", []),
            "rsi": h1.get("rsi_line", []),
            "macd": h1.get("macd_line", []),
            "macd_signal": h1.get("macd_signal_line", []),
            "macd_hist": h1.get("macd_hist_line", []),
            "markers": h1.get("ta_markers", []),
            "support": h1.get("support_num"),
            "resistance": h1.get("resistance_num"),
            "bias": h1.get("bias", ""),
            "step": h1.get("step_seconds", 3600),
            "ai": ai_result["h1"],
            "prev": eval_h1,
            "source": h1.get("source", ""),
        },
    }
    chart_json = json.dumps(chart_payload).replace("</", "<\\/")

    now_str = datetime.now(ZoneInfo("Europe/Prague")).strftime("%d.%m.%Y %H:%M:%S CET")
    model_badge_text = html.escape(ai_result.get("model_used", "Gemini"))

    html_output = f"""<!DOCTYPE html>
<html lang="cs">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="refresh" content="300" />
  <title>NGAS AI Robot – FX:NGAS (15m & 1H)</title>
  <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; }}
    h1 {{ margin: 0; font-size: 1.6rem; }}
    h3 {{ margin: 0 0 12px 0; font-size: 1.05rem; color: #f8fafc; }}
    .updated {{ color: #94a3b8; font-size: 0.9rem; }}
    .summary {{ padding: 14px 18px; border-radius: 10px; background: #1e293b; border-left: 5px solid {sum_color}; margin-bottom: 20px; font-weight: 600; }}
    .ai-box {{ background: #1e293b; border-radius: 12px; padding: 20px; border-left: 5px solid #8b5cf6; margin-bottom: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.3); }}
    .ai-box-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
    .ai-box h2 {{ margin: 0; font-size: 1.15rem; color: #c4b5fd; }}
    .model-badge {{ background: #8b5cf622; color: #c4b5fd; border: 1px solid #8b5cf666; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
    .ai-box p {{ margin: 0; line-height: 1.65; color: #e2e8f0; }}

    .ai-chart-card {{ background: #1e293b; border-radius: 12px; padding: 18px; border: 1px solid #334155; margin-bottom: 24px; box-shadow: 0 4px 15px rgba(0,0,0,0.3); }}
    .ai-chart-top {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }}
    .ai-chart-top h2 {{ margin: 0; font-size: 1.15rem; color: #f8fafc; }}
    .tf-buttons {{ display: flex; gap: 8px; }}
    .tf-btn {{ background: #0f172a; color: #cbd5e1; border: 1px solid #334155; padding: 7px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem; }}
    .tf-btn.active {{ background: #8b5cf6; color: #ffffff; border-color: #8b5cf6; }}
    .tf-btn.ta-active {{ background: #0ea5e9; color: #ffffff; border-color: #0ea5e9; }}
    .ai-levels-bar {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; font-size: 0.85rem; }}
    .lvl-pill {{ background: #0f172a; padding: 6px 10px; border-radius: 6px; border: 1px solid #334155; }}
    .prev-check {{ background: #0f172a; border-left: 4px solid #ec4899; padding: 10px 12px; border-radius: 6px; font-size: 0.85rem; color: #e2e8f0; margin-bottom: 10px; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; color: #94a3b8; margin-bottom: 10px; }}
    .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
    #ai-chart-container {{ width: 100%; height: 420px; border-radius: 8px; overflow: hidden; }}

    .ta-sublabel {{ font-size: 0.78rem; color: #94a3b8; margin: 10px 0 4px 2px; font-weight: 600; }}
    #ta-main-container {{ width: 100%; height: 340px; border-radius: 8px; overflow: hidden; }}
    #ta-rsi-container {{ width: 100%; height: 140px; border-radius: 8px; overflow: hidden; }}
    #ta-macd-container {{ width: 100%; height: 150px; border-radius: 8px; overflow: hidden; }}

    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px; margin-bottom: 24px; }}
    .card {{ background: #1e293b; border-radius: 12px; padding: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.3); }}
    .card-header {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px; }}
    .card-header h2 {{ margin: 0; font-size: 1.2rem; }}
    .source {{ font-size: 0.78rem; color: #38bdf8; margin-top: 3px; }}
    .time {{ font-size: 0.85rem; color: #94a3b8; }}
    .badge {{ display: inline-block; padding: 6px 12px; border-radius: 6px; font-weight: 700; font-size: 0.9rem; margin-bottom: 12px; }}
    .outlook {{ color: #cbd5e1; line-height: 1.5; margin-top: 0; }}
    .grid-metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 16px 0; }}
    .grid-metrics div {{ background: #0f172a; padding: 10px; border-radius: 8px; }}
    .grid-metrics span {{ display: block; font-size: 0.75rem; color: #94a3b8; }}
    .grid-metrics strong {{ font-size: 1rem; }}
    .pattern {{ font-size: 0.9rem; color: #cbd5e1; padding-top: 10px; border-top: 1px solid #334155; }}
    .backtest-box {{ margin-top: 10px; padding: 10px 12px; background: #0f172a; border-left: 3px solid #38bdf8; border-radius: 6px; font-size: 0.83rem; color: #cbd5e1; line-height: 1.45; }}
    .chart-box {{ height: 500px; border-radius: 12px; overflow: hidden; border: 1px solid #334155; margin-bottom: 24px; }}
    .section-title {{ margin: 0 0 10px 0; font-size: 1.1rem; color: #cbd5e1; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ padding: 8px 6px; text-align: right; border-bottom: 1px solid #334155; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #94a3b8; font-weight: 600; }}
    .bull {{ color: #10b981; }}
    .bear {{ color: #ef4444; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🔥 NGAS AI Robot – FX:NGAS</h1>
      <div class="updated">Poslední aktualizace: {now_str} (auto-refresh 5 min)</div>
    </header>

    <div class="summary">{summary}</div>

    <div class="ai-box">
      <div class="ai-box-header">
        <h2>🤖 AI Analytik (Gemini) – Vyhodnocení posledních 20 svíček</h2>
        <span class="model-badge">Model: {model_badge_text}</span>
      </div>
      <p>{ai_result['commentary']}</p>
    </div>

    <div class="ai-chart-card">
      <div class="ai-chart-top">
        <h2>📈 AI Projekční graf (FX:NGAS + výhled 10 svíček vs. minulý odhad)</h2>
        <div class="tf-buttons">
          <button id="btn-m15" class="tf-btn active" onclick="renderAiChart('m15')">15M Timeframe</button>
          <button id="btn-h1" class="tf-btn" onclick="renderAiChart('h1')">1H Timeframe</button>
        </div>
      </div>
      <div id="ai-levels-bar" class="ai-levels-bar"></div>
      <div id="prev-check-box" class="prev-check"></div>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8;"></i> EMA 20</span>
        <span><i class="dot" style="background:#f59e0b;"></i> EMA 50</span>
        <span><i class="dot" style="background:#a855f7;"></i> Nová AI Projekce (+10 svíček)</span>
        <span><i class="dot" style="background:#ec4899;"></i> Minulý AI odhad (vs. realita)</span>
        <span><i class="dot" style="background:#10b981;"></i> AI Cíl (TP)</span>
        <span><i class="dot" style="background:#ef4444;"></i> AI Invalidace (SL)</span>
        <span><i class="dot" style="background:#06b6d4;"></i> Potvrzení směru</span>
      </div>
      <div id="ai-chart-container"></div>
    </div>

    <div class="cards">
      {render_card(m15)}
      {render_card(h1)}
    </div>

    <div class="ai-chart-card">
      <div class="ai-chart-top">
        <h2>📐 Technická analýza – Bollinger Bands, EMA, S/R, RSI & MACD</h2>
        <div class="tf-buttons">
          <button id="btn-ta-m15" class="tf-btn ta-active" onclick="renderTaChart('m15')">15M Timeframe</button>
          <button id="btn-ta-h1" class="tf-btn" onclick="renderTaChart('h1')">1H Timeframe</button>
        </div>
      </div>
      <div id="ta-levels-bar" class="ai-levels-bar"></div>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8;"></i> EMA 20</span>
        <span><i class="dot" style="background:#f59e0b;"></i> EMA 50</span>
        <span><i class="dot" style="background:#64748b;"></i> Bollinger Bands (20, 2)</span>
        <span><i class="dot" style="background:#10b981;"></i> Support (20 svíček)</span>
        <span><i class="dot" style="background:#ef4444;"></i> Rezistence (20 svíček)</span>
      </div>
      <div id="ta-main-container"></div>
      <div class="ta-sublabel">RSI (14) – Hranice překoupeno (80) / střed (50) / přeprodáno (20)</div>
      <div id="ta-rsi-container"></div>
      <div class="ta-sublabel">MACD (12, 26, 9) – Modrá: MACD | Oranžová: Signal | Histogram</div>
      <div id="ta-macd-container"></div>
    </div>

    <h3 class="section-title">📊 Živý TradingView graf (FX:NGAS)</h3>
    <div class="chart-box">
      <div class="tradingview-widget-container" style="height:100%;width:100%">
        <div class="tradingview-widget-container__widget" style="height:100%;width:100%"></div>
        <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
        {{
          "autosize": true,
          "symbol": "FX:NGAS",
          "interval": "15",
          "timezone": "Europe/Prague",
          "theme": "dark",
          "style": "1",
          "locale": "cs",
          "hide_top_toolbar": false,
          "allow_symbol_change": true,
          "studies": ["STD;EMA", "STD;RSI"],
          "support_host": "https://www.tradingview.com"
        }}
        </script>
      </div>
    </div>

    <div class="cards">
      {render_candles_table(m15)}
      {render_candles_table(h1)}
    </div>
  </div>

  <script>
    const CHART_DATA = {chart_json};

    // ===== 1. AI PROJEKČNÍ GRAF =====
    const container = document.getElementById("ai-chart-container");

    const chart = LightweightCharts.createChart(container, {{
      width: container.clientWidth,
      height: 420,
      layout: {{
        background: {{ type: "solid", color: "#0f172a" }},
        textColor: "#cbd5e1",
      }},
      grid: {{
        vertLines: {{ color: "#1e293b" }},
        horzLines: {{ color: "#1e293b" }},
      }},
      crosshair: {{
        mode: LightweightCharts.CrosshairMode.Normal,
      }},
      rightPriceScale: {{
        borderColor: "#334155",
      }},
      timeScale: {{
        borderColor: "#334155",
        timeVisible: true,
        secondsVisible: false,
      }},
    }});

    const candleSeries = chart.addCandlestickSeries({{
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    }});

    const ema20Series = chart.addLineSeries({{
      color: "#38bdf8",
      lineWidth: 1.5,
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    const ema50Series = chart.addLineSeries({{
      color: "#f59e0b",
      lineWidth: 1.5,
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    const prevForecastSeries = chart.addLineSeries({{
      color: "#ec4899",
      lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.LargeDashed,
      priceLineVisible: false,
      lastValueVisible: false,
      title: "Minulý odhad",
    }});

    const forecastSeries = chart.addLineSeries({{
      color: "#a855f7",
      lineWidth: 3,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: true,
      title: "AI Výhled",
    }});

    let activePriceLines = [];

    function clearPriceLines() {{
      activePriceLines.forEach(line => candleSeries.removePriceLine(line));
      activePriceLines = [];
    }}

    function renderAiChart(tf) {{
      document.getElementById("btn-m15").classList.toggle("active", tf === "m15");
      document.getElementById("btn-h1").classList.toggle("active", tf === "h1");

      const data = CHART_DATA[tf];
      if (!data || !data.candles.length) {{
        return;
      }}

      clearPriceLines();
      candleSeries.setData(data.candles);
      ema20Series.setData(data.ema20);
      ema50Series.setData(data.ema50);

      const prev = data.prev;
      const prevBox = document.getElementById("prev-check-box");
      if (prev && prev.points && prev.points.length) {{
        prevForecastSeries.setData(prev.points);
        const icon = prev.ok ? "✅" : "❌";
        const moveSign = prev.actual_move >= 0 ? "+" : "";
        const maeText = prev.mae !== null ? ` | Prům. odchylka: <strong>${{prev.mae.toFixed(4)}}</strong>` : "";
        prevBox.innerHTML =
          `${{icon}} <strong>Zpětná kontrola (odhad z ${{prev.candle_label}}):</strong> ` +
          `AI čekala <strong>${{prev.direction}}</strong> → realita po ${{prev.candles_elapsed}} svíčkách: ` +
          `<strong>${{moveSign}}${{prev.actual_move.toFixed(3)}}</strong> (${{prev.verdict}})${{maeText}}`;
      }} else {{
        prevForecastSeries.setData([]);
        prevBox.innerHTML =
          "🕒 <strong>Zpětná kontrola:</strong> Zatím se čeká na uzavření další svíčky od uloženého odhadu — po dalším běhu se zde i v grafu ukáže porovnání s realitou.";
      }}

      const ai = data.ai || {{}};
      const lastCandle = data.candles[data.candles.length - 1];
      const forecastPoints = [];

      if (ai.forecast && ai.forecast.length) {{
        forecastPoints.push({{ time: lastCandle.time, value: lastCandle.close }});
        ai.forecast.forEach((val, idx) => {{
          forecastPoints.push({{
            time: lastCandle.time + data.step * (idx + 1),
            value: val,
          }});
        }});
      }}
      forecastSeries.setData(forecastPoints);

      const pills = [];
      const dirLabel = ai.direction === "UP" ? "🟢 BÝČÍ" : ai.direction === "DOWN" ? "🔴 MEDVĚDÍ" : "🟡 NEUTRÁLNÍ";
      pills.push(`<div class="lvl-pill">AI Směr: <strong>${{dirLabel}}</strong></div>`);

      if (ai.target !== null && ai.target !== undefined) {{
        activePriceLines.push(candleSeries.createPriceLine({{
          price: ai.target,
          color: "#10b981",
          lineWidth: 2,
          lineStyle: LightweightCharts.LineStyle.Dotted,
          axisLabelVisible: true,
          title: "AI Cíl (TP)",
        }}));
        pills.push(`<div class="lvl-pill" style="color:#10b981;">Cíl (TP): <strong>${{ai.target.toFixed(3)}}</strong></div>`);
      }}

      if (ai.confirmation !== null && ai.confirmation !== undefined) {{
        activePriceLines.push(candleSeries.createPriceLine({{
          price: ai.confirmation,
          color: "#06b6d4",
          lineWidth: 1,
          lineStyle: LightweightCharts.LineStyle.Dashed,
          axisLabelVisible: true,
          title: "Potvrzení",
        }}));
        pills.push(`<div class="lvl-pill" style="color:#06b6d4;">Potvrzení: <strong>${{ai.confirmation.toFixed(3)}}</strong></div>`);
      }}

      if (ai.invalidation !== null && ai.invalidation !== undefined) {{
        activePriceLines.push(candleSeries.createPriceLine({{
          price: ai.invalidation,
          color: "#ef4444",
          lineWidth: 2,
          lineStyle: LightweightCharts.LineStyle.Dotted,
          axisLabelVisible: true,
          title: "Invalidace (SL)",
        }}));
        pills.push(`<div class="lvl-pill" style="color:#ef4444;">Invalidace (SL): <strong>${{ai.invalidation.toFixed(3)}}</strong></div>`);
      }}

      document.getElementById("ai-levels-bar").innerHTML = pills.join("");
      chart.timeScale().fitContent();
    }}

    // ===== 2. GRAF TECHNICKÉ ANALÝZY (CENA + BB/EMA/SR + RSI + MACD) =====
    const taMainEl = document.getElementById("ta-main-container");
    const taRsiEl = document.getElementById("ta-rsi-container");
    const taMacdEl = document.getElementById("ta-macd-container");

    function createBaseChart(el, height, showTimeAxis) {{
      return LightweightCharts.createChart(el, {{
        width: el.clientWidth,
        height: height,
        layout: {{
          background: {{ type: "solid", color: "#0f172a" }},
          textColor: "#cbd5e1",
        }},
        grid: {{
          vertLines: {{ color: "#1e293b" }},
          horzLines: {{ color: "#1e293b" }},
        }},
        crosshair: {{
          mode: LightweightCharts.CrosshairMode.Normal,
        }},
        rightPriceScale: {{
          borderColor: "#334155",
          minimumWidth: 68,
        }},
        timeScale: {{
          borderColor: "#334155",
          visible: showTimeAxis,
          timeVisible: true,
          secondsVisible: false,
        }},
      }});
    }}

    const taMainChart = createBaseChart(taMainEl, 340, false);
    const taRsiChart = createBaseChart(taRsiEl, 140, false);
    const taMacdChart = createBaseChart(taMacdEl, 150, true);

    const taCandleSeries = taMainChart.addCandlestickSeries({{
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    }});

    const taBbUpper = taMainChart.addLineSeries({{
      color: "rgba(148, 163, 184, 0.55)",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    const taBbLower = taMainChart.addLineSeries({{
      color: "rgba(148, 163, 184, 0.55)",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    const taEma20 = taMainChart.addLineSeries({{
      color: "#38bdf8",
      lineWidth: 1.5,
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    const taEma50 = taMainChart.addLineSeries({{
      color: "#f59e0b",
      lineWidth: 1.5,
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    const taRsiSeries = taRsiChart.addLineSeries({{
      color: "#c084fc",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: true,
    }});

    taRsiSeries.createPriceLine({{
      price: 80,
      color: "#ef4444",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: "80",
    }});
    taRsiSeries.createPriceLine({{
      price: 50,
      color: "#475569",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted,
      axisLabelVisible: false,
    }});
    taRsiSeries.createPriceLine({{
      price: 20,
      color: "#10b981",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: "20",
    }});

    const taMacdHist = taMacdChart.addHistogramSeries({{
      priceFormat: {{ type: "price", precision: 4, minMove: 0.0001 }},
      priceLineVisible: false,
      lastValueVisible: false,
    }});
    const taMacdLine = taMacdChart.addLineSeries({{
      color: "#38bdf8",
      lineWidth: 1.5,
      priceFormat: {{ type: "price", precision: 4, minMove: 0.0001 }},
      priceLineVisible: false,
      lastValueVisible: false,
    }});
    const taMacdSignal = taMacdChart.addLineSeries({{
      color: "#f59e0b",
      lineWidth: 1.5,
      priceFormat: {{ type: "price", precision: 4, minMove: 0.0001 }},
      priceLineVisible: false,
      lastValueVisible: false,
    }});

    // Synchronizace posunu a zoomu mezi všemi 3 TA panely
    const taCharts = [taMainChart, taRsiChart, taMacdChart];
    let isSyncingTa = false;
    taCharts.forEach((srcChart) => {{
      srcChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {{
        if (isSyncingTa || !range) return;
        isSyncingTa = true;
        taCharts.forEach((dstChart) => {{
          if (dstChart !== srcChart) {{
            dstChart.timeScale().setVisibleLogicalRange(range);
          }}
        }});
        isSyncingTa = false;
      }});
    }});

    let activeTaLines = [];

    function renderTaChart(tf) {{
      document.getElementById("btn-ta-m15").classList.toggle("ta-active", tf === "m15");
      document.getElementById("btn-ta-h1").classList.toggle("ta-active", tf === "h1");

      const data = CHART_DATA[tf];
      if (!data || !data.candles.length) {{
        return;
      }}

      activeTaLines.forEach(line => taCandleSeries.removePriceLine(line));
      activeTaLines = [];

      taCandleSeries.setData(data.candles);
      taEma20.setData(data.ema20);
      taEma50.setData(data.ema50);
      taBbUpper.setData(data.bb_upper || []);
      taBbLower.setData(data.bb_lower || []);
      taCandleSeries.setMarkers(data.markers || []);

      taRsiSeries.setData(data.rsi || []);
      taMacdHist.setData(data.macd_hist || []);
      taMacdLine.setData(data.macd || []);
      taMacdSignal.setData(data.macd_signal || []);

      const pills = [];
      if (data.bias) {{
        pills.push(`<div class="lvl-pill">TA Verdikt: <strong>${{data.bias}}</strong></div>`);
      }}
      if (data.support !== null && data.support !== undefined) {{
        activeTaLines.push(taCandleSeries.createPriceLine({{
          price: data.support,
          color: "#10b981",
          lineWidth: 1.5,
          lineStyle: LightweightCharts.LineStyle.Dotted,
          axisLabelVisible: true,
          title: "Support",
        }}));
        pills.push(`<div class="lvl-pill" style="color:#10b981;">Support: <strong>${{data.support.toFixed(3)}}</strong></div>`);
      }}
      if (data.resistance !== null && data.resistance !== undefined) {{
        activeTaLines.push(taCandleSeries.createPriceLine({{
          price: data.resistance,
          color: "#ef4444",
          lineWidth: 1.5,
          lineStyle: LightweightCharts.LineStyle.Dotted,
          axisLabelVisible: true,
          title: "Rezistence",
        }}));
        pills.push(`<div class="lvl-pill" style="color:#ef4444;">Rezistence: <strong>${{data.resistance.toFixed(3)}}</strong></div>`);
      }}

      document.getElementById("ta-levels-bar").innerHTML = pills.join("");
      taMainChart.timeScale().fitContent();
    }}

    window.addEventListener("resize", () => {{
      chart.applyOptions({{ width: container.clientWidth }});
      taMainChart.applyOptions({{ width: taMainEl.clientWidth }});
      taRsiChart.applyOptions({{ width: taRsiEl.clientWidth }});
      taMacdChart.applyOptions({{ width: taMacdEl.clientWidth }});
    }});

    renderAiChart("m15");
    renderTaChart("m15");
  </script>
</body>
</html>
"""
    os.makedirs("dist", exist_ok=True)
    with open("dist/index.html", "w", encoding="utf-8") as f:
        f.write(html_output)


if __name__ == "__main__":
    build_html()
    print("HTML uloženo, ukončuji.", flush=True)
    os._exit(0)
