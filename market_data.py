import html
import json
import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

HISTORY_FILE = "prediction_history.json"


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


def _format_candles_for_prompt(candles: list) -> str:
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
    now_str = datetime.now(ZoneInfo("Europe/Prague")).strftime("%d.%m.%Y %H:%M CET")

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

    market_data = f"""Aktuální čas analýzy: {now_str}

{reflection_block}{backtest_block}--- 15M SOUHRN ({m15['source']}) ---
Cena: {m15['price']} | EMA20: {m15['ema20']} | EMA50: {m15['ema50']} | RSI: {m15['rsi']} | MACD: {m15['macd']}
Support: {m15['support']} | Rezistence: {m15['resistance']} | Poslední formace: {m15['pattern']}
Posledních 20 uzavřených 15M svíček (od nejstarší po nejnovější):
{_format_candles_for_prompt(m15['candles'])}

--- 1H SOUHRN ({h1['source']}) ---
Cena: {h1['price']} | EMA20: {h1['ema20']} | EMA50: {h1['ema50']} | RSI: {h1['rsi']} | MACD: {h1['macd']}
Support: {h1['support']} | Rezistence: {h1['resistance']} | Poslední formace: {h1['pattern']}
Posledních 20 uzavřených 1H svíček (od nejstarší po nejnovější):
{_format_candles_for_prompt(h1['candles'])}"""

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


def _extract_json_object(raw_text: str) -> dict:
    """Bezpečně vytáhne JSON objekt i tehdy, když model přidá text kolem (např. při Google Search)."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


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

    # Kaskáda: 3.8-flash (MEDIUM + Google Search) -> 3.8-flash (LOW, čistý JSON) -> 3.5-flash-lite (záloha)
    models_to_try = [
        (
            "gemini-3.8-flash",
            "gemini-3.8-flash (MEDIUM + Search)",
            {"thinkingConfig": {"thinkingLevel": "MEDIUM"}},
            [{"google_search": {}}],
        ),
        (
            "gemini-3.8-flash",
            "gemini-3.8-flash (LOW)",
            {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
            None,
        ),
        (
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite (záloha)",
            {"responseMimeType": "application/json"},
            None,
        ),
    ]

    last_error = "Neznámá chyba"
    for attempt, (model_name, model_label, gen_config, tools) in enumerate(models_to_try, start=1):
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        if tools:
            payload["tools"] = tools

        try:
            print(f"Pokus {attempt}: Volám {model_label}...", flush=True)
            resp = requests.post(url, json=payload, timeout=(10, 90))
            print(f"HTTP status ({model_label}): {resp.status_code}", flush=True)

            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    parsed = _extract_json_object(raw_text)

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
