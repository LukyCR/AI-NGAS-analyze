import html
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


def format_prague_time(ts) -> str:
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("Europe/Prague").strftime("%d.%m. %H:%M")


def fetch_candles(tv: TvDatafeed | None, tv_interval: Interval, yf_interval: str, yf_period: str):
    """Primárně stahuje FX:NGAS z TradingView (max 10s), při záseku přepne na Yahoo NG=F."""
    if tv is not None:
        try:
            print(f"Stahuji TradingView FX:NGAS ({yf_interval})...", flush=True)
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(10)
            df = tv.get_hist(
                symbol="NGAS",
                exchange="FX",
                interval=tv_interval,
                n_bars=120,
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
                print("TradingView OK.", flush=True)
                return df, "TradingView (FX:NGAS)"
        except Exception as e:
            signal.alarm(0)
            print(f"TradingView selhal/vypršel limit: {e}", flush=True)

    print(f"Přepínám na záložní Yahoo Finance NG=F ({yf_interval})...", flush=True)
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


def analyze_timeframe(
    tv: TvDatafeed | None,
    tv_interval: Interval,
    yf_interval: str,
    yf_period: str,
    label: str,
) -> dict:
    df, source = fetch_candles(tv, tv_interval, yf_interval, yf_period)
    if df is None or df.empty or len(df) < 55:
        return {"label": label, "error": "Data momentálně nejsou dostupná.", "candles": [], "source": source}

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["RSI"] = calculate_rsi(df["Close"], 14)

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Posledních 10 plně uzavřených svíček (-1 se aktuálně tvoří)
    last_10 = df.iloc[-11:-1]
    last = df.iloc[-2]
    prev = df.iloc[-3]

    price = float(last["Close"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    rsi = float(last["RSI"])
    macd = float(last["MACD"])
    macd_sig = float(last["MACD_Signal"])

    support = float(df["Low"].iloc[-22:-2].min())
    resistance = float(df["High"].iloc[-22:-2].max())
    pattern = detect_pattern(last, prev)

    # Bodování směru (-4 až +4)
    score = 0
    score += 1 if price > ema20 else -1
    score += 1 if ema20 > ema50 else -1
    score += 1 if macd > macd_sig else -1
    if 55 < rsi < 70:
        score += 1
    elif 30 < rsi < 45:
        score -= 1

    if rsi >= 72:
        bias = "PŘEKOUPENO – Riziko korekce dolů"
        color = "#f59e0b"
        outlook = f"Cena je natažená (RSI {rsi:.1f}). Sleduj rezistenci {resistance:.3f} pro možné odmítnutí."
        direction = "NEUTRAL"
    elif rsi <= 28:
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
    for idx, row in last_10.iterrows():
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

    return {
        "label": label,
        "source": source,
        "error": None,
        "candle_time": format_prague_time(last.name),
        "price": f"{price:.3f}",
        "ema20": f"{ema20:.3f}",
        "ema50": f"{ema50:.3f}",
        "rsi": f"{rsi:.1f}",
        "macd": "Býčí 🟢" if macd > macd_sig else "Medvědí 🔴",
        "support": f"{support:.3f}",
        "resistance": f"{resistance:.3f}",
        "pattern": pattern,
        "bias": bias,
        "color": color,
        "outlook": outlook,
        "direction": direction,
        "candles": candles,
    }


def format_candles_for_prompt(candles: list) -> str:
    return "\n".join(
        f"{c['time']} | O:{c['open']} H:{c['high']} L:{c['low']} C:{c['close']} | RSI:{c['rsi']} ({c['type']})"
        for c in candles
    )


def get_ai_commentary(m15: dict, h1: dict) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "AI komentář není aktivní – chybí tajný klíč GEMINI_API_KEY v GitHub Secrets."

    if m15.get("error") or h1.get("error"):
        return "AI komentář nebyl vygenerován, protože chybí aktuální tržní data."

    prompt = f"""Jsi zkušený intradenní technický analytik amerického zemního plynu (NGAS / FX:NGAS).
Analyzuj níže uvedených 10 posledních uzavřených svíček pro 15M i 1H timeframe a napiš stručný, věcný komentář v češtině (max 5–6 vět).

Zaměř se na:
1. Momentum a strukturu posledních 10 svíček (zrychluje pohyb, nebo slábne / tvoří se knoty?).
2. Soulad nebo rozpor mezi 15M a 1H.
3. Nejpravděpodobnější další scénář (kam cena směřuje, jaká hladina to potvrdí a kde je invalidace).

--- 15M SOUHRN ({m15['source']}) ---
Cena: {m15['price']} | EMA20: {m15['ema20']} | EMA50: {m15['ema50']} | RSI: {m15['rsi']} | MACD: {m15['macd']}
Support: {m15['support']} | Rezistence: {m15['resistance']} | Poslední formace: {m15['pattern']}
Posledních 10 uzavřených 15M svíček (od nejstarší po nejnovější):
{format_candles_for_prompt(m15['candles'])}

--- 1H SOUHRN ({h1['source']}) ---
Cena: {h1['price']} | EMA20: {h1['ema20']} | EMA50: {h1['ema50']} | RSI: {h1['rsi']} | MACD: {h1['macd']}
Support: {h1['support']} | Rezistence: {h1['resistance']} | Poslední formace: {h1['pattern']}
Posledních 10 uzavřených 1H svíček (od nejstarší po nejnovější):
{format_candles_for_prompt(h1['candles'])}
"""

    models_to_try = [
        ("gemini-3.8-flash", {"thinkingConfig": {"thinkingLevel": "LOW"}}),
        ("gemini-3.8-flash", {"thinkingConfig": {"thinkingLevel": "LOW"}}),
        ("gemini-3.5-flash-lite", None),
    ]

    last_error = "Neznámá chyba"
    for attempt, (model_name, gen_config) in enumerate(models_to_try, start=1):
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        if gen_config:
            payload["generationConfig"] = gen_config

        try:
            print(f"Pokus {attempt}: Volám {model_name}...", flush=True)
            resp = requests.post(url, json=payload, timeout=(10, 60))
            print(f"HTTP status ({model_name}): {resp.status_code}", flush=True)

            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    if text:
                        safe_text = html.escape(text)
                        safe_text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe_text)
                        return safe_text.replace("\n", "<br>")

            last_error = f"HTTP {resp.status_code} ({model_name}): {resp.text[:200]}"
            print(f"Gemini chyba: {last_error}", flush=True)
        except Exception as e:
            last_error = f"{model_name}: {e}"
            print(f"Gemini AI výjimka: {last_error}", flush=True)

        time.sleep(4)

    return f"AI komentář je dočasně nedostupný (přetížení serveru): {html.escape(last_error)}"


def render_card(data: dict) -> str:
    if data.get("error"):
        return f'<div class="card"><h2>{data["label"]}</h2><p>{data["error"]}</p></div>'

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
      <h3>{data['label']} – Posledních 10 svíček</h3>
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

    m15 = analyze_timeframe(tv, Interval.in_15_minute, "15m", "5d", "15M Timeframe (Intradenní)")
    h1 = analyze_timeframe(tv, Interval.in_1_hour, "1h", "1mo", "1H Timeframe (Hlavní směr)")
    ai_comment = get_ai_commentary(m15, h1)

    if m15.get("direction") == "UP" and h1.get("direction") == "UP":
        summary = "🟢 SILNÁ SHODA NAHORU – Oba timeframe (15m i 1H) potvrzují býčí trend."
        sum_color = "#10b981"
    elif m15.get("direction") == "DOWN" and h1.get("direction") == "DOWN":
        summary = "🔴 SILNÁ SHODA DOLŮ – Oba timeframe (15m i 1H) potvrzují medvědí trend."
        sum_color = "#ef4444"
    else:
        summary = "🟡 SMÍŠENÉ SIGNÁLY – 15m a 1H nejsou ve shodě. Vyšší riziko falešných pohybů."
        sum_color = "#f59e0b"

    now_str = datetime.now(ZoneInfo("Europe/Prague")).strftime("%d.%m.%Y %H:%M:%S CET")

    html_output = f"""<!DOCTYPE html>
<html lang="cs">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="refresh" content="300" />
  <title>NGAS AI Robot – FX:NGAS (15m & 1H)</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; }}
    h1 {{ margin: 0; font-size: 1.6rem; }}
    h3 {{ margin: 0 0 12px 0; font-size: 1.05rem; color: #f8fafc; }}
    .updated {{ color: #94a3b8; font-size: 0.9rem; }}
    .summary {{ padding: 14px 18px; border-radius: 10px; background: #1e293b; border-left: 5px solid {sum_color}; margin-bottom: 20px; font-weight: 600; }}
    .ai-box {{ background: #1e293b; border-radius: 12px; padding: 20px; border-left: 5px solid #8b5cf6; margin-bottom: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.3); }}
    .ai-box h2 {{ margin: 0 0 10px 0; font-size: 1.15rem; color: #c4b5fd; }}
    .ai-box p {{ margin: 0; line-height: 1.65; color: #e2e8f0; }}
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
    .chart-box {{ height: 500px; border-radius: 12px; overflow: hidden; border: 1px solid #334155; margin-bottom: 24px; }}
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
      <h2>🤖 AI Analytik (Gemini) – Vyhodnocení posledních 10 svíček</h2>
      <p>{ai_comment}</p>
    </div>

    <div class="cards">
      {render_card(m15)}
      {render_card(h1)}
    </div>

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
