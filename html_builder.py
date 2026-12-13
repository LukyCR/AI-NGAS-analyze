import html
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo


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


def build_dashboard_html(
    m15: dict,
    h1: dict,
    ai_result: dict,
    eval_m15: dict | None,
    eval_h1: dict | None,
    output_path: str = "dist/index.html",
):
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
      price: 80, color: "#ef4444", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "80",
    }});
    taRsiSeries.createPriceLine({{
      price: 50, color: "#475569", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: false,
    }});
    taRsiSeries.createPriceLine({{
      price: 20, color: "#10b981", lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "20",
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
          price: data.support, color: "#10b981", lineWidth: 1.5,
          lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "Support",
        }}));
        pills.push(`<div class="lvl-pill" style="color:#10b981;">Support: <strong>${{data.support.toFixed(3)}}</strong></div>`);
      }}
      if (data.resistance !== null && data.resistance !== undefined) {{
        activeTaLines.push(taCandleSeries.createPriceLine({{
          price: data.resistance, color: "#ef4444", lineWidth: 1.5,
          lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "Rezistence",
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
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_output)
