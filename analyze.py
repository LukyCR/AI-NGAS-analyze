import os

from ai_engine import (
    evaluate_past_prediction,
    get_ai_analysis,
    load_history,
    save_history,
)
from html_builder import build_dashboard_html
from market_data import load_all_timeframes


def main():
    # 1. Tržní data, indikátory a zpětný test formací
    m15, h1 = load_all_timeframes()

    # 2. Historie predikcí a automatická sebereflexe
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

    # 3. AI analýza a uložení nové predikce do historie
    ai_result = get_ai_analysis(m15, h1, eval_m15, eval_h1)
    save_history(history, m15, h1, ai_result)

    # 4. Sestavení výsledné HTML stránky
    build_dashboard_html(m15, h1, ai_result, eval_m15, eval_h1)


if __name__ == "__main__":
    main()
    print("HTML uloženo, ukončuji.", flush=True)
    os._exit(0)
