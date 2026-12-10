"""
Сравнение обученной TF-IDF модели с локальными LLM (ministral-3:3b, qwen2.5:3b)
на стратифицированной контрольной подвыборке (60 отзывов из test).
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "rureviews.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_rating_model.joblib")
SUMMARY_PATH = os.path.join(BASE_DIR, "experiments", "metrics_summary.json")
CHARTS_DIR = os.path.join(BASE_DIR, "experiments", "charts")

OLLAMA_URL = "http://localhost:11434"
OLLAMA_SESSION = requests.Session()
OLLAMA_SESSION.trust_env = False

from experiments.train_and_eval import load_dataset, CLASS_ORDER


def main():
    df = load_dataset()
    _, X_test, _, y_test = train_test_split(
        df["clean_review"].values,
        df["sentiment"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"].values,
    )

    sample_idx = []
    for cls in CLASS_ORDER:
        sample_idx.extend(np.where(y_test == cls)[0][:20])
    X_sub = X_test[sample_idx]
    y_sub = y_test[sample_idx]

    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]

    results = []
    t0 = time.perf_counter()
    preds_tfidf = pipe.predict(X_sub)
    dt_tfidf = (time.perf_counter() - t0) * 1000 / len(X_sub)
    results.append({
        "model": "TF-IDF + LogReg",
        "accuracy": round(float(accuracy_score(y_sub, preds_tfidf)), 4),
        "macro_f1": round(float(f1_score(y_sub, preds_tfidf, average="macro")), 4),
        "ms_per_review": round(dt_tfidf, 2),
        "samples": len(X_sub),
    })

    for model_name in ["ministral-3:3b", "qwen2.5:3b"]:
        # Прогрев модели
        try:
            OLLAMA_SESSION.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": model_name, "messages": [{"role": "user", "content": "ok"}], "stream": False, "options": {"num_predict": 2}},
                timeout=60,
            )
        except Exception as e:
            print(f"Skip {model_name}: {e}")
            continue

        preds = []
        t_start = time.perf_counter()
        for txt in X_sub:
            prompt = (
                "Классифицируй тональность отзыва о товаре строго одним словом: "
                "negative, neutral или positive.\n"
                f"Отзыв: {txt[:350]}\nОтвет:"
            )
            try:
                resp = OLLAMA_SESSION.post(
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "options": {"temperature": 0.0, "num_predict": 6},
                    },
                    timeout=30,
                )
                ans = resp.json()["message"]["content"].strip().lower()
                if "neg" in ans or "негат" in ans:
                    preds.append("negative")
                elif "pos" in ans or "позит" in ans:
                    preds.append("positive")
                else:
                    preds.append("neutral")
            except Exception:
                preds.append("neutral")
        dt_ms = (time.perf_counter() - t_start) * 1000 / len(X_sub)
        results.append({
            "model": f"LLM ({model_name})",
            "accuracy": round(float(accuracy_score(y_sub, preds)), 4),
            "macro_f1": round(float(f1_score(y_sub, preds, average="macro")), 4),
            "ms_per_review": round(dt_ms, 1),
            "samples": len(X_sub),
        })

    print("LLM Comparison Results:")
    for r in results:
        print(r)

    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    summary["llm_comparison_sample60"] = results
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # График 05_ml_vs_llm.png
    df_r = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(df_r))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, df_r["accuracy"] * 100, w, label="Accuracy (%)", color="#6366f1")
    b2 = axes[0].bar(x + w / 2, df_r["macro_f1"] * 100, w, label="Macro-F1 (%)", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_r["model"], rotation=10, ha="right")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Качество (%)")
    axes[0].set_title("Качество: классический ML vs локальные LLM", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=9)

    b3 = axes[1].bar(df_r["model"], df_r["ms_per_review"], color=["#10b981", "#f59e0b", "#ef4444"][:len(df_r)])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Время на 1 отзыв (мс, лог. шкала)")
    axes[1].set_title("Скорость инференса (меньше — лучше)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b in b3:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15, f"{b.get_height():.1f} мс", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_ml_vs_llm.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
