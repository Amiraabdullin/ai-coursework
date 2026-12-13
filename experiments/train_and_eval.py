"""
Экспериментальное исследование и обучение моделей для задачи:
«Анализ тональности и прогнозирования рейтинга товаров на основе текстовых отзывов»

Датасет: RuReviews (sismetanin/rureviews), 90 000 русскоязычных отзывов о товарах.
Запуск: python experiments/train_and_eval.py
"""

import os
import re
import json
import time
import joblib
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "rureviews.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EXP_DIR = os.path.join(BASE_DIR, "experiments")
CHARTS_DIR = os.path.join(EXP_DIR, "charts")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434"
OLLAMA_SESSION = requests.Session()
OLLAMA_SESSION.trust_env = False

LABEL_MAP = {
    "negative": "negative",
    "neautral": "neutral",
    "neutral": "neutral",
    "positive": "positive",
}
RATING_MAP = {"negative": 1.0, "neutral": 3.0, "positive": 5.0}
CLASS_ORDER = ["negative", "neutral", "positive"]
CLASS_RU = {"negative": "Негативный", "neutral": "Нейтральный", "positive": "Позитивный"}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^а-яёa-z0-9\s!?\.,\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def probs_to_rating(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Преобразование вероятностей классов в ожидаемый рейтинг [1.0, 5.0]."""
    weights = np.array([RATING_MAP[c] for c in classes], dtype=float)
    return probs @ weights


def load_dataset():
    df = pd.read_csv(DATA_PATH, sep="\t")
    df.columns = ["review", "sentiment"]
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.len() >= 3].drop_duplicates(subset=["clean_review", "sentiment"]).reset_index(drop=True)
    df["rating"] = df["sentiment"].map(RATING_MAP)
    df["word_count"] = df["clean_review"].apply(lambda s: len(s.split()))
    df["char_count"] = df["clean_review"].apply(len)
    return df


def plot_dataset_distribution(df: pd.DataFrame):
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    counts = df["sentiment"].value_counts().reindex(CLASS_ORDER)
    colors = ["#ef4444", "#f59e0b", "#10b981"]
    labels_ru = [CLASS_RU[c] for c in CLASS_ORDER]
    bars = axes[0].bar(labels_ru, counts.values, color=colors, edgecolor="#1e293b", linewidth=0.8)
    axes[0].set_title("Распределение классов тональности (RuReviews)", fontweight="bold")
    axes[0].set_ylabel("Количество отзывов")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 300, f"{int(b.get_height()):,}".replace(",", " "), ha="center", va="bottom", fontsize=10, fontweight="bold")

    for cls, col in zip(CLASS_ORDER, colors):
        subset = df[df["sentiment"] == cls]["word_count"]
        subset = subset[subset <= 60]
        axes[1].hist(subset, bins=30, alpha=0.45, label=CLASS_RU[cls], color=col, density=True)
    axes[1].set_title("Распределение длины отзывов (в словах)", fontweight="bold")
    axes[1].set_xlabel("Количество слов")
    axes[1].set_ylabel("Плотность")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "01_dataset_distribution.png"), dpi=300)
    plt.close()


def plot_models_comparison(results: list):
    df_res = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(len(df_res))
    width = 0.35
    b1 = axes[0].bar(x - width / 2, df_res["accuracy"] * 100, width, label="Accuracy (%)", color="#6366f1")
    b2 = axes[0].bar(x + width / 2, df_res["macro_f1"] * 100, width, label="Macro-F1 (%)", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_res["short_name"], rotation=15, ha="right")
    axes[0].set_ylim(50, 90)
    axes[0].set_ylabel("Качество (%)")
    axes[0].set_title("Сравнение моделей классификации тональности", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)

    b3 = axes[1].bar(df_res["short_name"], df_res["mae_rating"], color="#f59e0b", edgecolor="#1e293b", linewidth=0.7)
    axes[1].set_xticklabels(df_res["short_name"], rotation=15, ha="right")
    axes[1].set_ylabel("MAE (звёзды, меньше — лучше)")
    axes[1].set_title("Ошибка прогнозирования рейтинга (MAE по шкале 1–5)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b in b3:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "02_models_comparison.png"), dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name: str):
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    labels_ru = [CLASS_RU[c] for c in CLASS_ORDER]

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    plt.figure(figsize=(7.2, 5.8))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels_ru,
        yticklabels=labels_ru,
        cbar_kws={"label": "Доля (%)"},
    )
    plt.title(f"Матрица ошибок лучшей модели ({model_name})", fontweight="bold")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "03_confusion_matrix.png"), dpi=300)
    plt.close()


def plot_top_features(pipeline: Pipeline):
    vec = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    feature_names = vec.get_feature_names_out()
    classes = list(clf.classes_)
    neg_idx = classes.index("negative")
    pos_idx = classes.index("positive")

    # Фильтруем только словесные признаки (word__) для наглядности
    word_mask = np.array([fn.startswith("word__") for fn in feature_names])
    word_names = np.array([fn.replace("word__", "") for fn in feature_names[word_mask]])

    neg_coefs = clf.coef_[neg_idx][word_mask]
    pos_coefs = clf.coef_[pos_idx][word_mask]

    top_neg_i = np.argsort(neg_coefs)[-15:]
    top_pos_i = np.argsort(pos_coefs)[-15:]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].barh(word_names[top_neg_i], neg_coefs[top_neg_i], color="#ef4444")
    axes[0].set_title("Топ-15 признаков негативных отзывов", fontweight="bold")
    axes[0].set_xlabel("Вес признака (LogReg)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(word_names[top_pos_i], pos_coefs[top_pos_i], color="#10b981")
    axes[1].set_title("Топ-15 признаков позитивных отзывов", fontweight="bold")
    axes[1].set_xlabel("Вес признака (LogReg)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "04_top_features.png"), dpi=300)
    plt.close()


def evaluate_ollama_models(X_test_sample, y_test_sample, best_tfidf_pipe):
    """Сравнение лучшей TF-IDF модели с локальной LLM (Ministral 3B / Qwen 2.5) на подвыборке."""
    try:
        r = OLLAMA_SESSION.get(f"{OLLAMA_URL}/api/tags", timeout=2.0)
        if r.status_code != 200:
            return []
        available = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []

    sub_results = []
    # Базовая модель с TF-IDF на той же подвыборке
    t0 = time.perf_counter()
    preds_tfidf = best_tfidf_pipe.predict(X_test_sample)
    dt_tfidf = (time.perf_counter() - t0) * 1000 / len(X_test_sample)
    sub_results.append({
        "model": "TF-IDF + LogReg (Word+Char)",
        "accuracy": round(float(accuracy_score(y_test_sample, preds_tfidf)), 4),
        "macro_f1": round(float(f1_score(y_test_sample, preds_tfidf, average="macro")), 4),
        "ms_per_review": round(dt_tfidf, 2),
        "samples": len(X_test_sample),
    })

    # Сравнение с языковыми моделями Ollama без примеров в запросе
    for model_name in ["ministral-3:3b", "qwen2.5:3b"]:
        if model_name not in available:
            continue
        preds = []
        t_start = time.perf_counter()
        for txt in X_test_sample:
            prompt = (
                "Классифицируй тональность отзыва о товаре строго одним словом: "
                "negative, neutral или positive.\n"
                f"Отзыв: {txt[:400]}\nОтвет (одно слово):"
            )
            try:
                resp = OLLAMA_SESSION.post(
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "options": {"temperature": 0.0, "num_predict": 8},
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
        dt_ms = (time.perf_counter() - t_start) * 1000 / len(X_test_sample)
        sub_results.append({
            "model": f"Ollama Zero-Shot ({model_name})",
            "accuracy": round(float(accuracy_score(y_test_sample, preds)), 4),
            "macro_f1": round(float(f1_score(y_test_sample, preds, average="macro")), 4),
            "ms_per_review": round(dt_ms, 1),
            "samples": len(X_test_sample),
        })
    return sub_results


def main():
    print("=== 1. Загрузка и очистка датасета RuReviews ===")
    df = load_dataset()
    print(f"Всего очищенных отзывов: {len(df)}")
    print(df["sentiment"].value_counts().to_dict())
    plot_dataset_distribution(df)

    X_train, X_test, y_train, y_test, r_train, r_test = train_test_split(
        df["clean_review"].values,
        df["sentiment"].values,
        df["rating"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"].values,
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Определяем конфигурации моделей
    word_vec = lambda: TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2)
    union_vec = lambda: FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=3)),
    ])

    experiments = [
        (
            "TF-IDF (Word 1-2) + MultinomialNB",
            "MultinomialNB",
            Pipeline([("features", word_vec()), ("clf", MultinomialNB(alpha=0.5))]),
            "clf",
        ),
        (
            "TF-IDF (Word 1-2) + LogisticRegression",
            "LogReg (Word)",
            Pipeline([("features", word_vec()), ("clf", LogisticRegression(C=2.0, max_iter=500))]),
            "clf",
        ),
        (
            "TF-IDF (Word+Char) + LogisticRegression",
            "LogReg (Word+Char)",
            Pipeline([("features", union_vec()), ("clf", LogisticRegression(C=2.0, max_iter=500))]),
            "clf",
        ),
        (
            "TF-IDF (Word+Char) + LinearSVC (Calibrated)",
            "LinearSVC",
            Pipeline([("features", union_vec()), ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, random_state=42), cv=3))]),
            "clf",
        ),
        (
            "TF-IDF (Word+Char) + Ridge Regression",
            "Ridge (Regr)",
            Pipeline([("features", union_vec()), ("clf", Ridge(alpha=2.0))]),
            "reg",
        ),
    ]

    results = []
    best_pipe = None
    best_f1 = -1.0
    best_name = ""
    best_preds = None

    print("\n=== 2. Обучение и оценка моделей ===")
    for full_name, short_name, pipe, mode_type in experiments:
        t0 = time.perf_counter()
        if mode_type == "clf":
            pipe.fit(X_train, y_train)
            train_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = pipe.predict(X_test)
            probs = pipe.predict_proba(X_test)
            infer_ms = (time.perf_counter() - t1) * 1000 / len(X_test)
            r_pred = probs_to_rating(probs, pipe.classes_)
        else:
            pipe.fit(X_train, r_train)
            train_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            r_pred = np.clip(pipe.predict(X_test), 1.0, 5.0)
            infer_ms = (time.perf_counter() - t1) * 1000 / len(X_test)
            y_pred = np.where(r_pred < 2.2, "negative", np.where(r_pred > 3.8, "positive", "neutral"))

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        mae = mean_absolute_error(r_test, r_pred)
        rmse = root_mean_squared_error(r_test, r_pred)
        r2 = r2_score(r_test, r_pred)

        print(f"[{short_name}] Acc={acc:.4f} | F1={f1:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f} | Train={train_sec:.1f}s | Infer={infer_ms:.3f}ms/rev")

        results.append({
            "name": full_name,
            "short_name": short_name,
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(f1), 4),
            "precision_macro": round(float(prec), 4),
            "recall_macro": round(float(rec), 4),
            "mae_rating": round(float(mae), 4),
            "rmse_rating": round(float(rmse), 4),
            "r2_rating": round(float(r2), 4),
            "train_sec": round(float(train_sec), 2),
            "infer_ms_per_review": round(float(infer_ms), 4),
        })

        # Сохраняем лучшую классификационную модель (с поддержкой весов/вероятностей)
        if mode_type == "clf" and f1 > best_f1:
            best_f1 = f1
            best_pipe = pipe
            best_name = full_name
            best_preds = y_pred

    # Для интерпретируемости (XAI) убеждаемся, что сохраняем также LogReg (Word+Char), если LinearSVC чуть выше, либо используем LogReg
    logreg_wc_pipe = experiments[2][2]
    model_to_save = best_pipe
    model_path = os.path.join(MODELS_DIR, "sentiment_rating_model.joblib")
    # Сохраняем словарь с лучшей моделью + интерпретатором LogReg
    joblib.dump({
        "pipeline": model_to_save,
        "explainer_pipeline": logreg_wc_pipe,
        "model_name": best_name,
        "rating_map": RATING_MAP,
        "class_order": CLASS_ORDER,
    }, model_path, compress=3)
    print(f"\nЛучшая модель сохранена: {model_path} ({best_name})")

    plot_models_comparison(results)
    plot_confusion_matrix(y_test, best_preds, best_name)
    plot_top_features(logreg_wc_pipe)

    # Сравнение с локальными LLM на подвыборке (60 отзывов: по 20 на класс)
    print("\n=== 3. Сравнение с локальными LLM (Ollama) на контрольной подвыборке (60 отзывов) ===")
    sample_idx = []
    for cls in CLASS_ORDER:
        cls_indices = np.where(y_test == cls)[0][:20]
        sample_idx.extend(cls_indices)
    X_sub = X_test[sample_idx]
    y_sub = y_test[sample_idx]
    llm_comparison = evaluate_ollama_models(X_sub, y_sub, best_pipe)
    for row in llm_comparison:
        print(f"  {row['model']}: Acc={row['accuracy']} | F1={row['macro_f1']} | {row['ms_per_review']} ms/отзыв")

    report_dict = classification_report(y_test, best_preds, target_names=CLASS_ORDER, output_dict=True)

    summary = {
        "dataset": {
            "name": "RuReviews (sismetanin/rureviews)",
            "total_clean_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "class_counts": {k: int(v) for k, v in df["sentiment"].value_counts().to_dict().items()},
            "avg_word_count": round(float(df["word_count"].mean()), 2),
            "avg_char_count": round(float(df["char_count"].mean()), 2),
        },
        "models_comparison": results,
        "best_model": {
            "name": best_name,
            "classification_report": report_dict,
        },
        "llm_comparison_sample60": llm_comparison,
    }

    summary_path = os.path.join(EXP_DIR, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nСводка метрик сохранена в {summary_path}")


if __name__ == "__main__":
    main()
