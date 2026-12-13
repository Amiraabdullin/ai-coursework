"""
Модуль анализа тональности и прогнозирования рейтинга товаров
на основе текстовых отзывов (ML Pipeline + XAI + Ollama LLM).
"""

import os
import re
import time
from collections import defaultdict
import joblib
import requests
import numpy as np
from typing import Dict, Any, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_rating_model.joblib")

OLLAMA_URL = "http://localhost:11434"
OLLAMA_SESSION = requests.Session()
OLLAMA_SESSION.trust_env = False

SENTIMENT_RU = {
    "negative": "Негативный",
    "neutral": "Нейтральный",
    "positive": "Позитивный",
    "mixed": "Смешанный",
}

ASPECT_KEYWORDS = {
    "Качество и материал": ["качеств", "ткан", "материал", "синтетика", "хлопок", "швы", "нитки", "брак", "пошив", "прочный", "хлипк"],
    "Размер и посадка": ["размер", "маломерит", "большемерит", "подошел", "подошёл", "велико", "мало", "сидит", "длина", "посадка"],
    "Доставка и упаковка": ["доставк", "опозда", "пришел", "пришёл", "упаковка", "срок", "быстро", "долго", "задержка", "почта", "курьер", "продавец"],
    "Цена и ценность": ["ценой", "цена", "цене", "цену", "деньги", "дорого", "дешево", "дёшево", "стоит", "стоимость", "скидка", "выгодно"],
    "Внешний вид": ["цвет", "фото", "картинк", "красивый", "стильный", "выглядит", "фасон", "яркий", "тусклый"],
}

_MODEL_BUNDLE: Optional[Dict[str, Any]] = None


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^а-яёa-z0-9\s!?\.,\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_model_bundle() -> Dict[str, Any]:
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Обученная модель не найдена: {MODEL_PATH}. Запустите experiments/train_and_eval.py"
            )
        _MODEL_BUNDLE = joblib.load(MODEL_PATH)
    return _MODEL_BUNDLE


def extract_top_triggers(text_clean: str, predicted_class: str, bundle: Dict[str, Any], top_k: int = 6, *, feature_names=None) -> List[Dict[str, Any]]:
    """Объяснимость (XAI): какие слова/N-граммы в отзыве внесли наибольший вклад в прогноз."""
    explainer = bundle.get("explainer_pipeline")
    if explainer is None:
        return []
    try:
        vec = explainer.named_steps["features"]
        clf = explainer.named_steps["clf"]
        if not hasattr(clf, "coef_"):
            return []
        classes = list(clf.classes_)
        if predicted_class not in classes:
            return []
        cls_idx = classes.index(predicted_class)
        X_vec = vec.transform([text_clean])
        if feature_names is None:
            feature_names = vec.get_feature_names_out()
        coefs = clf.coef_[cls_idx]

        # Вклад каждого ненулевого признака
        cx = X_vec.tocoo()
        contributions = []
        seen_words = set()
        for j, val in zip(cx.col, cx.data):
            fname = feature_names[j]
            if not fname.startswith("word__"):
                continue
            word = fname.replace("word__", "")
            score = float(val * coefs[j])
            if score > 0 and word not in seen_words:
                seen_words.add(word)
                contributions.append({"phrase": word, "weight": round(score, 4)})

        contributions.sort(key=lambda x: x["weight"], reverse=True)
        return contributions[:top_k]
    except Exception:
        return []


ASPECT_CLAUSE_SPLIT = re.compile(r"[.!?;\n,]+|\s+(?:но|зато|однако|а)\s+", re.IGNORECASE)
ASPECT_WORD = re.compile(r"[а-яёa-z]+", re.IGNORECASE)
ASPECT_CUES = {
    "positive": re.compile(r"(?:хорош|отлич|прекрас|удоб|прият|идеальн|понрав|рекоменд|быстр|вовремя|выгод|красив|аккурат|довол|супер)"),
    "negative": re.compile(r"(?:плох|ужас|отврат|разочар|опозд|задерж|долг|порван|брак|дефект|неудоб|неприят|дорого|крив|маломер|большемер|хлипк)"),
}
REVIEW_MARGIN = 0.15


def aspect_matches(text: str):
    words = ASPECT_WORD.findall(text.casefold())
    return [aspect for aspect, roots in ASPECT_KEYWORDS.items() if any(
        word.startswith(root) for word in words for root in roots
    )]


def explicit_polarity(text: str):
    words = ASPECT_WORD.findall(text.casefold())
    signs = set()
    for i, word in enumerate(words):
        for label, cue in ASPECT_CUES.items():
            if cue.match(word):
                negated = any(token in ("не", "нет", "без") for token in words[max(0, i - 2):i])
                opposite = "negative" if label == "positive" else "positive"
                signs.add(opposite if negated else label)
    if len(signs) > 1:
        return "mixed"
    return next(iter(signs), None)


def analyze_aspects(reviews, pipeline):
    details = [defaultdict(dict) for _ in reviews]
    pending = []
    for i, text in enumerate(reviews):
        # Разделяем оценки разных аспектов в частях предложения с противопоставлением
        for piece in ASPECT_CLAUSE_SPLIT.split(text):
            phrase = " ".join(piece.split())
            aspects = aspect_matches(phrase)
            if not aspects:
                continue
            label = explicit_polarity(phrase)
            if label is None:
                pending.append((i, phrase, aspects))
                continue
            for aspect in aspects:
                details[i][aspect].setdefault(label, phrase)
    if pending:
        labels = pipeline.predict([clean_text(phrase) for _, phrase, _ in pending])
        for (i, phrase, aspects), label in zip(pending, labels):
            for aspect in aspects:
                details[i][aspect].setdefault(str(label), phrase)

    results = []
    for review in details:
        entries = []
        for aspect, evidence in review.items():
            if "mixed" in evidence:
                label = "mixed"
                phrases = [evidence[label]]
            elif "positive" in evidence and "negative" in evidence:
                label = "mixed"
                phrases = [evidence["positive"], evidence["negative"]]
            else:
                label = next((name for name in ("positive", "negative", "neutral") if name in evidence))
                phrases = [evidence[label]]
            entries.append({"aspect": aspect, "sentiment": label, "sentiment_ru": SENTIMENT_RU[label], "evidence": phrases})
        results.append(entries)
    return results


def generate_llm_review_insight(review_text: str, sentiment_ru: str, rating: float, model: str = "ministral-3:3b") -> Optional[str]:
    """Краткий экспертный анализ отзыва и рекомендация продавцу через локальную Ollama."""
    prompt = (
        f"Проанализируй отзыв покупателя о товаре.\n"
        f"ML-модель определила тональность: {sentiment_ru}, прогноз рейтинга: {rating:.2f} из 5.0.\n"
        f"Текст отзыва: «{review_text[:600]}»\n\n"
        f"Напиши коротко (3-4 предложения) на русском:\n"
        f"1) Главная причина такой оценки;\n"
        f"2) Краткий вежливый ответ от лица продавца покупателю."
    )
    try:
        resp = OLLAMA_SESSION.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "Ты аналитик маркетплейса и эксперт по работе с отзывами клиентов."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 220},
            },
            timeout=25,
        )
        if resp.status_code == 200:
            return resp.json()["message"]["content"].strip()
    except Exception as e:
        print(f"[Sentiment LLM Note] {e}")
    return None


def analyze_review(text: str, use_llm: bool = True, llm_model: str = "ministral-3:3b") -> Dict[str, Any]:
    bundle = get_model_bundle()
    pipe = bundle["pipeline"]
    rating_map = bundle["rating_map"]

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Текст отзыва пуст или не содержит распознаваемых символов.")

    t0 = time.perf_counter()
    probs_arr = pipe.predict_proba([cleaned])[0]
    classes = pipe.classes_
    infer_ms = (time.perf_counter() - t0) * 1000

    probs = {str(c): round(float(p), 4) for c, p in zip(classes, probs_arr)}
    best_idx = int(np.argmax(probs_arr))
    pred_class = str(classes[best_idx])

    weights = np.array([rating_map[c] for c in classes], dtype=float)
    pred_rating = float(np.clip(probs_arr @ weights, 1.0, 5.0))
    pred_stars = int(round(pred_rating))

    triggers = extract_top_triggers(cleaned, pred_class, bundle, top_k=6)
    aspect_sentiments = analyze_aspects([text], pipe)[0]
    second_probability = float(np.partition(probs_arr, -2)[-2])
    llm_comment = generate_llm_review_insight(text, SENTIMENT_RU[pred_class], pred_rating, model=llm_model) if use_llm else None

    return {
        "sentiment": pred_class,
        "sentiment_ru": SENTIMENT_RU[pred_class],
        "predicted_rating": round(pred_rating, 2),
        "predicted_stars": pred_stars,
        "confidence": round(float(probs_arr[best_idx]) * 100, 1),
        "probabilities": probs,
        "triggers": triggers,
        "aspects": [item["aspect"] for item in aspect_sentiments],
        "aspect_sentiments": aspect_sentiments,
        "needs_review": float(probs_arr[best_idx]) - second_probability < REVIEW_MARGIN,
        "llm_insight": llm_comment,
        "model_name": bundle.get("model_name", "TF-IDF + ML"),
        "inference_ms": round(infer_ms, 2),
    }


def analyze_batch_reviews(reviews: List[str]) -> Dict[str, Any]:
    bundle = get_model_bundle()
    pipe = bundle["pipeline"]
    rating_map = bundle["rating_map"]

    items = []
    valid_texts = []
    raw_texts = []
    for r in reviews:
        c = clean_text(r)
        if len(c) >= 2:
            valid_texts.append(c)
            raw_texts.append(r.strip())

    if not valid_texts:
        raise ValueError("Не найдено ни одного корректного отзыва для анализа.")

    t0 = time.perf_counter()
    probs_matrix = pipe.predict_proba(valid_texts)
    classes = pipe.classes_
    total_ms = (time.perf_counter() - t0) * 1000

    weights = np.array([rating_map[c] for c in classes], dtype=float)
    ratings = np.clip(probs_matrix @ weights, 1.0, 5.0)
    pred_indices = np.argmax(probs_matrix, axis=1)

    sentiment_counts = {"negative": 0, "neutral": 0, "positive": 0}
    star_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    all_aspects = analyze_aspects(raw_texts, pipe)
    explainer = bundle.get("explainer_pipeline")
    features = explainer.named_steps["features"].get_feature_names_out() if explainer is not None else None
    for raw, clean, r_val, idx, p_row, aspects in zip(raw_texts, valid_texts, ratings, pred_indices, probs_matrix, all_aspects):
        cls = str(classes[idx])
        stars = int(round(float(r_val)))
        sentiment_counts[cls] = sentiment_counts.get(cls, 0) + 1
        star_counts[stars] = star_counts.get(stars, 0) + 1
        items.append({
            "text": raw,
            "aspects": [item["aspect"] for item in aspects],
            "aspect_sentiments": aspects,
            "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, p_row)},
            "triggers": extract_top_triggers(clean, cls, bundle, top_k=6, feature_names=features),
            "sentiment": cls,
            "sentiment_ru": SENTIMENT_RU[cls],
            "predicted_rating": round(float(r_val), 2),
            "predicted_stars": stars,
            "confidence": round(float(p_row[idx]) * 100, 1),
        })

    return {
        "total_reviews": len(items),
        "avg_rating": round(float(np.mean(ratings)), 2),
        "sentiment_counts": sentiment_counts,
        "star_counts": star_counts,
        "inference_ms": round(total_ms, 2),
        "items": items,
    }
