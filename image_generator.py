import os
import time
import requests
import urllib.parse
from typing import Tuple, Optional
import cv2
import numpy as np

GENERATED_DIR = os.path.join(os.path.dirname(__file__), "static", "generated")
os.makedirs(GENERATED_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434"
OLLAMA_SESSION = requests.Session()
OLLAMA_SESSION.trust_env = False

def translate_to_english(text: str) -> str:
    """Переводит русский запрос на английский с сохранением смысла."""
    # Возвращаем исходный запрос, если в нём нет кириллицы
    if not any('\u0400' <= c <= '\u04FF' for c in text):
        return text

    translated = ""
    try:
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={urllib.parse.quote(text)}"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            translated = "".join([part[0] for part in data[0] if part and part[0]]).strip()
    except Exception as e:
        print(f"[Translate API Note] {e}")

    # При сбое API перевода обращаемся к локальной Ollama
    if not translated or len(translated) < 3:
        try:
            resp = OLLAMA_SESSION.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": "ministral-3:3b",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a direct English translator for image generation. "
                                "Translate Russian text into natural English. "
                                "Translate 'машины' as 'cars', 'люди' as 'people', 'червяк' as 'worm'. "
                                "Reply with ONLY the translation in English, without quotes or explanations."
                            )
                        },
                        {"role": "user", "content": text}
                    ],
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 40}
                },
                timeout=8
            )
            if resp.status_code == 200:
                translated = resp.json()["message"]["content"].strip().strip('"\'')
        except Exception as e:
            print(f"[Ollama Translate Note] {e}")

    if not translated:
        translated = text

    # Исправляем распространённые ошибки перевода
    words = translated.split()
    corrected_words = []
    for w in words:
        lw = w.lower().strip(",.;:!?")
        if lw == "machines":
            corrected_words.append("cars")
        elif lw == "machine":
            corrected_words.append("car")
        else:
            corrected_words.append(w)
    return " ".join(corrected_words)

import re

PEOPLE_KEYWORDS = [
    "люди", "человек", "девушк", "парен", "мужчин", "женщин", "ребенок", "дет",
    "друг", "друзь", "пара", "пару", "толп", "портрет", "парня", "девушку",
    "people", "person", "man", "woman", "girl", "boy", "child", "children",
    "couple", "friends", "crowd", "portrait", "human", "guy"
]

def clean_user_prompt(text: str) -> str:
    """Strip imperative command verbs like 'нарисуй' or 'draw'."""
    pattern = r"^(нарисуй|сгенерируй|создай|покажи|изобрази|сделай|draw|paint|generate|create|show|make)\s+"
    cleaned = re.sub(pattern, "", text.strip(), flags=re.IGNORECASE)
    return cleaned.strip()

def build_focused_image_prompt(user_prompt: str, model_llm: str = "ministral-3:3b") -> str:
    """Подготавливает запрос к генератору. Люди и животные включаются в изображение согласно запросу пользователя."""
    cleaned_input = clean_user_prompt(user_prompt)
    english_raw = translate_to_english(cleaned_input)

    user_lower = user_prompt.lower()
    has_people = any(k in user_lower for k in PEOPLE_KEYWORDS)

    try:
        if has_people:
            people_rule = (
                "The user EXPLICITLY asked for people. You MUST describe them clearly in the foreground "
                "(e.g. clothing, smiling, actions). Full body or portrait view."
            )
        else:
            people_rule = (
                "STRICT CRITICAL RULE: The user did NOT ask for people or humans! "
                "Do NOT include any people, humans, couples, friends, crowd, silhouettes, or characters. "
                "Focus 100% purely on the requested scenery, nature, sea, sky, sunset, vehicle, or object."
            )

        sys_prompt = (
            "You are an expert prompt engineer for AI image generators (FLUX/Midjourney). "
            "Convert the user's idea into a concise, vivid English prompt. "
            f"RULES:\n1. {people_rule}\n"
            "2. If an animal/creature is requested (e.g. 'worm eating pizza'), describe it actively in the foreground.\n"
            "3. Natural bright or golden-hour lighting, sharp focus, vibrant realistic colors.\n"
            "4. Reply with ONLY the final English prompt, under 30 words."
        )

        resp = OLLAMA_SESSION.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model_llm,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Create prompt for: {english_raw}"}
                ],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 60}
            },
            timeout=8
        )
        if resp.status_code == 200:
            candidate = resp.json()["message"]["content"].strip().strip('"\'')
            if len(candidate) > 10 and not candidate.startswith("I cannot"):
                # Проверяем, не добавила ли модель людей без запроса пользователя
                cand_lower = candidate.lower()
                hallucinated = any(w in cand_lower for w in ["people", "person", "couple", "man", "woman", "friends", "crowd"])
                if not has_people and hallucinated:
                    print(f"[Prompt Refinement] Filtered unwanted people from prompt: {candidate}")
                else:
                    return candidate
    except Exception as e:
        print(f"[Prompt Construction Note] {e}")

    # Резервные шаблоны с предсказуемым результатом
    low = english_raw.lower()
    if has_people:
        return f"{english_raw}, group of visible happy people in foreground, full body view, bright daylight, photography"
    elif "worm" in low or "eating" in low:
        return f"{english_raw}, cute character actively eating, close-up, centered, vibrant colors, detailed, 8k"
    else:
        # Пейзаж, природа или предмет без людей
        return f"{english_raw}, beautiful scenery, dramatic lighting, sharp focus, vibrant natural colors, ultra detailed photography, 8k"

def remove_watermark_crop(image_path: str):
    """Обрезает нижний логотип Pollinations и возвращает изображение размером 512 × 512."""
    try:
        img = cv2.imread(image_path)
        if img is not None:
            h, w = img.shape[:2]
            # Обрезаем нижние 34 пикселя с логотипом
            cropped = img[:h - 34, :]
            cleaned = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(image_path, cleaned)
    except Exception as e:
        print(f"[Watermark Crop Note] {e}")

def generate_image_file(prompt: str, model_llm: str = "ministral-3:3b") -> Tuple[str, str]:
    """Создаёт изображение по запросу и убирает логотип."""
    focused_prompt = build_focused_image_prompt(prompt, model_llm=model_llm)
    timestamp = int(time.time() * 1000)
    out_filename = f"art_{timestamp}.jpg"
    out_path = os.path.join(GENERATED_DIR, out_filename)

    encoded_prompt = urllib.parse.quote(focused_prompt)
    seed = timestamp % 100000

    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=512&height=512&nologo=true&seed={seed}"

    # При ограничении частоты повторяем запрос после короткой паузы
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=25)
            if r.status_code == 200 and len(r.content) > 3000:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                # Удаляем логотип из нижнего угла изображения
                remove_watermark_crop(out_path)
                return f"/static/generated/{out_filename}", focused_prompt
            elif r.status_code == 402 or len(r.content) < 3000:
                if attempt == 0:
                    time.sleep(6)
                    seed = (seed + 123) % 100000
                    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=512&height=512&nologo=true&seed={seed}"
        except Exception as e:
            print(f"[Image Gen Attempt {attempt} Error] {e}")

    raise RuntimeError(
        "Сервер генерации сейчас обрабатывает запрос (лимит: 1 картинка в 30-40 сек). "
        "Пожалуйста, подождите полминуты и попробуйте снова!"
    )
