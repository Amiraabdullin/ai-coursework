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
    """Translate Russian prompt to English with high semantic accuracy."""
    # If no cyrillic, return as is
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

    # Fallback to local Ollama if translate API failed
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

    # Fix common mistranslations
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
    """
    Build a prompt that strictly follows the user's intent:
    - Never adds people if the user did NOT ask for people (e.g. 'sea at sunset' -> pure sea).
    - If people/animals are explicitly asked, visibly places them in the scene.
    """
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
                # If user did NOT want people, ensure LLM didn't hallucinate people
                cand_lower = candidate.lower()
                hallucinated = any(w in cand_lower for w in ["people", "person", "couple", "man", "woman", "friends", "crowd"])
                if not has_people and hallucinated:
                    print(f"[Prompt Refinement] Filtered unwanted people from prompt: {candidate}")
                else:
                    return candidate
    except Exception as e:
        print(f"[Prompt Construction Note] {e}")

    # Accurate deterministic fallback templates
    low = english_raw.lower()
    if has_people:
        return f"{english_raw}, group of visible happy people in foreground, full body view, bright daylight, photography"
    elif "worm" in low or "eating" in low:
        return f"{english_raw}, cute character actively eating, close-up, centered, vibrant colors, detailed, 8k"
    else:
        # Pure landscape, nature, object: NO people
        return f"{english_raw}, beautiful scenery, dramatic lighting, sharp focus, vibrant natural colors, ultra detailed photography, 8k"

def remove_watermark_crop(image_path: str):
    """Crop the bottom watermark (pollinations.ai logo) and resize back to 512x512."""
    try:
        img = cv2.imread(image_path)
        if img is not None:
            h, w = img.shape[:2]
            # Crop bottom 34 pixels where logo sits
            cropped = img[:h - 34, :]
            cleaned = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(image_path, cleaned)
    except Exception as e:
        print(f"[Watermark Crop Note] {e}")

def generate_image_file(prompt: str, model_llm: str = "ministral-3:3b") -> Tuple[str, str]:
    """
    Generate an image accurately matching the user prompt, with watermark removed.
    """
    focused_prompt = build_focused_image_prompt(prompt, model_llm=model_llm)
    timestamp = int(time.time() * 1000)
    out_filename = f"art_{timestamp}.jpg"
    out_path = os.path.join(GENERATED_DIR, out_filename)

    encoded_prompt = urllib.parse.quote(focused_prompt)
    seed = timestamp % 100000

    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=512&height=512&nologo=true&seed={seed}"

    # Try up to 2 attempts with a brief pause if rate limited
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=25)
            if r.status_code == 200 and len(r.content) > 3000:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                # Clean watermark logo from bottom corner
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
