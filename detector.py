import cv2
import numpy as np
import onnxruntime as ort
import re
from typing import Set, Tuple, Dict, Optional

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

COCO_RU = {
    "person": "человек", "bicycle": "велосипед", "car": "машина", "motorcycle": "мотоцикл",
    "airplane": "самолет", "bus": "автобус", "train": "поезд", "truck": "грузовик",
    "boat": "лодка", "traffic light": "светофор", "fire hydrant": "пожарный гидрант",
    "stop sign": "знак стоп", "parking meter": "паркомат", "bench": "скамейка",
    "bird": "птица", "cat": "кошка", "dog": "собака", "horse": "лошадь", "sheep": "овца",
    "cow": "корова", "elephant": "слон", "bear": "медведь", "zebra": "зебра", "giraffe": "жираф",
    "backpack": "рюкзак", "umbrella": "зонт", "handbag": "сумка", "tie": "галстук",
    "suitcase": "чемодан", "frisbee": "летающая тарелка", "skis": "лыжи", "snowboard": "сноуборд",
    "sports ball": "мяч", "kite": "воздушный змей", "baseball bat": "бита", "baseball glove": "перчатка",
    "skateboard": "скейтборд", "surfboard": "серф", "tennis racket": "теннисная ракетка",
    "bottle": "бутылка", "wine glass": "бокал", "cup": "чашка", "fork": "вилка",
    "knife": "нож", "spoon": "ложка", "bowl": "миска", "banana": "банан", "apple": "яблоко",
    "sandwich": "сэндвич", "orange": "апельсин", "broccoli": "брокколи", "carrot": "морковь",
    "hot dog": "хот-дог", "pizza": "пицца", "donut": "пончик", "cake": "торт", "chair": "стул",
    "couch": "диван", "potted plant": "растение", "bed": "кровать", "dining table": "стол",
    "toilet": "туалет", "tv": "телевизор", "laptop": "ноутбук", "mouse": "мышь",
    "remote": "пульт", "keyboard": "клавиатура", "cell phone": "телефон", "microwave": "микроволновка",
    "oven": "духовка", "toaster": "тостер", "sink": "раковина", "refrigerator": "холодильник",
    "book": "книга", "clock": "часы", "vase": "ваза", "scissors": "ножницы",
    "teddy bear": "плюшевый мишка", "hair drier": "фен", "toothbrush": "зубная щетка"
}

# Сопоставление основ и корней слов с классами COCO
COCO_STEMS = {
    # Люди
    "человек": "person", "люд": "person", "персон": "person", "мужчин": "person",
    "женщин": "person", "девушк": "person", "парн": "person", "ребенок": "person",
    "дет": "person", "пешеход": "person", "прохож": "person", "лиц": "person",
    "парень": "person", "мальчик": "person", "девочк": "person", "граждан": "person",

    # Транспорт
    "автобус": "bus", "маршрутк": "bus", "бус": "bus",
    "машин": "car", "автомобил": "car", "тачк": "car", "легковушк": "car", "авто": "car",
    "грузовик": "truck", "фур": "truck", "самосвал": "truck", "тягач": "truck",
    "велосипед": "bicycle", "велик": "bicycle",
    "мотоцикл": "motorcycle", "мопед": "motorcycle", "скутер": "motorcycle", "байк": "motorcycle", "мото": "motorcycle",
    "самолет": "airplane", "авиатранспорт": "airplane", "аэродром": "airplane", "боинг": "airplane",
    "поезд": "train", "электричк": "train", "вагон": "train", "локомотив": "train",
    "лодк": "boat", "катер": "boat", "корабл": "boat", "судн": "boat", "яхт": "boat", "пароход": "boat",

    # Уличные объекты
    "светофор": "traffic light", "гидрант": "fire hydrant",
    "скамейк": "bench", "лавочк": "bench", "скамь": "bench",

    # Животные
    "птиц": "bird", "птичк": "bird", "голуб": "bird", "вороб": "bird", "утк": "bird", "пернат": "bird",
    "кошк": "cat", "коти": "cat", "котен": "cat", "кот": "cat",
    "собак": "dog", "собачк": "dog", "песик": "dog", "щенок": "dog", "щенк": "dog", "пес": "dog", "псы": "dog",
    "лошад": "horse", "жеребец": "horse", "пони": "horse", "кон": "horse",
    "овц": "sheep", "баран": "sheep", "ягненок": "sheep",
    "коров": "cow", "бык": "cow", "теленок": "cow",
    "слон": "elephant", "медвед": "bear", "мишк": "bear", "зебр": "zebra", "жираф": "giraffe",

    # Аксессуары
    "рюкзак": "backpack", "ранец": "backpack", "портфел": "backpack",
    "зонт": "umbrella", "зонтик": "umbrella",
    "сумк": "handbag", "сумочк": "handbag", "пакет": "handbag", "барсетк": "handbag",
    "галстук": "tie",
    "чемодан": "suitcase", "дипломат": "suitcase", "кейс": "suitcase",

    # Спорт
    "лыж": "skis", "сноуборд": "snowboard",
    "мяч": "sports ball", "мячик": "sports ball",
    "бит": "baseball bat",
    "скейт": "skateboard", "скейтборд": "skateboard",
    "серф": "surfboard", "серфинг": "surfboard",
    "ракетк": "tennis racket",

    # Кухня и еда
    "бутылк": "bottle", "бутылочк": "bottle", "фляг": "bottle",
    "бокал": "wine glass", "фужер": "wine glass",
    "чашк": "cup", "кружк": "cup", "чашечк": "cup", "кружечк": "cup", "стакан": "cup",
    "вилк": "fork", "нож": "knife", "ложк": "spoon",
    "миск": "bowl", "тарелк": "bowl", "пиал": "bowl",
    "банан": "banana", "яблок": "apple", "яблочк": "apple",
    "сэндвич": "sandwich", "бутерброд": "sandwich",
    "апельсин": "orange", "брокколи": "broccoli", "морков": "carrot",
    "хот-дог": "hot dog", "хотдог": "hot dog", "пицц": "pizza",
    "пончик": "donut", "торт": "cake", "пирожн": "cake",

    # Мебель
    "стул": "chair", "кресл": "chair", "табурет": "chair",
    "диван": "couch", "соф": "couch",
    "растени": "potted plant", "цветок": "potted plant", "цвет": "potted plant",
    "кроват": "bed", "постел": "bed",
    "стол": "dining table", "столик": "dining table",
    "туалет": "toilet", "унитаз": "toilet",

    # Электроника
    "телевизор": "tv", "тв": "tv", "монитор": "tv", "экран": "tv",
    "ноутбук": "laptop", "ноут": "laptop", "компьютер": "laptop", "комп": "laptop", "лэптоп": "laptop",
    "мыш": "mouse", "мышк": "mouse",
    "пульт": "remote",
    "клавиатур": "keyboard", "клав": "keyboard",
    "телефон": "cell phone", "смартфон": "cell phone", "мобильник": "cell phone", "сотов": "cell phone",
    "микроволновк": "microwave", "свч": "microwave",
    "духовк": "oven", "печ": "oven",
    "тостер": "toaster", "раковин": "sink", "умывальник": "sink", "мойк": "sink",
    "холодильник": "refrigerator",

    # Прочие предметы
    "книг": "book", "книжк": "book", "учебник": "book",
    "час": "clock", "часик": "clock", "будильник": "clock",
    "ваз": "vase", "вазочк": "vase",
    "ножниц": "scissors",
    "фен": "hair drier", "щетк": "toothbrush",
}

COCO_CATEGORIES = {
    "транспорт": {"car", "bus", "truck", "motorcycle", "bicycle", "train", "airplane", "boat"},
    "животные": {"cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bird"},
    "звери": {"cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"},
    "птицы": {"bird"},
    "посуда": {"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"},
    "еда": {"banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"},
    "фрукты": {"banana", "apple", "orange"},
    "мебель": {"chair", "couch", "bed", "dining table"},
    "электроника": {"laptop", "cell phone", "tv", "mouse", "keyboard", "microwave"},
}

IGNORE_WORDS = {
    "найди", "найти", "покажи", "показать", "посчитай", "сосчитай", "сколько",
    "только", "лишь", "где", "на", "фото", "фотографии", "картинке", "снимке",
    "изображении", "объект", "объекты", "объектов", "все", "всё", "тут", "здесь",
    "есть", "ли", "присутствуют", "что", "пожалуйста", "какие", "в", "и", "или",
    "с", "без", "по", "запросу", "кадр", "кадре", "плиз", "view", "find", "show"
}

def extract_coco_targets_from_text(query: str) -> Set[str]:
    """
    Parse user prompt to identify which specific COCO classes are requested.
    Returns empty set if query is generic (e.g. 'найди объекты', 'что на фото', '').
    """
    if not query:
        return set()
    
    clean = query.lower().strip()
    targets = set()

    # Проверяем группы классов
    for cat_name, cat_classes in COCO_CATEGORIES.items():
        if cat_name in clean:
            targets.update(cat_classes)

    # Разбиваем текст на слова
    words = re.findall(r'[a-zA-Zа-яА-ЯёЁ]+', clean)
    
    # Сначала проверяем длинные основы, чтобы находить более конкретные слова, например «автобус» перед «авто»
    sorted_stems = sorted(COCO_STEMS.items(), key=lambda x: len(x[0]), reverse=True)

    for w in words:
        if w in IGNORE_WORDS:
            continue

        # Проверяем точное совпадение с английским названием класса
        if w in COCO_CLASSES:
            targets.add(w)
            continue

        # Проверяем русские основы слов
        for stem, cls_name in sorted_stems:
            if w.startswith(stem) or (len(w) >= 4 and stem.startswith(w)):
                targets.add(cls_name)
                break

    return targets


class YOLOv8Detector:
    def __init__(self, model_path: str):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def detect(
        self,
        img_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        filter_classes: Optional[Set[str]] = None
    ) -> Tuple[np.ndarray, Dict[str, int], Dict[str, int]]:
        """Находит объекты на изображении OpenCV и при необходимости ограничивает результат указанными классами.

        Параметры: img_bgr — исходное изображение, conf_threshold — порог уверенности, nms_threshold — порог IoU при подавлении пересекающихся рамок. При пустом filter_classes учитываются все классы.

        Возвращает изображение с рамками, число объектов по запрошенным классам и число объектов по всем найденным классам."""
        orig_h, orig_w = img_bgr.shape[:2]

        # Масштабируем изображение и дополняем полями до 640 × 640
        input_size = 640
        scale = min(input_size / orig_w, input_size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        pad_x = (input_size - new_w) // 2
        pad_y = (input_size - new_h) // 2
        canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized

        # Нормализуем изображение и меняем порядок измерений с (H, W, C) на (1, C, H, W)
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)

        # Запускаем модель
        outputs = self.session.run([self.output_name], {self.input_name: blob})[0]
        # Преобразуем выход с формы (1, 84, 8400) к (8400, 84)
        predictions = np.transpose(outputs[0], (1, 0))

        boxes = []
        confidences = []
        class_ids = []

        for row in predictions:
            classes_scores = row[4:]
            class_id = int(np.argmax(classes_scores))
            score = float(classes_scores[class_id])
            if score >= conf_threshold:
                cx, cy, w, h = row[0], row[1], row[2], row[3]
                # Пересчитываем координаты относительно левого верхнего угла
                x1 = int((cx - w / 2 - pad_x) / scale)
                y1 = int((cy - h / 2 - pad_y) / scale)
                bw = int(w / scale)
                bh = int(h / scale)
                boxes.append([x1, y1, bw, bh])
                confidences.append(score)
                class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

        annotated_img = img_bgr.copy()
        filtered_counts: Dict[str, int] = {}
        all_detected_counts: Dict[str, int] = {}

        has_filter = filter_classes is not None and len(filter_classes) > 0

        # Цвета рамок для разных классов
        COLORS = [
            (0, 215, 255),  # Золотисто-жёлтый для людей
            (0, 140, 255),  # Оранжевый для транспорта
            (255, 100, 0),  # Синий
            (50, 205, 50),  # Зелёный
            (180, 105, 255),# Розово-фиолетовый
            (0, 255, 255),  # Голубой
            (128, 0, 128),  # Фиолетовый
        ]

        if len(indices) > 0:
            for i in indices.flatten():
                cls_id = class_ids[i]
                name_en = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
                name_ru = COCO_RU.get(name_en, name_en)
                
                # Добавляем объект в общий счётчик
                all_detected_counts[name_ru] = all_detected_counts.get(name_ru, 0) + 1

                # При включённом фильтре проверяем, запрошен ли этот класс
                if has_filter and (name_en not in filter_classes):
                    # Пропускаем отрисовку рамки для незапрошенного объекта
                    continue

                # Обновляем счётчик отфильтрованных объектов
                filtered_counts[name_ru] = filtered_counts.get(name_ru, 0) + 1
                
                # Рисуем рамки для объектов, прошедших фильтр
                x, y, w, h = boxes[i]
                color = COLORS[cls_id % len(COLORS)]
                cv2.rectangle(annotated_img, (x, y), (x + w, y + h), color, 2)
                
                # Подписываем класс и уверенность модели
                label = f"{name_ru} {confidences[i]:.2f}"
                (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Рисуем фон, чтобы подпись оставалась читаемой
                label_y1 = max(0, y - lh - 6)
                label_y2 = y
                cv2.rectangle(annotated_img, (x, label_y1), (x + lw + 6, label_y2), color, -1)
                cv2.putText(annotated_img, label, (x + 3, label_y2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        return annotated_img, filtered_counts, all_detected_counts


def build_detection_summary(
    user_query: str,
    filtered_counts: Dict[str, int],
    all_detected: Dict[str, int],
    filter_classes: Optional[Set[str]]
) -> str:
    """Формирует описание найденных объектов на русском языке."""
    has_filter = filter_classes is not None and len(filter_classes) > 0
    total_filtered = sum(filtered_counts.values())
    total_all = sum(all_detected.values())

    # Обработка запроса с фильтром по классам
    if has_filter:
        target_names_ru = [COCO_RU.get(c, c) for c in filter_classes]
        target_str = ", ".join(target_names_ru)

        lines = [
            f"🔍 **Результаты распознавания по запросу «{user_query}»**:",
            f"🎯 Фильтр поиска: **{target_str}**",
        ]

        if total_filtered > 0:
            lines.append(f"Найдено запрошенных объектов: **{total_filtered}**\n")
            for name, cnt in sorted(filtered_counts.items(), key=lambda x: -x[1]):
                lines.append(f"• **{name}**: {cnt}")
            lines.append(f"\n✅ Ограничивающие рамки (bounding boxes) нанесены **только для запрошенных объектов: {target_str}**.")
        else:
            lines.append(f"\n❌ Запрошенные объекты (**{target_str}**) на данном изображении **не обнаружены**.")

        # Упоминаем найденные объекты, исключённые фильтром
        other_objects = {k: v for k, v in all_detected.items() if k not in filtered_counts}
        if other_objects:
            other_str = ", ".join([f"{k}: {v}" for k, v in other_objects.items()])
            lines.append(f"\n💡 _(Другие объекты на фото, скрытые по вашему фильтру: {other_str})_")

        return "\n".join(lines)

    # Обработка запроса без фильтра по классам
    else:
        if total_all > 0:
            items_str = ", ".join([f"**{k}**: {v}" for k, v in sorted(all_detected.items(), key=lambda x: -x[1])])
            return (
                f"🔍 **Результаты детекции YOLOv8 (все объекты)**:\n"
                f"Всего обнаружено объектов: **{total_all}**\n\n"
                f"{items_str}\n\n"
                f"Ограничивающие рамки (bounding boxes) и метки нанесены на все распознанные объекты."
            )
        else:
            return "🔍 На данном изображении объектов поддерживаемых классов COCO с достаточной уверенностью не обнаружено."
