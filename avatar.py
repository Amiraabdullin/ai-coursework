import os
import io
import time
import math
import asyncio
from typing import Tuple, Optional, Dict, Any
import numpy as np
import cv2
import av
import edge_tts

AVATARS_DIR = os.path.join(os.path.dirname(__file__), "static", "avatars")
VIDEOS_DIR = os.path.join(os.path.dirname(__file__), "static", "videos")
os.makedirs(AVATARS_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)

ANNA_IMAGE_PATH = os.path.join(AVATARS_DIR, "avatar_girl.jpg")

ANNA_CONFIG = {
    "id": "girl",
    "name": "Анна (ИИ-Ассистент)",
    "type": "human",
    "image": "/static/avatars/avatar_girl.jpg",
    "voice": "ru-RU-SvetlanaNeural",
    # Субпиксельные параметры линии смыкания губ с учётом позы головы Анны
    "cx": 252.0,
    "rx": 34.0,
    "poly_coeffs": [-0.00177402, 1.01608715, 174.49539677]
}

AVATAR_PRESETS = {
    "girl": ANNA_CONFIG
}

# Детектор лиц YuNet для пользовательских аватаров
YUNET_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_detection_yunet.onnx")
face_detector = None
if os.path.exists(YUNET_MODEL_PATH):
    try:
        face_detector = cv2.FaceDetectorYN.create(YUNET_MODEL_PATH, "", (512, 512), 0.45, 0.3, 5000)
    except Exception as e:
        print(f"[YuNet Init Note] {e}")

def load_avatar_image(avatar_input: str) -> np.ndarray:
    """Загружает аватар по идентификатору, локальному или веб-пути либо из данных Base64. Возвращает изображение BGR размером 512 × 512."""
    base_img = None
    if not avatar_input or avatar_input == "girl":
        if os.path.exists(ANNA_IMAGE_PATH):
            base_img = cv2.imdecode(np.fromfile(ANNA_IMAGE_PATH, dtype=np.uint8), cv2.IMREAD_COLOR)
    elif str(avatar_input).startswith("data:image/"):
        try:
            import base64
            encoded = avatar_input.split(",", 1)[1]
            img_bytes = base64.b64decode(encoded)
            base_img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"[Load Base64 Avatar Error] {e}")
    else:
        candidate = str(avatar_input)
        if candidate.startswith("/static/") or candidate.startswith("\\static\\"):
            candidate = os.path.join(os.path.dirname(__file__), candidate.lstrip("/\\"))
        if os.path.exists(candidate):
            base_img = cv2.imdecode(np.fromfile(candidate, dtype=np.uint8), cv2.IMREAD_COLOR)
        elif os.path.exists(os.path.join(AVATARS_DIR, os.path.basename(candidate))):
            base_img = cv2.imdecode(np.fromfile(os.path.join(AVATARS_DIR, os.path.basename(candidate)), dtype=np.uint8), cv2.IMREAD_COLOR)

    if base_img is None:
        base_img = cv2.imdecode(np.fromfile(ANNA_IMAGE_PATH, dtype=np.uint8), cv2.IMREAD_COLOR)

    # Вырезаем квадрат по центру и приводим его к размеру 512 × 512
    h, w = base_img.shape[:2]
    if h != 512 or w != 512:
        min_dim = min(h, w)
        sy = (h - min_dim) // 2
        sx = (w - min_dim) // 2
        cropped = base_img[sy:sy + min_dim, sx:sx + min_dim]
        base_img = cv2.resize(cropped, (512, 512), interpolation=cv2.INTER_LANCZOS4)

    return base_img

def extract_avatar_mouth_params(base_img: np.ndarray, is_anna: bool) -> Tuple[float, float, np.ndarray]:
    """Возвращает cx, rx и одномерный массив seam_y_col типа float32. Массив содержит координату Y линии смыкания губ для каждого из 512 столбцов изображения."""
    w = 512
    if is_anna:
        poly_seam = np.poly1d(ANNA_CONFIG["poly_coeffs"])
        seam_y_col = np.array([poly_seam(x) for x in range(w)], dtype=np.float32)
        return ANNA_CONFIG["cx"], ANNA_CONFIG["rx"], seam_y_col

    # Параметры пользовательского аватара по умолчанию
    cx = 256.0
    cy = 320.0
    rx = 36.0
    slope = 0.0

    if face_detector is not None:
        try:
            face_detector.setInputSize((512, 512))
            faces = face_detector.detect(base_img)
            if faces[1] is not None and len(faces[1]) > 0:
                best_face = max(faces[1], key=lambda f: f[2] * f[3])
                xr, yr = float(best_face[10]), float(best_face[11])
                xl, yl = float(best_face[12]), float(best_face[13])
                cx = (xr + xl) / 2.0
                cy = (yr + yl) / 2.0
                rx = max(18.0, min(65.0, abs(xl - xr) / 2.0))
                raw_slope = (yl - yr) / max(1.0, xl - xr)
                slope = float(np.clip(raw_slope, -0.4, 0.4))
        except Exception as e:
            print(f"[YuNet Detection Note] {e}")

    seam_y_col = np.array([cy + slope * (x - cx) for x in range(w)], dtype=np.float32)
    return cx, rx, seam_y_col

def extract_avatar_eye_params(base_img: np.ndarray, is_anna: bool):
    """Вычисляет координаты центра и радиусы глаз для моргания и изменения взгляда."""
    if is_anna:
        return [
            {'cx': 221.7, 'cy': 216.7, 'rx': 18.0, 'ry': 11.0},
            {'cx': 310.0, 'cy': 232.2, 'rx': 18.0, 'ry': 11.0}
        ]
    if face_detector is not None:
        try:
            face_detector.setInputSize((512, 512))
            faces = face_detector.detect(base_img)
            if faces[1] is not None and len(faces[1]) > 0:
                best_face = max(faces[1], key=lambda f: f[2] * f[3])
                xr, yr = float(best_face[4]), float(best_face[5])
                xl, yl = float(best_face[6]), float(best_face[7])
                dist = np.hypot(xl - xr, yl - yr)
                erx = max(12.0, min(26.0, dist * 0.18))
                ery = max(8.0, min(18.0, erx * 0.62))
                return [
                    {'cx': xr, 'cy': yr, 'rx': erx, 'ry': ery},
                    {'cx': xl, 'cy': yl, 'rx': erx, 'ry': ery}
                ]
        except Exception as e:
            print(f"[Eye Detection Note] {e}")

    return [
        {'cx': 220.0, 'cy': 220.0, 'rx': 18.0, 'ry': 11.0},
        {'cx': 310.0, 'cy': 225.0, 'rx': 18.0, 'ry': 11.0}
    ]

def generate_blink_curve(total_frames: int, fps: int = 25, envelope: Optional[np.ndarray] = None) -> np.ndarray:
    """Задаёт естественное моргание каждые 2,8–4,2 секунды с учётом пауз в речи."""
    curve = np.zeros(total_frames, dtype=np.float32)
    duration = total_frames / float(fps)
    t = 1.0

    while t < duration - 0.35:
        best_t = t
        if envelope is not None:
            f_center = int(t * fps)
            f_window = range(max(0, f_center - 10), min(total_frames, f_center + 11))
            best_f = min(f_window, key=lambda f: envelope[f])
            best_t = best_f / float(fps)

        start_f = int(best_t * fps)
        pattern = [0.35, 0.95, 0.70, 0.20]
        for idx, val in enumerate(pattern):
            f = start_f + idx
            if 0 <= f < total_frames:
                curve[f] = max(curve[f], val)

        t = best_t + 3.2

    return curve

def generate_gaze_trajectory(total_frames: int, fps: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """Создаёт мелкие движения взгляда на величину от −0,8 до 0,8 пикселя."""
    gaze_x = np.zeros(total_frames, dtype=np.float32)
    gaze_y = np.zeros(total_frames, dtype=np.float32)
    interval = int(1.8 * fps)
    cur_x, cur_y = 0.0, 0.0
    tgt_x, tgt_y = 0.0, 0.0
    rng = np.random.RandomState(42)

    for i in range(total_frames):
        if i % interval == 0:
            tgt_x = float(rng.uniform(-0.8, 0.8))
            tgt_y = float(rng.uniform(-0.4, 0.4))
        cur_x = cur_x * 0.88 + tgt_x * 0.12
        cur_y = cur_y * 0.88 + tgt_y * 0.12
        gaze_x[i] = cur_x
        gaze_y[i] = cur_y

    return gaze_x, gaze_y

# Синтез речи и огибающая движения губ
async def synthesize_speech(text: str, voice: str, output_path: str):
    """Синтезирует MP3 через Edge TTS с повторами и резервным способом."""
    clean_text = text.strip()
    if not clean_text:
        clean_text = "Привет!"

    voices_to_try = [voice, "ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"]
    # Убираем дубликаты, сохраняя исходный порядок
    seen = set()
    candidate_voices = [v for v in voices_to_try if not (v in seen or seen.add(v))]

    last_error = None
    for v in candidate_voices:
        for attempt in range(2):
            try:
                comm = edge_tts.Communicate(clean_text, v)
                await comm.save(output_path)
                if os.path.exists(output_path) and os.path.getsize(output_path) > 300:
                    return
            except Exception as e:
                last_error = e
                await asyncio.sleep(0.6 * (attempt + 1))

    if last_error:
        print(f"[TTS Synthesis Note] {last_error}")
        raise last_error

def decode_audio_samples(mp3_path: str, target_rate: int = 16000) -> Tuple[np.ndarray, float]:
    """Преобразует MP3 в одноканальный массив NumPy типа float32 с частотой 16 кГц."""
    container = av.open(mp3_path)
    resampler = av.AudioResampler(format='s16', layout='mono', rate=target_rate)
    
    samples = []
    for frame in container.decode(audio=0):
        for rframe in resampler.resample(frame):
            samples.append(rframe.to_ndarray())
            
    for rframe in resampler.resample(None):
        samples.append(rframe.to_ndarray())
        
    container.close()
    
    if not samples:
        return np.zeros(target_rate, dtype=np.float32), 1.0
        
    raw = np.concatenate(samples, axis=1)[0].astype(np.float32) / 32768.0
    duration = len(raw) / float(target_rate)
    return raw, duration

def compute_lip_envelope(audio_data: np.ndarray, duration: float, fps: int = 25) -> np.ndarray:
    """Вычисляет для каждого кадра нормализованную и сглаженную степень открытия рта."""
    total_frames = max(1, int(duration * fps))
    sample_rate = 16000
    samples_per_frame = sample_rate / fps
    
    raw_rms = []
    for i in range(total_frames):
        s_start = int(i * samples_per_frame)
        s_end = min(len(audio_data), int((i + 1) * samples_per_frame))
        if s_start >= len(audio_data):
            raw_rms.append(0.0)
            continue
        chunk = audio_data[s_start:s_end]
        if len(chunk) == 0:
            raw_rms.append(0.0)
        else:
            rms = np.sqrt(np.mean(chunk**2))
            raw_rms.append(rms)
            
    raw_rms = np.array(raw_rms)
    p95 = np.percentile(raw_rms, 95) if len(raw_rms) > 0 else 1.0
    if p95 < 1e-4:
        p95 = 1.0
        
    norm_rms = np.clip(raw_rms / p95, 0.0, 1.0)
    
    # Сглаживаем фазы нарастания и спада, чтобы избежать рывков
    smoothed = []
    cur = 0.0
    for val in norm_rms:
        if val > cur:
            cur = cur * 0.40 + val * 0.60  # Быстро увеличиваем открытие рта на слогах
        else:
            cur = cur * 0.72 + val * 0.28  # Плавно закрываем рот в паузах
        smoothed.append(cur)
        
    return np.array(smoothed)

# Отрисовка кадров аватара
def render_avatar_frame(
    base_img: np.ndarray,
    open_val: float,
    frame_idx: int,
    fps: int,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    cx: float,
    rx: float,
    seam_y_2d: np.ndarray,
    eyes: list,
    blink_val: float,
    gaze_x: float,
    gaze_y: float
) -> np.ndarray:
    """Отрисовывает кадр со смещением взгляда, морганием, движением губ и головы. Наклон головы влияет на блики и рассеянное освещение."""
    h, w = 512, 512
    t = frame_idx / float(fps)

    # Глаза, микродвижения взгляда и смыкание век
    map_x = x_coords.copy()
    map_y = y_coords.copy()

    for eye in eyes:
        ex, ey = eye["cx"], eye["cy"]
        erx, ery = eye["rx"], eye["ry"]
        dx = (x_coords - ex) / erx
        dy_eye = (y_coords - ey) / ery
        r2 = dx**2 + dy_eye**2

        # Сдвигаем область радужки, чтобы изменить направление взгляда
        eyeball_mask = np.clip(1.0 - r2, 0.0, 1.0)
        map_x += gaze_x * eyeball_mask * 0.7
        map_y += gaze_y * eyeball_mask * 0.5

        # Опускаем верхнее веко к нижнему при моргании
        if blink_val > 0.02:
            aperture_y = (y_coords - (ey - ery * 0.8)) / (ery * 1.5)
            x_factor = np.cos(np.clip(dx, -1.0, 1.0) * (np.pi / 2.0)) * (np.abs(dx) < 1.0)
            max_drop = ery * 1.35 * blink_val * x_factor
            weight = np.clip(1.0 - aperture_y, 0.0, 1.0) * (aperture_y >= 0.0) * (aperture_y <= 1.0)
            map_y -= max_drop * weight

    eye_frame = cv2.remap(base_img, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)

    # Рот и раскрытие губ по линии смыкания
    if open_val > 0.02:
        dy_max = 12.0  # Максимальное открытие рта в пикселях
        dy = dy_max * open_val

        # Уменьшаем открытие от центра рта к уголкам
        dist_x = np.abs(x_coords - cx) / rx
        weight_x = np.clip(1.0 - dist_x**2, 0.0, 1.0)

        # Слегка поднимаем верхнюю губу, максимум примерно на 1,5 пикселя
        lift_up = 1.5 * open_val * weight_x
        # Опускаем нижнюю губу, максимум примерно на 10,5 пикселя
        drop_down = dy * weight_x

        # Учитываем наклон линии губ при вычислении границ щели
        gap_top = seam_y_2d - lift_up
        gap_bot = seam_y_2d + drop_down

        m_x = x_coords.copy()
        m_y = y_coords.copy()

        # Нижняя губа и подбородок под границей щели
        chin_mask = (y_coords >= gap_bot) & (weight_x > 0)
        chin_dist = np.clip((y_coords - gap_bot) / 42.0, 0.0, 1.0)
        chin_decay = np.cos(chin_dist * (np.pi / 2))
        m_y[chin_mask] = y_coords[chin_mask] - (drop_down * chin_decay)[chin_mask]

        # Верхняя губа над границей щели
        up_mask = (y_coords <= gap_top) & (weight_x > 0)
        up_dist = np.clip((gap_top - y_coords) / 14.0, 0.0, 1.0)
        up_decay = np.cos(up_dist * (np.pi / 2))
        m_y[up_mask] = y_coords[up_mask] + (lift_up * up_decay)[up_mask]

        # Деформируем изображение лица
        warped = cv2.remap(eye_frame, m_x, m_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)

        # Заполняем щель между раскрытыми губами
        in_gap = (y_coords > gap_top) & (y_coords < gap_bot) & (weight_x > 0.04)

        if np.any(in_gap) and open_val > 0.05:
            gap_height = np.maximum(gap_bot - gap_top, 1.0)
            norm_y = (y_coords - gap_top) / gap_height

            interior = np.zeros_like(base_img, dtype=np.float32)

            # Тёмная бордовая тень внутри рта
            interior[in_gap] = [18, 12, 35]

            # Верхний ряд зубов цвета слоновой кости
            teeth_mask = in_gap & (norm_y >= 0.10) & (norm_y <= 0.48) & (dist_x < 0.72)
            teeth_arch = np.clip(1.0 - (dist_x / 0.72)**2, 0.55, 1.0)
            teeth_b = 208.0 * teeth_arch
            teeth_g = 218.0 * teeth_arch
            teeth_r = 228.0 * teeth_arch

            teeth_grad = np.sin(np.clip((norm_y - 0.10) / 0.38, 0.0, 1.0) * np.pi)
            t_factor = (teeth_grad * 0.35 + 0.65)

            for c_idx, val in enumerate([teeth_b, teeth_g, teeth_r]):
                channel = interior[:, :, c_idx]
                channel[teeth_mask] = (val * t_factor)[teeth_mask]
                interior[:, :, c_idx] = channel

            # Обозначаем границу между центральными резцами
            center_sep = (np.abs(x_coords - cx) < 0.75) & teeth_mask
            interior[center_sep] *= 0.82

            interior_blur = cv2.GaussianBlur(interior, (3, 3), 0.8)

            # Сглаживаем края маски щели
            gap_alpha = cv2.GaussianBlur(in_gap.astype(np.float32), (3, 3), 0.7)[:, :, np.newaxis]

            face_frame = (warped.astype(np.float32) * (1.0 - gap_alpha) + interior_blur * gap_alpha)
            face_frame = np.clip(face_frame, 0, 255).astype(np.uint8)
        else:
            face_frame = warped
    else:
        face_frame = eye_frame

    # Движения головы при дыхании, покачивании и речи
    breath_y = math.sin(t * (2.0 * math.pi / 3.6)) * 0.80
    sway_x = math.sin(t * (2.0 * math.pi / 4.4)) * 1.50 + math.cos(t * (2.0 * math.pi / 2.2)) * 0.55
    sway_y = math.cos(t * (2.0 * math.pi / 3.5)) * 0.90 + breath_y
    nod_y = open_val * 0.85
    roll_deg = math.sin(t * (2.0 * math.pi / 5.1)) * 0.32

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), roll_deg, 1.0)
    M[0, 2] += sway_x
    M[1, 2] += (sway_y + nod_y)

    moved_frame = cv2.warpAffine(face_frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Меняем рассеянное освещение и блики
    norm_x = (x_coords - 256.0) / 256.0
    norm_y = (y_coords - 256.0) / 256.0
    light_factor = 1.0 + 0.022 * (norm_x * (sway_x / 2.0) + norm_y * (sway_y / 2.0))
    final_frame = np.clip(moved_frame.astype(np.float32) * light_factor[:, :, np.newaxis], 0, 255).astype(np.uint8)

    return final_frame

# Основные этапы создания видео
async def generate_avatar_video_file(
    avatar_id_or_path: str = "girl",
    text: str = "",
    voice: Optional[str] = None
) -> Tuple[str, float]:
    """Создаёт видео говорящего аватара из встроенного или загруженного изображения. Определяет ориентиры лица и синхронизирует движения губ со звуком. Возвращает URL видео и его длительность в секундах."""
    timestamp = int(time.time() * 1000)
    temp_mp3 = os.path.join(VIDEOS_DIR, f"temp_{timestamp}.mp3")
    out_mp4_name = f"avatar_{timestamp}.mp4"
    out_mp4_path = os.path.join(VIDEOS_DIR, out_mp4_name)

    is_anna = (avatar_id_or_path == "girl" or not avatar_id_or_path or avatar_id_or_path == "/static/avatars/avatar_girl.jpg")
    selected_voice = voice or (ANNA_CONFIG["voice"] if is_anna else "ru-RU-SvetlanaNeural")

    # Загружаем изображение Анны или пользовательский портрет
    base_img = load_avatar_image(avatar_id_or_path)
    h, w = 512, 512

    # Определяем положение глаз и линии смыкания губ
    cx, rx, seam_y_col = extract_avatar_mouth_params(base_img, is_anna=is_anna)
    seam_y_2d = np.repeat(seam_y_col[np.newaxis, :], h, axis=0)
    eyes = extract_avatar_eye_params(base_img, is_anna=is_anna)

    # Озвучиваем текст с помощью Edge TTS
    await synthesize_speech(text, selected_voice, temp_mp3)

    # Декодируем звук и рассчитываем огибающую движения губ
    audio_data, duration = decode_audio_samples(temp_mp3, target_rate=16000)
    fps = 25
    envelope = compute_lip_envelope(audio_data, duration, fps=fps)
    total_frames = len(envelope)

    # Заранее рассчитываем моргание и микродвижения взгляда
    blink_curve = generate_blink_curve(total_frames, fps=fps, envelope=envelope)
    gaze_x, gaze_y = generate_gaze_trajectory(total_frames, fps=fps)

    # Заранее создаём сетку координат
    y_coords, x_coords = np.mgrid[0:h, 0:w].astype(np.float32)

    # Настраиваем контейнер MP4 с кодеками H.264 и AAC через PyAV
    out_container = av.open(out_mp4_path, mode='w')

    vstream = out_container.add_stream('libx264', rate=fps)
    vstream.width = 512
    vstream.height = 512
    vstream.pix_fmt = 'yuv420p'
    vstream.options = {'preset': 'ultrafast', 'crf': '22'}

    astream = out_container.add_stream('aac', rate=44100)
    astream.layout = 'stereo'
    audio_resampler = av.AudioResampler(format='fltp', layout='stereo', rate=44100)

    # Перекодируем звуковую дорожку
    in_audio = av.open(temp_mp3)
    in_astream = in_audio.streams.audio[0]
    for packet in in_audio.demux(in_astream):
        for aframe in packet.decode():
            for rframe in audio_resampler.resample(aframe):
                for opacket in astream.encode(rframe):
                    out_container.mux(opacket)

    for rframe in audio_resampler.resample(None):
        for opacket in astream.encode(rframe):
            out_container.mux(opacket)
    in_audio.close()

    # Отрисовываем каждый кадр анимации
    for i in range(total_frames):
        open_val = float(envelope[i])
        b_val = float(blink_curve[i])
        gx = float(gaze_x[i])
        gy = float(gaze_y[i])

        frame_bgr = render_avatar_frame(
            base_img, open_val, i, fps, x_coords, y_coords,
            cx, rx, seam_y_2d, eyes, b_val, gx, gy
        )

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        video_frame = av.VideoFrame.from_ndarray(frame_rgb, format='rgb24')
        video_frame.pts = i

        for packet in vstream.encode(video_frame):
            out_container.mux(packet)

    # Записываем оставшиеся кадры из буфера кодировщика
    for packet in vstream.encode(None):
        out_container.mux(packet)

    out_container.close()

    # Удаляем временный MP3
    try:
        if os.path.exists(temp_mp3):
            os.remove(temp_mp3)
    except Exception:
        pass

    return f"/static/videos/{out_mp4_name}", duration
