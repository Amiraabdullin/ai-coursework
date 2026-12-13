# Искусственный интеллект

Амир Абдуллин, группа 831-71, КНИТУ.

## Лабораторные материалы

1. [Развёртывание Local WebUI и базовый диалог](labs/01-webui/)
2. [Запуск модели с контекстом из базы знаний (RAG)](labs/02-rag/)
3. [Распознавание объектов на фотографии](labs/03-photo-detection/)
4. [Голосовой ассистент](labs/04-voice/)
5. [Генерация изображения по описанию](labs/05-photo-generation/)
6. [Видео говорящего аватара с Lip-sync](labs/06-video-lipsync/)

[Подготовка данных для регрессии](labs/regression/california_housing.py) — дополнительный учебный пример на California Housing.

## Курсовая работа

[Пояснительная записка](coursework/Пояснительная_записка.docx) — «Анализ тональности и прогнозирование рейтинга товаров на основе текстовых отзывов».

Модуль Local WebUI продолжает лабораторную работу с локальным ИИ-интерфейсом. Он определяет тональность и прогнозирует рейтинг, показывает тональность по аспектам с цитатами и обрабатывает CSV, TSV и TXT. Отзыв со скриншота можно сверить и исправить перед анализом. Результаты пакетного анализа можно отфильтровать и выгрузить в CSV.

[Презентация к защите](coursework/Защита_курсовой_Абдуллин_831-71.pptx) — 10 слайдов с текстом выступления в заметках докладчика.

Для печати подготовлены [пояснительная записка в PDF](coursework/coursework-print.pdf) и [лист с QR-кодом](coursework/repository-qr.pdf). Для показа в WebUI есть [тестовый скриншот и файл отзывов](coursework/demo/).

## Запуск в Windows

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
~~~

Откройте [Local WebUI](http://127.0.0.1:8000/) и выберите режим «Анализ отзывов и рейтинг». Для OCR нужен русский язык распознавания в Windows. Для комментария к отзыву и дополнительных режимов запустите Ollama с моделями ministral-3:3b, qwen2.5:3b и nomic-embed-text. Модель классификации включена в репозиторий. Для сохранения аналитики и поиска RAG используется PostgreSQL с pgvector. Параметры подключения задаются через PGHOST, PGPORT, PGDATABASE, PGUSER и PGPASSWORD. Дополнительные модели для компьютерного зрения доступны в [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) и [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Поместите yolov8s.onnx и face_detection_yunet.onnx в models/.

## Воспроизведение экспериментов

1. Сохраните файл women-clothing-accessories.3-class.balanced.csv из [RuReviews](https://github.com/sismetanin/rureviews) как data/rureviews.csv.
2. Установите зависимости из experiments/requirements.txt.
3. Запустите python experiments/train_and_eval.py из корня репозитория.
4. Для проверки OCR выполните python experiments/run_review_ocr_trial.py . experiments/ocr_trial_run.json на Windows с локальным OCR и Ollama.

В experiments/ сохранены метрики основного эксперимента, разбиения по группам одинаковых текстов и проверки OCR на 24 карточках.
