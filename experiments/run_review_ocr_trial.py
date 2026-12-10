import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

project = Path(sys.argv[1])
output = Path(sys.argv[2])
sys.path.insert(0, str(project))
from app import extract_review_from_screenshot
from experiments.train_and_eval import load_dataset
from sentiment_rating import analyze_review

font_dir = Path(r'C:\Windows\Fonts')
small_font = ImageFont.truetype(str(font_dir / 'arial.ttf'), 18)
body_font = ImageFont.truetype(str(font_dir / 'arial.ttf'), 24)
bold_font = ImageFont.truetype(str(font_dir / 'arialbd.ttf'), 22)


def wrap(text, width):
    lines = ['']
    for word in text.split():
        candidate = f'{lines[-1]} {word}'.strip()
        if lines[-1] and body_font.getlength(candidate) > width:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def render(text, profile):
    lines = wrap(text, 545)
    image = Image.new('RGB', (640, 200 + len(lines)*32), '#f3f5f8')
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((14, 14, 625, image.height-15), radius=15, fill='#ffffff', outline='#dde1e6', width=2)
    draw.ellipse((35,35,74,74),fill='#dce6f1')
    draw.text((90, 34), 'Покупатель', font=bold_font, fill='#16202b')
    draw.text((90, 63), '12 отзывов', font=small_font, fill='#415064')
    draw.text((43, 107), '12 ноября 2026', font=small_font, fill='#415064')
    draw.multiline_text((43, 142), '\n'.join(lines), font=body_font, fill='#15202b', spacing=5)
    draw.text((43, 155 + len(lines)*32), 'Полезно?', font=small_font, fill='#415064')
    buf = io.BytesIO()
    if profile == 'jpeg':
        new_width = 390
        image = image.resize((new_width, round(image.height*new_width/image.width)), Image.Resampling.LANCZOS)
        image.save(buf, format='JPEG', quality=45)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
    image.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def normalize(text):
    return ' '.join(text.casefold().split())


def distance(left, right):
    previous = list(range(len(right)+1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(a != b)))
        previous = row
    return previous[-1]


def evaluate(record):
    report = analyze_review(record['text'], use_llm=False)
    try:
        recognized = extract_review_from_screenshot(record['image'])
    except Exception as exc:
        print(f"OCR call failed ({record['id']}): {type(exc).__name__}: {exc}", flush=True)
        raise
    predicted = analyze_review(recognized, use_llm=False) if recognized else None
    truth = normalize(record['text'])
    observed = normalize(recognized)
    return {
        'id':record['id'], 'profile':record['profile'], 'reference':record['label'],
        'reference_text': record['text'], 'extracted_text':recognized,
        'source_sentiment':report['sentiment'], 'ocr_sentiment':predicted['sentiment'] if predicted else None,
        'source_rating':report['predicted_rating'], 'ocr_rating':predicted['predicted_rating'] if predicted else None,
        'distance':distance(truth, observed), 'source_chars':len(truth),
    }


def summarize(rows):
    labels = ['positive','neutral','negative']
    truth = [row['reference'] for row in rows]
    before = [row['source_sentiment'] for row in rows]
    after = [row['ocr_sentiment'] or 'unreadable' for row in rows]
    delta = [abs(row['ocr_rating']-row['source_rating']) for row in rows if row['ocr_rating'] is not None]
    return dict(n=len(rows), read=sum(bool(row['extracted_text']) for row in rows), exact=sum(row['distance']==0 for row in rows),
        cer=sum(row['distance'] for row in rows)/sum(row['source_chars'] for row in rows),
        same_class=sum(a==b for a,b in zip(before, after)),
        accuracy_src=accuracy_score(truth,before), accuracy_ocr=accuracy_score(truth,after),
        f1_src=f1_score(truth,before,labels=labels,average='macro',zero_division=0),
        f1_ocr=f1_score(truth,after,labels=labels,average='macro',zero_division=0),
        mean_rating_delta=sum(delta)/len(delta) if delta else None)


data = load_dataset()
train, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data['sentiment'])
subset = test.loc[(~test['clean_review'].isin(set(train['clean_review']))) & test['char_count'].between(48,137)]
subset = subset[subset['review'].str.contains(r'[А-Яа-яЁё]',regex=True) & ~subset['review'].str.contains(r'[\r\n\t]',regex=True)]
rng = np.random.default_rng(42)
records = []
for label in ['negative','neutral','positive']:
    rows = subset[subset['sentiment']==label].sort_index().drop_duplicates(subset='clean_review')
    chosen = rows.iloc[rng.choice(len(rows),size=8,replace=False)]
    for i, (row_id,row) in enumerate(chosen.iterrows()):
        profile = 'png' if i < 4 else 'jpeg'
        text = ' '.join(row['review'].split())
        records.append(dict(id=int(row_id),text=text,profile=profile,label=label,image=render(text,profile)))
assert len({normalize(record['text']) for record in records}) == 24
print('24 cards ready', flush=True)
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(evaluate,records))
metrics = {profile:summarize([r for r in results if r['profile']==profile]) for profile in ['png','jpeg']}
metrics['total'] = summarize(results)
output.write_text(json.dumps({'metrics': metrics,'results':results}, ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(metrics,ensure_ascii=False),flush=True)
