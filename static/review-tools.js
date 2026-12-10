let reviewDraftRequest = null;
let reviewBatchDatabase = null;
const temporaryReviewBatches = new Map();
const reviewBatchPageSize = 20;

function refreshReviewDraft() {
  reviewDraftRequest?.abort();
  reviewDraftRequest = null;
  const panel = document.getElementById('reviewDraftPanel');
  const editor = document.getElementById('reviewDraftText');
  const status = document.getElementById('reviewDraftStatus');
  const submit = document.getElementById('reviewDraftSubmit');
  const active = currentMode === 'sentiment' && Boolean(attachedImageB64);
  panel.classList.toggle('hidden', !active);
  editor.value = '';
  editor.disabled = active;
  submit.disabled = true;
  if (!active) return;

  const controller = new AbortController();
  reviewDraftRequest = controller;
  status.textContent = 'Распознаём текст…';
  fetch('/api/sentiment/ocr', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image: attachedImageB64}), signal: controller.signal
  }).then(async response => {
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Не удалось прочитать отзыв.');
    if (reviewDraftRequest !== controller) return;
    editor.value = result.text || '';
    status.textContent = 'Проверьте текст отзыва перед анализом.';
  }).catch(error => {
    if (reviewDraftRequest !== controller) return;
    status.textContent = `${error.message} Текст можно ввести в это поле.`;
  }).finally(() => {
    if (reviewDraftRequest !== controller) return;
    reviewDraftRequest = null;
    editor.disabled = false;
    updateReviewDraftSubmit();
  });
}

function updateReviewDraftSubmit() {
  const editor = document.getElementById('reviewDraftText');
  document.getElementById('reviewDraftSubmit').disabled = editor.disabled || !editor.value.trim();
}

function reviewAspectHtml(aspects) {
  const colors = {
    positive: 'text-emerald-700', negative: 'text-rose-700',
    neutral: 'text-slate-600', mixed: 'text-amber-700'
  };
  return aspects.map(item => `
    <li class="rounded-lg border border-slate-200 bg-white px-2.5 py-2">
      <div class="flex flex-wrap justify-between gap-1 font-medium">
        <span>${escapeHtml(item.aspect)}</span>
        <span class="${colors[item.sentiment] || 'text-slate-600'}">${escapeHtml(item.sentiment_ru)}</span>
      </div>
      <div class="mt-0.5 text-slate-600">${(item.evidence || []).map(text => `«${escapeHtml(text)}»`).join(' · ')}</div>
    </li>
  `).join('');
}

function reviewBatchDb() {
  if (!reviewBatchDatabase) {
    reviewBatchDatabase = new Promise((resolve, reject) => {
      const request = indexedDB.open('local_webui_review_batches', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('results');
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
      request.onblocked = () => reject(new Error('Хранилище результатов занято.'));
    }).catch(error => {
      reviewBatchDatabase = null;
      throw error;
    });
  }
  return reviewBatchDatabase;
}

async function storeReviewBatch(batch) {
  const {items, ...summary} = batch;
  const batchKey = crypto.randomUUID();
  try {
    const db = await reviewBatchDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction('results', 'readwrite');
      tx.oncomplete = resolve;
      tx.onabort = () => reject(tx.error);
      tx.objectStore('results').put(items, batchKey);
    });
    return {...summary, batchKey};
  } catch (error) {
    console.warn('Не удалось сохранить пакетный анализ в IndexedDB', error);
    temporaryReviewBatches.set(batchKey, items);
    return {...summary, batchKey, items: items.slice(0, reviewBatchPageSize)};
  }
}

async function loadReviewBatch(batch) {
  if (!batch.batchKey) return batch.items || [];
  if (temporaryReviewBatches.has(batch.batchKey)) return temporaryReviewBatches.get(batch.batchKey);
  try {
    const db = await reviewBatchDb();
    return await new Promise((resolve, reject) => {
      const request = db.transaction('results').objectStore('results').get(batch.batchKey);
      request.onsuccess = () => resolve(request.result || batch.items || []);
      request.onerror = () => reject(request.error);
    });
  } catch (error) {
    console.warn('Не удалось загрузить сохранённый пакет', error);
    return batch.items || [];
  }
}

function forgetReviewBatches(chatList) {
  const keys = chatList.flatMap(chat => (chat.messages || [])
    .map(message => message.data?.batch_result?.batchKey).filter(Boolean));
  if (!keys.length) return;
  keys.forEach(key => temporaryReviewBatches.delete(key));
  reviewBatchDb().then(db => {
    const store = db.transaction('results', 'readwrite').objectStore('results');
    keys.forEach(key => store.delete(key));
  }).catch(error => console.warn('Не удалось удалить сохранённые пакеты', error));
}

function makeReviewCsv(rows) {
  const headers = ['Текст отзыва', 'Тональность', 'Прогноз рейтинга', 'Уверенность, %',
    'Позитив', 'Нейтрально', 'Негатив', 'Аспекты', 'Ключевые признаки'];
  const cell = value => {
    const text = String(value ?? '');
    const safeText = /^\s*[=+\-@]/.test(text) || /^[\t\r\n]/.test(text) ? `'${text}` : text;
    return `"${safeText.replaceAll('"', '""')}"`;
  };
  const values = rows.map(item => [item.text, item.sentiment_ru, item.predicted_rating, item.confidence,
    item.probabilities?.positive, item.probabilities?.neutral, item.probabilities?.negative,
    item.aspect_sentiments?.map(a => `${a.aspect} — ${a.sentiment_ru}`).join(' | ') || (item.aspects || []).join(' | '),
    (item.triggers || []).map(t => `${t.phrase} (+${t.weight})`).join(' | ')]);
  return '\uFEFF' + [headers, ...values].map(row => row.map(cell).join(';')).join('\r\n');
}

function downloadReviewCsv(rows) {
  const url = URL.createObjectURL(new Blob([makeReviewCsv(rows)], {type: 'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'review-analysis.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function mountReviewBatch(panel, batch) {
  const items = await loadReviewBatch(batch);
  if (!panel.isConnected) return;
  const tone = panel.querySelector('[data-review-tone]');
  const aspect = panel.querySelector('[data-review-aspect]');
  const order = panel.querySelector('[data-review-order]');
  const body = panel.querySelector('tbody');
  const status = panel.querySelector('[data-review-count]');
  const prev = panel.querySelector('[data-review-prev]');
  const next = panel.querySelector('[data-review-next]');
  const download = panel.querySelector('[data-review-csv]');
  const options = [...new Set(items.flatMap(item => item.aspects || []))].sort((a,b) => a.localeCompare(b,'ru'));
  options.forEach(name => aspect.add(new Option(name,name)));
  let page = 0;
  let filtered = [];

  function render() {
    filtered = items.filter(item => (!tone.value || item.sentiment === tone.value) &&
      (!aspect.value || item.aspects?.includes(aspect.value)));
    if (order.value === 'confidence') filtered.sort((a,b) => a.confidence - b.confidence);
    const offset = page * reviewBatchPageSize;
    const shown = filtered.slice(offset, offset + reviewBatchPageSize);
    body.innerHTML = shown.map((item, index) => `
      <tr class="border-t border-slate-200/70 align-top">
        <td class="py-1.5 pr-2 text-slate-400">${offset + index + 1}</td>
        <td class="py-1.5 pr-2 text-slate-700 max-w-xs break-words">${escapeHtml(item.text)}</td>
        <td class="py-1.5 pr-2 text-slate-600">${escapeHtml((item.aspects || []).join(', ') || '—')}</td>
        <td class="py-1.5 pr-2 font-medium whitespace-nowrap">${escapeHtml(item.sentiment_ru)}<span class="block text-slate-500 font-normal">${Number(item.confidence).toLocaleString('ru-RU')} %</span></td>
        <td class="py-1.5 text-amber-700 font-semibold whitespace-nowrap">${Number(item.predicted_rating).toLocaleString('ru-RU')} ★</td>
      </tr>`).join('');
    if (!shown.length) body.innerHTML = '<tr><td colspan="5" class="py-3 text-center text-slate-500">Нет отзывов для этих фильтров</td></tr>';
    const available = items.length < batch.total_reviews ? ` · сохранено ${items.length} из ${batch.total_reviews}` : '';
    status.textContent = shown.length ? `${offset + 1}–${offset + shown.length} из ${filtered.length}${available}` : `0 отзывов${available}`;
    prev.disabled = page === 0;
    next.disabled = offset + reviewBatchPageSize >= filtered.length;
    download.disabled = !filtered.length;
  }

  [tone, aspect, order].forEach(select => select.addEventListener('change', () => { page = 0; render(); }));
  prev.addEventListener('click', () => { page -= 1; render(); });
  next.addEventListener('click', () => { page += 1; render(); });
  download.addEventListener('click', () => downloadReviewCsv(filtered));
  render();
}
