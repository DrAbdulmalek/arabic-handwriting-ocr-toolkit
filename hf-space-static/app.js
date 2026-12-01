/* Arabic Handwriting OCR Toolkit — Static HITL demo
   كل المنطق يعمل داخل المتصفح: لا خادم، لا رفع بيانات.
   الوحدات: معالجة مسبقة (رمادي+Otsu) · تقسيم أسطر/كلمات RTL · OCR (tesseract.js)
   · تصحيح HITL مع حفظ محلي · تصدير JSONL/ZIP بمخطط المشروع الأم. */
'use strict';

/* ================= الحالة العامة ================= */
const S = {
  pageCanvas: null,          // الصفحة الحالية (canvas بالحجم الأصلي)
  pageName: 'page_001',
  crops: [],                 // {x,y,w,h,canvas,text,conf,edited}
  worker: null,              // عامل tesseract.js المشترك
  workerInit: null,          // وعد التهيئة (يُنشأ مرة واحدة)
  busy: false,
};

const $ = (id) => document.getElementById(id);
const LS_KEY = (page) => 'hitl_static_' + page;

/* ================= أدوات مساعدة ================= */
function setStat(msg) { $('stat').textContent = msg; }
function logMsg(msg) {
  const el = $('log');
  const t = new Date().toISOString().slice(11, 19);
  el.textContent += `[${t}] ${msg}\n`;
  el.scrollTop = el.scrollHeight;
}
function setBusy(b) {
  S.busy = b;
  for (const id of ['btnSample', 'btnSegment', 'btnOcrAll', 'btnSave', 'btnClear', 'btnJsonl', 'btnZip']) {
    const el = $(id);
    if (!el) continue;
    const always = (id === 'btnSegment' && S.pageCanvas) || (id !== 'btnSegment' && S.crops.length > 0);
    el.disabled = b || !always;
  }
}
/* PRNG ثابت البذرة لتوليد عينة قابلة للتكرار */
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ================= المعالجة المسبقة ================= */
/* رمادي + عتبة Otsu تلقائية → مصفوفة ثنائية (1 = حبر) */
function binarize(canvas) {
  const w = canvas.width, h = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  const gray = new Uint8ClampedArray(w * h);
  for (let i = 0, p = 0; i < d.length; i += 4, p++) {
    gray[p] = (d[i] * 299 + d[i + 1] * 587 + d[i + 2] * 114) / 1000;
  }
  const t = otsuThreshold(gray);
  let inkDark = 0;
  const bin = new Uint8Array(w * h);
  for (let p = 0; p < gray.length; p++) {
    if (gray[p] < t) { bin[p] = 1; inkDark++; }
  }
  /* صفحة سوداء بنص فاتح؟ اقلب */
  if (inkDark > gray.length * 0.5) {
    for (let p = 0; p < bin.length; p++) bin[p] = bin[p] ? 0 : 1;
  }
  return { bin, w, h };
}
function otsuThreshold(gray) {
  const hist = new Float64Array(256);
  for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
  const total = gray.length;
  let sumAll = 0;
  for (let v = 0; v < 256; v++) sumAll += v * hist[v];
  let sumB = 0, wB = 0, best = 0, thr = 128;
  for (let v = 0; v < 256; v++) {
    wB += hist[v];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += v * hist[v];
    const mB = sumB / wB, mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; thr = v; }
  }
  return thr;
}

/* ================= التقسيم: أسطر ثم كلمات (RTL) ================= */
function segmentPage(canvas, gapRatio) {
  const { bin, w, h } = binarize(canvas);
  /* 1) إسقاط أفقي: مجموع الحبر في كل سطر */
  const rowSum = new Float64Array(h);
  for (let y = 0; y < h; y++) {
    let s = 0;
    const off = y * w;
    for (let x = 0; x < w; x++) s += bin[off + x];
    rowSum[y] = s;
  }
  /* نطاقات الأسطر (سماح فجوة ≤ 3 أسطر داخل السطر الواحد) */
  const bands = [];
  let y = 0;
  while (y < h) {
    if (rowSum[y] === 0) { y++; continue; }
    let end = y;
    let gap = 0;
    for (let yy = y; yy < h; yy++) {
      if (rowSum[yy] > 0) { end = yy; gap = 0; }
      else { gap++; if (gap > 3 && end > y) break; if (gap > 3) { y = yy; end = y; break; } }
    }
    if (end - y + 1 >= 8) bands.push([y, end]);
    y = end + 1;
  }
  /* 2) داخل كل سطر: إسقاط عمودي → تجزئة كلمات */
  const boxes = [];
  for (const [y0, y1] of bands) {
    const bh = y1 - y0 + 1;
    const colSum = new Float64Array(w);
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let yy = y0; yy <= y1; yy++) s += bin[yy * w + x];
      colSum[x] = s;
    }
    const runs = [];
    let x = 0;
    while (x < w) {
      if (colSum[x] === 0) { x++; continue; }
      let x0 = x;
      while (x < w && colSum[x] > 0) x++;
      runs.push([x0, x - 1]);
    }
    /* دمج الشظايا: الفجوات الأصغر من العتبة = حروف داخل كلمة واحدة */
    const gapThr = Math.max(4, Math.round(bh * (gapRatio || 0.30)));
    const merged = [];
    for (const r of runs) {
      if (merged.length) {
        const prev = merged[merged.length - 1];
        if (r[0] - prev[1] - 1 < gapThr) { prev[1] = r[1]; continue; }
      }
      merged.push([r[0], r[1]]);
    }
    for (const [x0, x1] of merged) {
      const bw = x1 - x0 + 1;
      if (bw < 8 || bh < 8 || bw * bh < 150) continue;
      boxes.push({ x: x0, y: y0, w: bw, h: bh });
    }
  }
  /* 3) ترتيب RTL: الأسطر من الأعلى للأسفل، والكلمات داخل السطر من اليمين لليسار */
  boxes.sort((a, b) => (a.y === b.y) ? (b.x - a.x) : (a.y - b.y));
  return boxes;
}

/* ================= العينة الاصطناعية ================= */
function makeSamplePage() {
  const W = 1240, H = 880;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#111111';
  const rnd = mulberry32(20261127);
  const arWords = ['مريض', 'تقرير', 'أشعة', 'تحليل', 'دواء', 'جرعة', 'ملاحظات', 'تاريخ',
    'العلوية', 'نتيجة', 'العيادة', 'الحرارة', 'وصفة', 'فحص', 'متابعة', 'حالة'];
  const enWords = ['Patient 123', 'Report 2026', 'CT Scan', 'Dr. Smith', 'BP 120/80',
    'Result A', 'Note X9', 'Ward 4', 'ID 88213'];
  const font = (px, bold) => `${bold ? 'bold ' : ''}${px}px 'Noto Naskh Arabic','Amiri','Scheherazade New','Segoe UI',Tahoma,sans-serif`;
  ctx.textAlign = 'right'; ctx.textBaseline = 'alphabetic';
  /* عنوان */
  ctx.font = font(44, true);
  ctx.fillText('تقرير طبي — Medical Report', W - 70, 110);
  ctx.font = font(36, false);
  let y = 190;
  while (y < H - 90) {
    const nWords = 4 + Math.floor(rnd() * 3);
    const parts = [];
    for (let i = 0; i < nWords; i++) {
      parts.push(rnd() < 0.62 ? arWords[Math.floor(rnd() * arWords.length)]
        : enWords[Math.floor(rnd() * enWords.length)]);
    }
    ctx.fillText(parts.join('  '), W - 70 - Math.floor(rnd() * 40), y);
    y += 74 + Math.floor(rnd() * 18);
  }
  return c;
}

/* ================= العرض ================= */
function renderPageWithBoxes() {
  const view = $('pageView');
  view.width = S.pageCanvas.width;
  view.height = S.pageCanvas.height;
  const ctx = view.getContext('2d');
  ctx.drawImage(S.pageCanvas, 0, 0);
  ctx.lineWidth = 2;
  S.crops.forEach((c, i) => {
    ctx.strokeStyle = c.text ? '#2e7d4f' : '#f2b418';
    ctx.strokeRect(c.x + 1, c.y + 1, c.w - 2, c.h - 2);
    ctx.fillStyle = 'rgba(46,125,79,.9)';
    ctx.fillRect(c.x, Math.max(0, c.y - 18), 24, 16);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 12px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(String(i + 1), c.x + 12, Math.max(12, c.y - 5));
  });
}
function renderThumbs() {
  const host = $('thumbs');
  host.innerHTML = '';
  S.crops.forEach((c, i) => {
    const card = document.createElement('div');
    card.className = 'cropCard';
    const t = document.createElement('canvas');
    t.width = c.canvas.width; t.height = c.canvas.height;
    t.getContext('2d').drawImage(c.canvas, 0, 0);
    const n = document.createElement('div');
    n.className = 'n';
    n.textContent = `#${i + 1} · ${c.w}×${c.h}`;
    const st = document.createElement('div');
    st.className = 'st ' + (c.text !== '' ? (c.edited ? 'ok' : 'done') : 'pending');
    st.textContent = c.text !== '' ? (c.edited ? 'مصحح يدويًا' : 'OCR جاهز') : 'بانتظار OCR';
    card.appendChild(t); card.appendChild(n); card.appendChild(st);
    host.appendChild(card);
  });
}
function makeCropCanvas(src, box) {
  const c = document.createElement('canvas');
  c.width = box.w; c.height = box.h;
  c.getContext('2d').drawImage(src, box.x, box.y, box.w, box.h, 0, 0, box.w, box.h);
  return c;
}

/* ================= تحميل صفحة ================= */
function loadCanvas(canvas, name) {
  S.pageCanvas = canvas;
  S.pageName = name;
  S.crops = [];
  $('pageView').width = canvas.width; $('pageView').height = canvas.height;
  $('pageView').getContext('2d').drawImage(canvas, 0, 0);
  $('thumbs').innerHTML = '';
  $('crops').innerHTML = '';
  $('exportInfo').innerHTML = '';
  $('btnSegment').disabled = false;
  updateExportButtons();
  setStat(`الصفحة "${name}" جاهزة (${canvas.width}×${canvas.height}) — اضغط "تقسيم الكلمات".`);
  const saved = localStorage.getItem(LS_KEY(name));
  if (saved) setStat((saved.startsWith('[') ? JSON.parse(saved).length : 0) + ' تصحيح محفوظ سابقًا لهذه الصفحة — سيُستعاد بعد التقسيم.');
}

/* ================= التقسيم ================= */
function doSegment() {
  if (!S.pageCanvas || S.busy) return;
  const gapRatio = parseFloat($('gapRatio').value) || 0.30;
  setBusy(true);
  try {
    const boxes = segmentPage(S.pageCanvas, gapRatio);
    S.crops = boxes.map((b) => ({
      ...b, canvas: makeCropCanvas(S.pageCanvas, b),
      text: '', conf: null, edited: false,
    }));
    renderPageWithBoxes();
    renderThumbs();
    renderCropRows();
    logMsg(`تقسيم: ${S.crops.length} كلمة في ${new Set(S.crops.map(c => Math.round(c.y / 40))).size} سطر تقريبي (فجوة ${gapRatio}).`);
    setStat(`تم توليد ${S.crops.length} قصاصة. انتقل للتبويب 2 للتشغيل والتصحيح.`);
    restoreSession();
    updateExportButtons();
  } finally { setBusy(false); }
}

/* ================= OCR (tesseract.js) ================= */
async function ensureWorker() {
  if (S.worker) return S.worker;
  if (!S.workerInit) {
    setStat('تهيئة محرك OCR (تحميل ara+eng مرة واحدة)...');
    logMsg('إنشاء عامل tesseract.js للغات ara+eng...');
    S.workerInit = Tesseract.createWorker('ara+eng', 1, {
      logger: (m) => {
        if (m.status === 'loading language traineddata' || m.status === 'initializing tesseract') {
          setStat(`تحميل المحرك: ${m.status} ${(m.progress * 100).toFixed(0)}%`);
        } else if (m.status === 'recognizing text') {
          setStat(`OCR جارٍ... ${(m.progress * 100).toFixed(0)}%`);
        }
      },
    });
    S.worker = await S.workerInit;
    logMsg('المحرك جاهز.');
  }
  return S.worker;
}
async function ocrAll() {
  if (!S.crops.length || S.busy) return;
  setBusy(true);
  try {
    const worker = await ensureWorker();
    let done = 0;
    for (const c of S.crops) {
      if (c.edited) { done++; continue; }           /* لا نستبدل تصحيحًا يدويًا */
      const res = await worker.recognize(c.canvas);
      c.text = (res.data.text || '').replace(/\s+/g, ' ').trim();
      c.conf = (typeof res.data.confidence === 'number') ? res.data.confidence : null;
      done++;
      setStat(`OCR: ${done}/${S.crops.length} مكتمل.`);
    }
    renderThumbs(); renderCropRows(); updateExportButtons();
    setStat(`انتهى OCR (${done}/${S.crops.length}). راجع النصوص وصححها يدويًا.`);
    logMsg('انتهى OCR الكامل.');
  } catch (e) {
    setStat('خطأ أثناء OCR — انظر السجل.');
    logMsg('ERR OCR: ' + (e && e.message ? e.message : String(e)));
  } finally { setBusy(false); }
}

/* ================= صفوف التصحيح (تبويب 2) ================= */
function renderCropRows() {
  const host = $('crops');
  host.innerHTML = '';
  S.crops.forEach((c, i) => {
    const row = document.createElement('div');
    row.className = 'cropRow';
    const t = document.createElement('canvas');
    t.width = c.canvas.width; t.height = c.canvas.height;
    t.getContext('2d').drawImage(c.canvas, 0, 0);
    row.appendChild(t);
    const inp = document.createElement('input');
    inp.type = 'text';
    inp.value = c.text;
    inp.placeholder = 'النص المُدرك — صحّحه يدويًا';
    inp.setAttribute('dir', 'auto');
    inp.addEventListener('input', () => {
      c.text = inp.value.trim();
      c.edited = true;
      const st = row.querySelector('.meta b');
      if (st) st.textContent = 'مصحح يدويًا';
      renderThumbs(); updateExportButtons();
    });
    row.appendChild(inp);
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.innerHTML = `#${i + 1}<br>ثقة: <b>${(c.conf === null || c.conf === undefined) ? '—' : (c.conf.toFixed ? c.conf.toFixed(1) : c.conf) + '%'}</b><br>${c.edited ? 'مصحح يدويًا' : (c.text ? 'OCR' : 'فارغ')}`;
    row.appendChild(meta);
    host.appendChild(row);
  });
}

/* ================= الجلسة المحلية (localStorage) ================= */
function saveSession() {
  const data = JSON.stringify(S.crops.map((c) => ({ text: c.text, edited: c.edited, conf: c.conf })));
  localStorage.setItem(LS_KEY(S.pageName), data);
  setStat(`حُفظت تصحيحات "${S.pageName}" في متصفحك (${S.crops.length} قصاصة).`);
  logMsg('حفظ محلي: ' + S.pageName);
}
function restoreSession() {
  const saved = localStorage.getItem(LS_KEY(S.pageName));
  if (!saved) return;
  try {
    const arr = JSON.parse(saved);
    arr.forEach((rec, i) => {
      if (S.crops[i] && rec) {
        if (rec.edited) { S.crops[i].text = rec.text || ''; S.crops[i].edited = true; }
        if (!S.crops[i].conf && typeof rec.conf === 'number') S.crops[i].conf = rec.conf;
      }
    });
    renderThumbs(); renderCropRows(); updateExportButtons();
    logMsg('استُعيدت التصحيحات المحفوظة لهذه الصفحة.');
  } catch (e) { logMsg('تعذر استعادة الجلسة: ' + e.message); }
}
function clearSession() {
  localStorage.removeItem(LS_KEY(S.pageName));
  S.crops.forEach((c) => { c.text = ''; c.conf = null; c.edited = false; });
  renderThumbs(); renderCropRows(); updateExportButtons();
  setStat('مُسحت جلسة هذه الصفحة من المتصفح.');
}

/* ================= التصدير ================= */
async function sha256Hex(buf) {
  const d = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
async function canvasPngBytes(canvas) {
  return new Promise((res, rej) => canvas.toBlob(async (b) => b ? res(await b.arrayBuffer()) : rej(new Error('toBlob null')), 'image/png'));
}
function jsonlLine(c, i, sha) {
  return JSON.stringify({
    page: S.pageName,
    text: c.text,
    box: [c.x, c.y, c.w, c.h],
    split: 'train',
    sha256: sha,
    created_at: new Date().toISOString(),
    seq: i + 1,
  });
}
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
async function exportJSONL() {
  if (!S.crops.length) return;
  setBusy(true);
  try {
    const lines = [];
    for (let i = 0; i < S.crops.length; i++) {
      const buf = await canvasPngBytes(S.crops[i].canvas);
      lines.push(jsonlLine(S.crops[i], i, await sha256Hex(buf)));
    }
    download(new Blob([lines.join('\n')], { type: 'application/x-ndjson' }), `${S.pageName}_corrections.jsonl`);
    $('exportInfo').innerHTML = `<div class="note">صُدّر ${lines.length} سطر JSONL — مخطط المطابقة: {page, text, box, split, sha256, created_at}.</div>`;
    logMsg('تصدير JSONL: ' + lines.length + ' سطر.');
  } finally { setBusy(false); }
}
async function exportZIP() {
  if (!S.crops.length || typeof JSZip === 'undefined') return;
  setBusy(true);
  try {
    const zip = new JSZip();
    const crops = zip.folder('crops');
    const lines = [];
    for (let i = 0; i < S.crops.length; i++) {
      const buf = await canvasPngBytes(S.crops[i].canvas);
      crops.file(`${String(i + 1).padStart(4, '0')}.png`, buf);
      lines.push(jsonlLine(S.crops[i], i, await sha256Hex(buf)));
    }
    zip.file('corrections.jsonl', lines.join('\n') + '\n');
    zip.file('README.txt',
      'مجموعة تصحيح HITL من العرض الثابت (Static)\n' +
      'page: ' + S.pageName + '\n' +
      'crops: ' + S.crops.length + '\n' +
      'المخطط: {page, text, box[x,y,w,h], split, sha256, created_at, seq}\n' +
      'الاستهلاك: خط تصدير المجموعة في المشروع الأم (hitl_export_dataset) — TRAINING_READY فقط.\n');
    const blob = await zip.generateAsync({ type: 'blob' });
    download(blob, `${S.pageName}_crops_export.zip`);
    $('exportInfo').innerHTML = `<div class="note">صُدّرت حزمة ZIP: ${S.crops.length} قصاصة PNG + corrections.jsonl + README.</div>`;
    logMsg('تصدير ZIP اكتمل.');
  } finally { setBusy(false); }
}
function updateExportButtons() {
  const any = S.crops.length > 0;
  $('btnJsonl').disabled = S.busy || !any;
  $('btnZip').disabled = S.busy || !any;
  $('btnSave').disabled = S.busy || !any;
  $('btnClear').disabled = S.busy || !any;
  $('btnOcrAll').disabled = S.busy || !any;
}

/* ================= التبويبات ================= */
function showTab(n) {
  for (let i = 0; i < 3; i++) {
    $('tab-' + i).classList.toggle('active', i === n);
    $('tab-btn-' + i).classList.toggle('active', i === n);
  }
}

/* ================= التهيئة ================= */
function init() {
  $('btnSample').addEventListener('click', () => {
    const c = makeSamplePage();
    loadCanvas(c, 'page_001');
    logMsg('وُلدت عينة اصطناعية ثابتة البذرة (أرقام + كلمات لاتينية قابلة للقياس).');
  });
  $('fileInput').addEventListener('change', (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      /* حد أقصى 2400px للجهة الأطول — سرعة معقولة في المتصفح */
      const scale = Math.min(1, 2400 / Math.max(img.width, img.height));
      c.width = Math.round(img.width * scale);
      c.height = Math.round(img.height * scale);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      const name = f.name.replace(/\.[^.]+$/, '').slice(0, 60) || 'page_001';
      loadCanvas(c, name);
      logMsg(`حُمّلت صفحة "${name}" (${c.width}×${c.height}).`);
      URL.revokeObjectURL(img.src);
    };
    img.onerror = () => { setStat('تعذر قراءة الصورة.'); };
    img.src = URL.createObjectURL(f);
  });
  $('btnSegment').addEventListener('click', doSegment);
  $('btnOcrAll').addEventListener('click', ocrAll);
  $('btnSave').addEventListener('click', saveSession);
  $('btnClear').addEventListener('click', clearSession);
  $('btnJsonl').addEventListener('click', exportJSONL);
  $('btnZip').addEventListener('click', exportZIP);
  setStat('ابدأ بـ"توليد عينة اصطناعية" أو ارفع صفحة ممسوحة، ثم "تقسيم الكلمات".');
}
window.addEventListener('DOMContentLoaded', init);
