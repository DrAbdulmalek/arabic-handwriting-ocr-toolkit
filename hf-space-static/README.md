---
title: Arabic Handwriting OCR Toolkit
emoji: ✍️
colorFrom: green
colorTo: yellow
sdk: static
pinned: true
license: mit
tags:
  - ocr
  - handwriting
  - arabic
  - hitl
  - tesseract
  - wasm
  - dataset-export
  - trocr
short_description: قص كلمات وتصحيح HITL وتصدير مجموعة تدريب — داخل متصفحك
---

# ✍️ Arabic Handwriting OCR Toolkit — HITL Demo (Static)

عرض تفاعلي لخط أدوات **[arabic-handwriting-ocr-toolkit](https://github.com/DrAbdulmalek/arabic-handwriting-ocr-toolkit)**: من صفحة ممسوحة إلى قصاصات كلمات موسومة إلى مجموعة تدريب جاهزة — نفس دورة العمل التنفيذية للمشروع الأم:

```
3_labeling_app (قص ووسم) ← 3b_review_app (مراجعة HITL) ← 4_export_dataset ← 5_train_trocr_colab
```

## ماذا يفعل هذا الـSpace؟

1. **من الصفحة إلى القصاصات**: ارفع صفحة ممسوحة (أو ولّد العينة الاصطناعية المدمجة) — معالجة مسبقة (رمادي + عتبة Otsu تلقائية) ثم تقسيم أسطر/كلمات بإسقاطات أفقية/عمودية بترتيب RTL، مع معامل فجوة كلمات قابل للضبط من الواجهة.
2. **تصحيح HITL والتصدير**: OCR مبدئي لكل قصاصة عبر tesseract.js (عربي+إنجليزي، ثقة لكل نتيجة)، تحرير يدوي، حفظ في `localStorage`، وصدّر `corrections.jsonl` + `crops_export.zip` بمخطط المشروع الأم: `{page, text, box, split, sha256, created_at}`.

## لماذا نسخة Static؟

- **صفر خادم**: HuggingFace يتطلب اشتراك PRO لاستضافة Spaces بنوع Docker/Gradio؛ النوع Static مجاني للجميع. كل المعالجة تعمل في متصفح الزائر عبر WebAssembly (tesseract.js ~5MB تُحمَّل مرة واحدة وتُخزَّن مؤقتًا).
- **خصوصية أقوى**: الصور لا تغادر المتصفح أبدًا — لا رفع، لا تخزين خادمي، لا توكنات. التصحيحات في `localStorage` لجهاز المستخدم حصرًا.
- **الترقية ممكنة دون تغيير الواجهة**: نسخة Docker كاملة (Gradio + SQLite حقيقي + tesseract-ara كثنائي نظام + تبويب metadata للمجموعة الخاصة) جاهزة ومخزنة في مستودع المشروع المحلي، وتُفعَّل لحظة توفر خطة PRO — ملفاتها: `app.py`, `toolkit_core.py`, `make_sample.py`, `Dockerfile`, `requirements.txt`.

## مصادر التدريب المرتبطة (كلها خاصة — وصف فقط)

| المصدر | الموضع | المحتوى (وصفي) |
|---|---|---|
| handwriting-notes | GitHub · خاص | مصدر ملاحظات اليد الأصلي: أرشيف مضغوط موثق (10 أجزاء RAR، ~461MiB، SHA-256 لكل جزء) سُحب بعد فك ضغط مُتحقق منه إلى 317 ملفًا (282 PNG صفحات ممسوحة معلّمة + 35 PDF)؛ حُذفت ملفات .rar عمدًا بعد التحقق (commit 27de327) والناتج هو المصدر. يشمل أيضًا `data/processed` (قصاصات أسطر) و`data/notes.db` وتصدير `auto_baseline.jsonl` — الوثائق: `parts/MANIFEST.md` + `MODEL_INSTRUCTIONS.md` |
| handwriting-ocr-crops | HuggingFace dataset · خاص | مجموعة القصاصات الموسومة للتدريب (`crops.tar.gz` + `notes.db`) |
| omni-handwriting-samples-private | GitHub · خاص | مجموعة S-series الشخصية للتطوير — المسوح لا تخرج لمستودعات عامة |

> لا يعرض هذا الـSpace من هذه المصادر إلا الوصف أعلاه — الصور والمحتوى تُستهلك محليًا أو على Colab حصرًا (حاجز الحساسية).

## الحوكمة والأمان

- الصفحة التجريبية **اصطناعية بالكامل** — لا بيانات حقيقية ولا بيانات مرضى في هذا المستودع.
- بيانات المجموعة الخاصة (crops وغيرها) لا تُعرض هنا إطلاقًا؛ تستهلكها خطوات التدريب محليًا أو على Colab حصرًا.
- لا توكنات ولا Secrets — مستودع ثابت خالص.

## ما استُفيد من الـSpaces السابقة (حُذفت بعد نقل المستفاد — أُرشفت كاملة 2026-11-27)

| المصدر | المستفاد |
|---|---|
| handwriting-ocr | خط القص/التصحيح/التصدير والتصحيح الكلمي بإحداثيات أصلية |
| medical-ocr-trainer | دورة التصحيح الإنساني الحلقي وثقة كل نتيجة |
| medical-ocr-demo | المعالجة المسبقة للصفحات الممسوحة وقراءة التفاف OCR |
| omni-medical-ocr | نظافة البناء وحجم التحميل وسرعة الإقلاع |

> نسخ تلك الـSpaces (كل الملفات) محفوظة في أرشيف محلي `space_archive_2026-11-27/`.

## بنية المستودع

| الملف | الدور |
|---|---|
| `index.html` | الواجهة (RTL، ثلاث تبويبات، متجاوبة) — CSS مدمج |
| `app.js` | المنطق الكامل: Otsu · تقسيم RTL · tesseract.js · تصحيح · تصدير JSONL/ZIP |

## التشغيل المحلي

```bash
python3 -m http.server 8000
# ثم: http://localhost:8000
```

التشغيل من `file://` مباشرة يعمل لكن تصدير SHA-256 يحتاج سياقًا آمنًا (localhost أو https) — استخدم الخادم المحلي أعلاه.

## ملاحظات تقنية

- توقع دقة عربية أقل في الصفحات الممسوحة ضعيف الجودة — وهذا مقصود في التصميم: الOCR المبدئي يقترح والإنسان يصحح (HITL).
- حد أقصى 2400px للجهة الأطول عند الرفع للحفاظ على سرعة معقولة على المتصفحات المحمولة.
- التدريب الفعلي بTrOCR يبقى على Colab T4 (الخطوة 5) — هذا العرض للقص والتصحيح والتصدير.
