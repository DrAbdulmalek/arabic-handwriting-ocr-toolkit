---
title: Arabic Handwriting OCR Toolkit
emoji: ✍️
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: true
license: mit
tags:
  - ocr
  - handwriting
  - arabic
  - hitl
  - tesseract
  - sqlite
  - dataset-export
  - trocr
short_description: قص الكلمات وتصحيحها إنسانيًا (HITL) وتصدير مجموعة تدريب — عرض لأدوات OCR الخط اليدوي العربي
---

# ✍️ Arabic Handwriting OCR Toolkit — HITL Demo

عرض تفاعلي لخط أدوات **[arabic-handwriting-ocr-toolkit](https://github.com/DrAbdulmalek/arabic-handwriting-ocr-toolkit)**: من صفحة ممسوحة إلى قصاصات كلمات موسومة إلى مجموعة تدريب جاهزة (مخطط `hitl_export_dataset`) — نفس دورة العمل التنفيذية للمشروع الأم:

```
3_labeling_app (قص ووسم) ← 3b_review_app (مراجعة HITL) ← 4_export_dataset ← 5_train_trocr_colab
```

## ماذا يفعل هذا الـSpace؟

1. **من الصفحة إلى القصاصات**: ارفع صفحة ممسوحة (أو جرّب الصفحة الاصطناعية المولّدة محليًا) — معالجة مسبقة (تصحيح ميل + CLAHE + عتبة Otsu) ثم تقسيم كلمات OpenCV مرتبة RTL مع ترقيم على الصفحة.
2. **تصحيح HITL والتصدير**: OCR مبدئي لكل قصاصة (Tesseract عربي+إنجليزي، ثقة لكل كلمة)، صحّح النص يدويًا، احفظ في SQLite (مخطط جدول `crops` المطابق للمشروع)، وصدّر `corrections.jsonl` + `crops_export.zip`.
3. **المجموعة الخاصة — بيانات وصفية فقط**: فحص `handwriting-ocr-crops` عبر سر `HF_TOKEN` قراءة-فقط: الخصوصية، آخر تحديث، أسطر الـsplits — **دون عرض أي صور أو نصوص** (حوكمة: بيانات خاصة لا تُعرض في صفحة عامة).
4. **عن المشروع**: خريطة الخط الكامل وما استُفيد من الـSpaces السابقة.

## ما استُفيد من الـSpaces السابقة

| المصدر | المستفاد |
|---|---|
| handwriting-ocr *(مؤرشف 2026-11-27)* | أساس Dockerfile (tesseract-ara/eng + OpenCV headless) ونمط التصحيح الكلمي |
| medical-ocr-trainer *(مؤرشف 2026-11-27)* | دورة التصحيح الإنساني الحلقي وثقة كل كلمة |
| medical-ocr-demo *(مؤرشف 2026-11-27)* | المعالجة المسبقة للصفحات الممسوحة (deskew/CLAHE) + قرار إصدار `pydantic<2.11` الموثق |
| omni-medical-ocr *(مؤرشف 2026-11-27)* | نظافة البناء: user غير جذر + HEALTHCHECK |

> الـSpaces الأربعة أعلاه حُذفت من الحساب بعد نقل المستفاد إليها؛ نسخها الكاملة (كل الملفات) محفوظة في أرشيف محلي `space_archive_2026-11-27/`.

## الحوكمة والأمان (مطابقة لثقافة المشروع الأم)

- الصفحة التجريبية **اصطناعية بالكامل** — لا بيانات حقيقية ولا بيانات مرضى في هذا المستودع.
- تبويب المجموعة الخاصة يعرض **بيانات وصفية فقط**؛ الصور/النصوص تبقى في مستودع HF الخاص وتستهلكها خطوات التدريب محليًا أو على Colab.
- التوكنات من البيئة/الـSecrets حصرًا — لا توكن في أي ملف، والقراءة فقط (لا رفع من داخل الـSpace).
- التدريب الفعلي بTrOCR يبقى على Colab T4 (الخطوة 5) — هذا العرض للقص والتصحيح والتصدير.

## التشغيل المحلي

```bash
docker build -t hw-toolkit-space .
docker run -p 7860:7860 -v ./session_data:/app/session_data hw-toolkit-space
# أو مباشرة: pip install -r requirements.txt && python app.py   (يتطلب tesseract-ocr-ara)
```

## بنية المستودع

| الملف | الدور |
|---|---|
| `app.py` | واجهة Gradio بأربعة تبويبات |
| `toolkit_core.py` | المنطق النقي: معالجة مسبقة · تقسيم · OCR · SQLite · تصدير (قابل لاختبار الوحدة) |
| `make_sample.py` | مولّد الصفحة الاصطناعية (خط Noto Naskh في Docker) |
| `Dockerfile` / `requirements.txt` | طبقة التشغيل (CPU مجاني، بلا paddle/torch عمدًا) |
