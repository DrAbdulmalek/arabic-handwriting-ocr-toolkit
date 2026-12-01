#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""app.py — Space: arabic-handwriting-ocr-toolkit (HITL demo)
واجهة تفاعلية تمثل خط أدوات OCR الخط اليدوي العربي: صفحة → قصاصات كلمات →
تصحيح إنساني (HITL) → تصدير بمخطط hitl_export_dataset.
المستفاد من الـSpaces السابقة: Dockerfile+tesseract-ara (handwriting-ocr)،
المعالجة المسبقة للصفحات الممسوحة (medical-ocr-demo/scanner_fixer)،
نمط التصحيح الحلقي والتصدير (medical-ocr-trainer)، نظافة البناء
user-non-root+HEALTHCHECK (omni-medical-ocr).
"""
from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

import make_sample
import toolkit_core as tc

SESSION_DIR = Path(os.environ.get("SESSION_DIR", "session_data"))
CROPS_DIR = SESSION_DIR / "crops"
DB_PATH = os.environ.get("DB_PATH", str(SESSION_DIR / "crops.sqlite3"))
SAMPLE_PATH = SESSION_DIR / "sample_page.png"
CROPS_DIR.mkdir(parents=True, exist_ok=True)
tc.init_db(DB_PATH)
if not SAMPLE_PATH.exists():
    try:
        make_sample.make_sample_page(str(SAMPLE_PATH))
    except Exception as exc:  # بلا خط عربي؟ الصفحة الاصطناعية اختيارية فقط
        print("sample generation skipped:", exc)

ABOUT_MD = f"""## ✍️ عربي — OCR الخط اليدوي: من الصفحة إلى مجموعة تدريب

عرض تفاعلي لخط أدوات **[arabic-handwriting-ocr-toolkit](https://github.com/DrAbdulmalek/arabic-handwriting-ocr-toolkit)** — نفس دورة العمل:
`3_labeling_app` (قص ووسم) ← `3b_review_app` (مراجعة HITL) ← `4_export_dataset` (تصدير) ← `5_train_trocr_colab` (تدريب TrOCR).

| ما استُفيد من الـSpaces السابقة | من أين |
|---|---|
| أساس Docker + tesseract-ara/eng | `handwriting-ocr` |
| المعالجة المسبقة (deskew + CLAHE + Otsu) | `medical-ocr-demo` / scanner_fixer |
| دورة التصحيح الإنساني والتصدير | `medical-ocr-trainer` |
| نظافة البناء (non-root + HEALTHCHECK) | `omni-medical-ocr` |

**الحوكمة:** الصفحة التجريبية اصطناعية بالكامل (كلمات عامة). تبويب المجموعة الخاصة
يعرض **بيانات وصفية فقط** (عدّ الملفات والأسطر) — لا صور ولا نصوص من
`handwriting-ocr-crops` الخاص في صفحة عامة، والوصول للقراءة فقط عبر سر `HF_TOKEN`.
التدريب الفعلي بTrOCR يبقى في Colab (الخطوة 5) — هذا الـSpace للقص والتصحيح والتصدير.
"""


def _load_page(np_img: np.ndarray | None):
    if np_img is None:
        return "ارفع صورة صفحة أولًا أو استخدم الصفحة الاصطناعية", None, None, None, None
    bgr = cv2_bgr(np_img)
    binary = tc.preprocess_page(bgr)
    boxes = tc.segment_words(binary)
    annotated = bgr.copy()
    for i, b in enumerate(boxes):
        cv2.rectangle(annotated, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 90, 220), 2)
        cv2.putText(annotated, str(i + 1), (b["x1"], max(14, b["y1"] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 0, 0), 1)
    page_name = f"page_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    gallery = [tc.crop_box(bgr, b) for b in boxes[:60]]
    return (f"✂️ {len(boxes)} قصاصة كلمات (RTL) — الصفحة: {page_name}",
            annotated, gallery, {"bgr": bgr, "meta": {"page_name": page_name, "boxes": boxes}})


def cv2_bgr(np_img: np.ndarray) -> np.ndarray:
    import cv2
    if np_img.ndim == 2:
        return cv2.cvtColor(np_img, cv2.COLOR_GRAY2BGR)
    return np_img


def _ocr_all(state, lang):
    if not state:
        return "لا توجد قصاصات — قسّم صفحة أولًا", None
    bgr, page = state["bgr"], state["meta"]
    rows = []
    for i, b in enumerate(page["boxes"][:60], start=1):
        text, conf = tc.ocr_crop(tc.crop_box(bgr, b), lang=lang)
        rows.append([i, text, "", round(conf, 2)])
    return f"🔍 OCR مبدئي لـ{len(rows)} قصاصة — صحّح عمود «النص المصحح»", rows


def _save_corrections(state, rows):
    if not state or not rows:
        return "لا شيء للحفظ", None, None
    bgr, page = state["bgr"], state["meta"]
    saved = 0
    for r in rows:
        idx, ocr_text, fixed, _conf = r[0], r[1], r[2], r[3]
        if not fixed:
            continue
        box = page["boxes"][int(idx) - 1]
        cid = tc.save_crop(DB_PATH, page["page_name"], str(fixed).strip(), box, "ara+eng")
        tc.crop_box(bgr, box).save(CROPS_DIR / f"{cid:06d}.png")
        saved += 1
    if not saved:
        return "أدخل نصًا مصححًا في عمود «النص المصحح» أولًا", None, None
    return f"💾 حُفظت {saved} قصاصة مصححة (المجموع في الجلسة: {len(tc.list_crops(DB_PATH))})", None, None


def _export_all():
    n = len(tc.list_crops(DB_PATH))
    if not n:
        return "لا قصاصات محفوظة بعد", None, None
    jsonl = tc.export_jsonl(DB_PATH, str(SESSION_DIR / "corrections.jsonl"))
    zipp = tc.export_zip(DB_PATH, str(CROPS_DIR), str(SESSION_DIR / "crops_export.zip"))
    return f"📦 صُدّر {n} صفًا (مخطط hitl_export_dataset)", jsonl, zipp


def _private_meta():
    """بيانات وصفية فقط — الحوكمة: لا صور/نصوص خاصة في صفحة عامة."""
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        return ("⚠ أضف سر `HF_TOKEN` (قراءة-فقت) في إعدادات الـSpace لتمكين هذا التبويب.\n"
                "بدونه تظهر القائمة العامة فقط — والمجموعة القصاصية الخاصة مخفية أصلاً.")
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        info = api.dataset_info("DrAbdulmalek/handwriting-ocr-crops")
        tree = list(api.list_repo_tree(info.id, repo_type="dataset", path_in_repo="hf_dataset", recursive=False))
        splits = [t.path.split("/")[-1] for t in tree if getattr(t, "type", "") == "directory"]
        private = "خاص ✓" if info.private else "⚠ عام!"
        return (f"**المجموعة:** {info.id}\n\n**الخصوصية:** {private}\n\n"
                f"**آخر تحديث:** {info.last_modified}\n\n**الأسطر (splits):** {', '.join(splits) or '؟'}\n\n"
                f"*العرض بيانات وصفية فقط — الصور والنصوص تبقى في المستودع الخاص، "
                f"والتدريب يستهلكها عبر `5_train_trocr_colab.py` على جهازك/Colab.*")
    except Exception as exc:
        return f"❌ فحص المجموعة فشل: {type(exc).__name__} — تحقق من صلاحية السر (قراءة-فقت)"


with gr.Blocks(title="Arabic Handwriting OCR Toolkit") as demo:
    gr.Markdown("# ✍️ Arabic Handwriting OCR Toolkit — HITL Demo")
    state = gr.State(None)
    with gr.Tabs():
        with gr.Tab("1 · من الصفحة إلى القصاصات"):
            with gr.Row():
                with gr.Column():
                    page_in = gr.Image(label="صفحة ممسوحة (أو الصفحة الاصطناعية)", type="numpy", height=420)
                    with gr.Row():
                        seg_btn = gr.Button("✂️ قسّم الكلمات", variant="primary")
                        sample_btn = gr.Button("📄 استخدم الصفحة الاصطناعية")
                with gr.Column():
                    seg_status = gr.Markdown("")
                    annotated = gr.Image(label="الصفحة مع المربعات (ترقيم RTL)", interactive=False, height=420)
                    gallery = gr.Gallery(label="القصاصات (أول 60)", columns=6, height=220)
            sample_btn.click(lambda: np.array(Image.open(str(SAMPLE_PATH)).convert("RGB")), None, page_in) \
                .then(_load_page, page_in, [seg_status, annotated, gallery, state])
            seg_btn.click(_load_page, page_in, [seg_status, annotated, gallery, state])
        with gr.Tab("2 · تصحيح HITL والتصدير"):
            with gr.Row():
                lang_dd = gr.Dropdown(["ara+eng", "ara", "eng"], value="ara+eng", label="لغة OCR")
                ocr_btn = gr.Button("🔍 OCR مبدئي للقصاصات")
            ocr_status = gr.Markdown("")
            rows_df = gr.Dataframe(headers=["#", "OCR المقترح", "النص المصحح ✍️", "الثقة"],
                                   datatype=["number", "str", "str", "number"], interactive=True)
            with gr.Row():
                save_btn = gr.Button("💾 حفظ التصحيحات", variant="primary")
                export_btn = gr.Button("📦 تصدير JSONL + ZIP")
            exp_status = gr.Markdown("")
            with gr.Row():
                jsonl_f = gr.File(label="corrections.jsonl")
                zip_f = gr.File(label="crops_export.zip")
            ocr_btn.click(_ocr_all, [state, lang_dd], [ocr_status, rows_df])
            save_btn.click(_save_corrections, [state, rows_df], [exp_status, jsonl_f, zip_f])
            export_btn.click(_export_all, None, [exp_status, jsonl_f, zip_f])
        with gr.Tab("3 · المجموعة الخاصة (بيانات وصفية فقط)"):
            check_btn = gr.Button("🔎 فحص handwriting-ocr-crops")
            meta_md = gr.Markdown("اضغط الزر — يتطلب سر HF_TOKEN قراءة-فقط في إعدادات الـSpace.")
            check_btn.click(_private_meta, None, meta_md)
        with gr.Tab("4 · عن المشروع"):
            gr.Markdown(ABOUT_MD)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
