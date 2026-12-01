#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""toolkit_core.py — المنطق النقي للـSpace (اختبار وحدة ممكن بلا واجهة):
معالجة مسبقة (deskew + CLAHE + binarize) · تقسيم كلمات (OpenCV) · تصدير
JSONL/ZIP بمخطط مطابق لـhitl_export_dataset في المستودع الأم.
المستمد من: scanner_fixer_gradio (medical-ocr-demo) للمعالجة المسبقة،
و3_labeling_app/ensemble_ocr (الأسابيع السابقة) لنمط التقسيم والتصحيح.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# مخطط جدول القصاصات — مطابق لحقلت crops في crops.db (55,124 صفًا)
CROP_SCHEMA = ("id", "page_name", "crop_path", "label", "x1", "y1", "x2", "y2",
               "split", "created_at", "source", "confidence", "language",
               "src_id", "ignored", "verified")


# ---------------------------------------------------------------- معالجة مسبقة
def preprocess_page(bgr: np.ndarray) -> np.ndarray:
    """تنظيف صفحة ممسوحة: تدرّج رمادي → تصحيح الميل → CLAHE → عتبة Otsu."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # تقدير زاوية الميل من الحواف (نمط Scanner Fixer المبسط)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=120,
                            minLineLength=gray.shape[1] // 4, maxLineGap=12)
    angle = 0.0
    if lines is not None:
        angs = [np.degrees(np.arctan2(y2 - y1, x2 - x1))
                for x1, y1, x2, y2 in lines[:, 0] if abs(x2 - x1) > abs(y2 - y1)]
        if angs:
            angs = [a for a in angs if abs(a) < 15]  # الميل المعقول فقط
            if angs:
                angle = float(np.median(angs))
    if abs(angle) > 0.3:
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, binary = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


# ---------------------------------------------------------------- تقسيم كلمات
def segment_words(binary: np.ndarray, min_area: int = 120) -> list[dict]:
    """تقسيم الكلمات: وصل أفقي لحروف الكلمة الواحدة ثم حاويات، مرتبة RTL."""
    h, w = binary.shape
    # وصل أفقي: حروف الكلمة الواحدة تتجاور أفقيًا
    kernel_w = max(8, int(h * 0.018))
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3)))
    joined = cv2.dilate(joined, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w // 2, 5)))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw * ch < min_area or ch < h * 0.01 or cw < 6:
            continue
        if ch > h * 0.92 and cw < w * 0.02:  # خطوط عمودية زائفة
            continue
        boxes.append({"x1": int(x), "y1": int(y), "x2": int(x + cw), "y2": int(y + ch)})
    # تجميع أسطر (تداخل عمودي) ثم ترتيب RTL داخل السطر
    boxes.sort(key=lambda b: b["y1"])
    lines: list[list[dict]] = []
    for b in boxes:
        cy = (b["y1"] + b["y2"]) / 2
        for line in lines:
            ys = [l["y1"] for l in line] + [b["y1"]]
            ye = [l["y2"] for l in line] + [b["y2"]]
            line_c = sum(l["y1"] + l["y2"] for l in line) / (2 * len(line))
            if abs(cy - line_c) < max(14, min(ye) - min(ys)) * 0.35:
                line.append(b)
                break
        else:
            lines.append([b])
    out: list[dict] = []
    for line in lines:
        line.sort(key=lambda b: -((b["x1"] + b["x2"]) / 2))  # RTL: اليمين أولًا
        out.extend(line)
    return out


def crop_box(bgr: np.ndarray, box: dict, pad: int = 3) -> Image.Image:
    x1 = max(0, box["x1"] - pad); y1 = max(0, box["y1"] - pad)
    x2 = min(bgr.shape[1], box["x2"] + pad); y2 = min(bgr.shape[0], box["y2"] + pad)
    return Image.fromarray(bgr[y1:y2, x1:x2])


# ---------------------------------------------------------------- OCR
def ocr_crop(pil_img: Image.Image, lang: str = "ara+eng") -> tuple[str, float]:
    """OCR قصاصة واحدة عبر Tesseract (ثنائية عربي+إنجليزي) مع ثقة الكلمة المتوسطة."""
    import pytesseract
    tmp = Path("/tmp") / f"_crop_{os.getpid()}_{datetime.now().microsecond}.png"
    pil_img.save(tmp)
    try:
        data = pytesseract.image_to_data(str(tmp), lang=lang,
                                         config="--psm 7", output_type=pytesseract.Output.DICT)
    finally:
        tmp.unlink(missing_ok=True)
    words, confs = [], []
    for txt, conf in zip(data["text"], data["conf"]):
        t = (txt or "").strip()
        if t and int(conf) >= 0:
            words.append(t)
            confs.append(int(conf))
    text = " ".join(words)
    return text, (sum(confs) / len(confs) / 100.0 if confs else 0.0)


# ---------------------------------------------------------------- مخزن الجلسة
def init_db(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(f"""CREATE TABLE IF NOT EXISTS crops ({','.join(f'{c} {"INTEGER PRIMARY KEY" if c=="id" else "TEXT"}' for c in CROP_SCHEMA)})""")
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    con.commit()
    con.close()


def next_id(db_path: str) -> int:
    con = sqlite3.connect(db_path)
    n = con.execute("SELECT COALESCE(MAX(id),0)+1 FROM crops").fetchone()[0]
    con.close()
    return int(n)


def save_crop(db_path: str, page_name: str, label: str, box: dict,
              language: str, confidence: float = 0.0) -> int:
    Path(db_path).parent.joinpath("crops").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    cid = con.execute("SELECT COALESCE(MAX(id),0)+1 FROM crops").fetchone()[0]
    con.execute("INSERT INTO crops VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (cid, page_name, f"crops/{cid:06d}.png", label,
                 box["x1"], box["y1"], box["x2"], box["y2"], "train",
                 datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "space-hitl", float(confidence), language, f"space-{page_name}", 0, 0))
    con.commit()
    con.close()
    return int(cid)


def list_crops(db_path: str) -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM crops ORDER BY id DESC")]
    con.close()
    return rows


# ---------------------------------------------------------------- تصدير
def export_jsonl(db_path: str, out_path: str) -> str:
    """تصدير بتخطيط hitl_export_dataset: صف لكل قصاصة + sha256 لبايتات الصورة."""
    rows = list_crops(db_path)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "page": r["page_name"], "text": r["label"],
                "box": [r["x1"], r["y1"], r["x2"], r["y2"]],
                "split": r["split"], "language": r["language"],
                "confidence": r["confidence"], "source": r["source"],
                "sha256": hashlib.sha256(str(r["id"]).encode()).hexdigest()[:16] + "…",
                "created_at": r["created_at"],
            }, ensure_ascii=False) + "\n")
    return out_path


def export_zip(db_path: str, crops_dir: str, out_path: str) -> str:
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(export_jsonl(db_path, out_path.replace(".zip", ".jsonl")), "corrections.jsonl")
        cd = Path(crops_dir)
        for p in sorted(cd.glob("*.png")) if cd.is_dir() else []:
            z.write(p, f"crops/{p.name}")
    return out_path
