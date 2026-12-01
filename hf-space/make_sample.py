#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_sample.py — توليد صفحة اصطناعية شبيهة بالخط اليدوي (كلمات عربية/إنجليزية
عامة بلا أي بيانات حقيقية أو مريض) لاستخدام الـSpace التجريبي فورًا بلا رفع.
المصدر الإملائي: قائمة كلمات عامة مضمّنة هنا — لا يُقرأ أي ملف خارجي.
"""
from __future__ import annotations

import random
from pathlib import Path

WORDS_AR = ["المريض", "الجرعة", "مرتين", "يومياً", "الطبيب", "الفحص", "النتيجة",
            "الدواء", "صيدلية", "مستشفى", "التحليل", "أسبوعين", "بعد", "الأكل",
            "كبسولة", "الحرارة", "ضغط", "الدم", "التقرير", "المراجعة"]
WORDS_EN = ["Patient", "Dose", "Daily", "Doctor", "Report", "Clinic", "Tablet",
            "Follow-up", "Results", "Next"]


def _pick_font() -> str | None:
    """أول خط يدعم العربية من قائمة مرشحة (Docker: Noto Naskh؛ محليًا: FreeSerif)."""
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/fonts-noto-core/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            return p
    return None


def make_sample_page(out_path: str, seed: int = 7, width: int = 1100,
                     height: int = 1500) -> str:
    """صفحة 'ممسوحة': خلفية ورقية + أسطر كلمات بميل وخلفية ضوضاء خفيفة."""
    from PIL import Image, ImageDraw, ImageFilter
    rng = random.Random(seed)
    img = Image.new("RGB", (width, height), (247, 244, 236))
    d = ImageDraw.Draw(img)
    font = _pick_font()
    size = 34 if font else 28
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(font, size) if font else ImageFont.load_default()
    except Exception:
        from PIL import ImageFont
        f = ImageFont.load_default()

    y = 140
    while y < height - 160:
        line_words = [rng.choice(WORDS_AR) for _ in range(rng.randint(3, 5))]
        if rng.random() < 0.3:
            line_words += [rng.choice(WORDS_EN)]
        x = width - 120  # RTL: نبدأ من اليمين
        for wtxt in line_words:
            d.text((x, y), wtxt, fill=(28 + rng.randint(0, 25), 25 + rng.randint(0, 20),
                                     30 + rng.randint(0, 15)), font=f, anchor="rs")
            x -= int(d.textlength(wtxt, font=f)) + rng.randint(14, 30)
            if x < 120:
                break
        y += rng.randint(58, 78)
    # محاكاة مسح: ضوضاء + طفح خفيف + ميل طفيف
    img = img.filter(ImageFilter.GaussianBlur(0.4))
    img = img.rotate(0.7, expand=False, fillcolor=(247, 244, 236),
                     resample=Image.BICUBIC)
    noise = img.convert("L").point(lambda p: max(0, min(255, p + (rng.randint(-9, 9)))))
    out = Image.merge("RGB", (noise, noise, noise))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, quality=92)
    return out_path


if __name__ == "__main__":
    import sys
    print("sample:", make_sample_page(sys.argv[1] if len(sys.argv) > 1
                                      else "assets/sample_page.png"))
