#!/usr/bin/env python3
"""OCR text suggestion + text analysis for handwriting clips.

Engine order: tesseract (ara+eng) if installed -> otherwise no OCR
draft is invented; the lexicon layer still ranks corrections for a
draft the owner types or a future engine supplies. Every suggestion
is a draft for owner correction, never saved as ground truth.

Analysis: language by script, lexicon/medical-word hits from the
owner's corrected patterns, so each correction feeds the lexicon.
"""
import json, re, shutil, subprocess
from pathlib import Path

MEDICAL_HINTS = {"كسور", "التهاب", "المفاصل", "علاج", "المضاعفات",
                 "اللقمة", "الأنسية", "الكعبرة", "amoxicillin",
                 "ciprofloxacin", "ofloxacin"}


def detect_language(text):
    ar = len(re.findall(r"[؀-ۿ]", text or ""))
    en = len(re.findall(r"[A-Za-z]", text or ""))
    return "ar" if ar >= en else "en"


def ocr_draft(image_path):
    """Return (draft, engine). Empty draft if no engine available."""
    if shutil.which("tesseract"):
        try:
            out = subprocess.run(
                ["tesseract", str(image_path), "stdout", "-l", "ara+eng",
                 "--psm", "7"], capture_output=True, text=True, timeout=30)
            return out.stdout.strip(), "tesseract-ara+eng"
        except Exception:
            pass
    return "", "none"


def _edit(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]


def lexicon_suggestions(draft, lexicon, limit=5):
    """Rank lexicon words near the draft (frequency breaks ties)."""
    words = lexicon.get("words", lexicon)
    scored = []
    for w, freq in words.items():
        d = _edit(draft.strip(), w)
        if d <= max(1, len(w) // 3):
            scored.append((d, -freq, w))
    return [w for _, _, w in sorted(scored)[:limit]]


def analyze_text(text, lexicon=None):
    words = [w for w in re.findall(r"[^\s\.,،؛:()\[\]]+", text or "")
             if w != "-"]
    known = set((lexicon or {}).get("words", {}))
    return dict(language=detect_language(text), words=words,
                in_lexicon=[w for w in words if w in known],
                medical=[w for w in words if w in MEDICAL_HINTS],
                new_words=[w for w in words if w not in known])


if __name__ == "__main__":
    import sys
    lex_path = Path(__file__).parent / "pattern-analysis-144/lexicon.json"
    lex = json.loads(lex_path.read_text()) if lex_path.exists() else {}
    for arg in sys.argv[1:]:
        if Path(arg).suffix.lower() in {".png", ".jpg", ".jpeg"}:
            draft, engine = ocr_draft(arg)
            print(json.dumps(dict(image=arg, draft=draft, engine=engine,
                                  suggestions=lexicon_suggestions(draft, lex),
                                  analysis=analyze_text(draft, lex)),
                             ensure_ascii=False))
        else:
            print(json.dumps(dict(text=arg,
                                  suggestions=lexicon_suggestions(arg, lex),
                                  analysis=analyze_text(arg, lex)),
                             ensure_ascii=False))
