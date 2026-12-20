#!/usr/bin/env python3
"""Analyze handwriting correction patterns (JSONL) -> readiness report.

Input rows (flexible keys): image/clip, text/correction, language/lang,
source, optional initial_box/box_initial and final_box/box_final as
{x,y,w,h} or [x,y,w,h] (fractions or pixels; deltas reported as-is).
Outputs: report.md, lexicon.json, golden.jsonl, train.jsonl in --out dir.
Golden set: deterministic by source page, capped 200/language, never trained.
"""
import argparse, hashlib, json, statistics
from collections import Counter, defaultdict
from pathlib import Path

MILESTONES = [300, 1000, 3000]

def box(v):
    if isinstance(v, dict):
        return [float(v.get(k, 0)) for k in ("x", "y", "w", "h")]
    if isinstance(v, (list, tuple)) and len(v) == 4:
        return [float(x) for x in v]
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rows = []
    for f in a.inputs:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    norm = []
    for r in rows:
        norm.append({
            "image": r.get("image") or r.get("clip") or "",
            "text": (r.get("text") or r.get("correction") or "").strip(),
            "language": r.get("language") or r.get("lang") or "?",
            "source": r.get("source") or "",
            "initial_box": box(r.get("initial_box") or r.get("box_initial")),
            "final_box": box(r.get("final_box") or r.get("box_final")),
        })
    norm = [r for r in norm if r["text"]]
    by_lang = Counter(r["language"] for r in norm)
    words = Counter(w for r in norm for w in r["text"].split())
    deltas = defaultdict(list)
    for r in norm:
        if r["initial_box"] and r["final_box"]:
            for i, k in enumerate(("dx", "dy", "dw", "dh")):
                deltas[k].append(r["final_box"][i] - r["initial_box"][i])
    # golden: whole source pages, deterministic order, cap 200/lang
    golden, train = [], []
    pages = sorted({r["source"] for r in norm},
                   key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    golden_pages, gcount = set(), Counter()
    for p in pages:
        langs = Counter(r["language"] for r in norm if r["source"] == p)
        if all(gcount[l] + c <= 200 for l, c in langs.items()) and len(golden) < 200 * max(1, len(by_lang)):
            # reserve golden only once a language nears its first milestone
            if any(by_lang[l] >= 250 for l in langs):
                golden_pages.add(p); gcount.update(langs)
    for r in norm:
        (golden if r["source"] in golden_pages else train).append(r)
    lines = ["# جاهزية أنماط خط اليد", "",
             f"- أنماط مصححة: **{len(norm)}** " +
             "، ".join(f"{l}: {c}" for l, c in sorted(by_lang.items())),
             f"- كلمات فريدة في المعجم: **{len(words)}**",
             f"- صفحات مصدر: {len(pages)}", ""]
    for lang in sorted(set(by_lang) | {"ar", "en"}):
        c = by_lang.get(lang, 0)
        nxt = next((m for m in MILESTONES if c < m), None)
        lines.append(f"- {lang}: {c}" + (f" — المتبقي للهدف {nxt}: {nxt-c}" if nxt else " — تجاوز كل الأهداف"))
    lines += ["", "## خطأ القص (المربع النهائي − الابتدائي)"]
    if deltas:
        for k in ("dx", "dy", "dw", "dh"):
            v = deltas[k]
            lines.append(f"- {k}: وسيط {statistics.median(v):+.4f}، متوسط {statistics.mean(v):+.4f}، n={len(v)}")
        lines.append("- الوسيط الموجب في dw/dh يعني أن القص الابتدائي ضيّق ويحتاج هامشاً أوسع بهذا القدر تقريباً.")
    else:
        lines.append("- لا مربعات ابتدائية/نهائية في هذه الدفعة بعد؛ ستظهر الإحصاءات من أنماط وضعية التعليم في الواجهة.")
    lines += ["", f"## التقسيم", f"- ذهبية (لا تُدرَّب): {len(golden)}",
              f"- تدريب: {len(train)}",
              "- تُحجز المجموعة الذهبية (200/لغة، بصفحات كاملة) عندما تقترب لغة من 250 نمطاً، حتى لا تُستهلك الدفعات الصغيرة كلها في القياس.",
              "", "## أكثر الكلمات تكراراً",
              ", ".join(f"{w}×{c}" for w, c in words.most_common(20)) or "-"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "lexicon.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, data in (("golden.jsonl", golden), ("train.jsonl", train)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
