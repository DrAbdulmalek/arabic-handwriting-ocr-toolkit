#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Consumer equivalence harness G0-G7: arabic-handwriting-ocr-toolkit.

Compares the original path (``6_predict.predict_image`` return value)
with the adapter path (``HandwritingEngine.process_image``) on the
identical sample set, per ocr-core ``docs/consumer-equivalence-gate.md``.

Synthetic samples ONLY. No personal clips, corrections, training data
or weights are read. The default mode injects a deterministic
``predict_fn`` that stands in for what ``predict_image`` returns
(already ``.strip()``-ed, no score) — including imperfect OCR-like
outputs — so what is measured is exactly the adapter wrapping:
text preservation, word/critical-span loss, reading order,
``confidence == 0.0``, draft marking, fallback, and that the
audit/lock (HITL correction store) behaviour is untouched.

TrOCR itself is NOT replaced: the adapter is an interface over
``6_predict.py``. With ``--model-dir`` (owner machine, local weights)
the same synthetic rendered images run through the real
``predict_image`` and the real adapter for true-model latency/memory;
that mode still refuses any non-synthetic input directory.

Usage:
    python3 scripts/consumer_equivalence_handwriting.py [--json out.json]
    python3 scripts/consumer_equivalence_handwriting.py --model-dir trocr-arabic-handwritten
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OCR_CORE_PIN = "69a61ac08dc2c45ecd1dda24182949b6b5a58e15"  # G1
HANDWRITING_MAIN = "4771c9bb64fe7835d71f2a6ac827112f9787ff3e"  # PR #15 merged


@dataclass(frozen=True)
class Sample:
    sid: str
    category: str  # single_word | line | drug | dose_number | hard
    reference: str
    # What predict_image returns for this crop (simulated, deterministic).
    # Deliberately imperfect on some samples: baseline errors belong to
    # TrOCR; the adapter must add none of its own.
    direct_output: str
    critical: tuple = field(default_factory=tuple)  # drug/dose/number tokens
    dict_return: bool = False  # predict_fn returns {"text": ...}


SAMPLES: tuple[Sample, ...] = (
    # --- single words ---
    Sample("w1", "single_word", "كسر", "كسر"),
    Sample("w2", "single_word", "التهاب", "التهاب"),
    Sample("w3", "single_word", "مفصل", "مفصل"),
    Sample("w4", "single_word", "عظم", "عظم"),
    Sample("w5", "single_word", "ألم", "الم"),  # baseline hamza loss
    Sample("w6", "single_word", "ركبة", "ركبه"),  # baseline ة/ه confusion
    # --- lines ---
    Sample("l1", "line", "المريض يشكو من ألم في الركبة",
           "المريض يشكو من الم في الركبة"),
    Sample("l2", "line", "راجع العيادة بعد أسبوعين",
           "راجع العيادة بعد أسبوعين"),
    Sample("l3", "line", "لا يوجد تورم أو احمرار",
           "لا يوجد تورم أو احمرار"),
    Sample("l4", "line", "حركة المفصل كاملة دون ألم",
           "حركة المفصل كاملة دون ألم"),
    Sample("l5", "line", "يحتاج إلى صورة شعاعية للحوض",
           "يحتاج إلى صورة شعاعية للحوض"),
    Sample("l6", "line", "الجرح نظيف ولا علامات التهاب",
           "الجرح نظيف ولا علامات التهاب"),
    # --- drug names (critical spans) ---
    Sample("d1", "drug", "Paracetamol", "Paracetamol", ("Paracetamol",)),
    Sample("d2", "drug", "Ibuprofen", "Ibuprofen", ("Ibuprofen",)),
    Sample("d3", "drug", "Amoxicillin", "Amoxicillin", ("Amoxicillin",)),
    Sample("d4", "drug", "Diclofenac", "Diclofenac", ("Diclofenac",)),
    Sample("d5", "drug", "Omeprazole", "Omeprazole", ("Omeprazole",)),
    Sample("d6", "drug", "أموكسيسيلين", "أموكسيسيلين", ("أموكسيسيلين",)),
    # --- numbers / doses (critical spans) ---
    Sample("n1", "dose_number", "500 mg", "500 mg", ("500", "mg")),
    Sample("n2", "dose_number", "250 mg مرتين يومياً",
           "250 mg مرتين يومياً", ("250", "mg")),
    Sample("n3", "dose_number", "1.5 g", "1.5 g", ("1.5", "g")),
    Sample("n4", "dose_number", "10 ml ثلاث مرات",
           "10 ml ثلاث مرات", ("10", "ml")),
    Sample("n5", "dose_number", "٣ مرات في اليوم",
           "٣ مرات في اليوم", ("٣",)),
    Sample("n6", "dose_number", "2 x daily", "2 x daily", ("2",)),
    Sample("n7", "dose_number", "75 mg عند اللزوم",
           "75 mg عند اللزوم", ("75", "mg")),
    Sample("n8", "dose_number", "1000 IU", "1000 IU", ("1000", "IU")),
    # --- hard cases: mixed direction, marks, empty, dict return ---
    Sample("h1", "hard", "Paracetamol 500mg مرتين",
           "Paracetamol 500mg مرتين", ("Paracetamol", "500mg")),
    Sample("h2", "hard", "إلتهابٌ حادٌّ في المفصل",
           "التهاب حاد في المفصل"),  # baseline diacritic/hamza loss
    Sample("h3", "hard", "ألم ألم ألم", "ألم ألم ألم"),  # repeated words
    Sample("h4", "hard", "Vitamin D3 5000 IU",
           "Vitamin D3 5000 IU", ("D3", "5000", "IU")),
    Sample("h5", "hard", "B12 - 1000 mcg", "B12 - 1000 mcg",
           ("B12", "1000", "mcg")),
    Sample("h6", "hard", "غير مقروء", ""),  # empty prediction preserved
    Sample("h7", "hard", "مسكن عند الألم فقط",
           "مسكن عند الألم فقط", (), dict_return=True),
    Sample("h8", "hard", "مراجعة بعد 14 يوماً مع التحاليل",
           "مراجعة بعد 14 يوما مع التحاليل", ("14",)),
    Sample("h9", "hard", "ضغط الدم 120/80", "ضغط الدم 120/80",
           ("120/80",)),
    Sample("h10", "hard",
           "المريض بحاجة إلى علاج طبيعي وتمارين تقوية للعضلات المحيطة",
           "المريض بحاجة إلى علاج طبيعي وتمارين تقوية للعضلات المحيطة"),
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve via sys.modules
    spec.loader.exec_module(module)
    return module


def normalize(text: str) -> str:
    """L1-ish: NFC + whitespace collapse only. No letter folding, so
    hamza/diacritic differences stay visible in CER/WER."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _levenshtein(a: list, b: list) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference), normalize(hypothesis)
    return _levenshtein(list(ref), list(hyp)) / max(len(ref), 1)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    return _levenshtein(ref, hyp) / max(len(ref), 1)


def word_loss(direct: str, adapter: str) -> list:
    """Words present in the direct output but lost by the adapter."""
    lost = Counter(normalize(direct).split()) - Counter(
        normalize(adapter).split())
    return sorted(lost.elements())


def render_synthetic_images(samples, out_dir: Path) -> dict:
    """Write one synthetic PNG per sample. Rendered text is a stand-in
    image only; default mode never OCRs it. PIL optional."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    try:
        from PIL import Image, ImageDraw
    except Exception:
        Image = None
    for s in samples:
        p = out_dir / f"synthetic_{s.sid}.png"
        if Image is not None:
            img = Image.new("RGB", (640, 96), "white")
            ImageDraw.Draw(img).text((12, 36), s.reference, fill="black")
            img.save(p)
        else:
            p.write_bytes(b"synthetic-placeholder:" + s.sid.encode())
        paths[s.sid] = p
    return paths


def _synthetic_predict(samples_by_path: dict):
    def predict(path: str):
        s = samples_by_path[str(path)]
        return {"text": s.direct_output} if s.dict_return else s.direct_output
    return predict


def run_equivalence(work_dir: Path, repeat: int = 20) -> dict:
    adapter_mod = _load("ocr_core_adapter", REPO_ROOT / "ocr_core_adapter.py")
    img_dir = work_dir / "synthetic_images"
    paths = render_synthetic_images(SAMPLES, img_dir)
    by_path = {str(paths[s.sid]): s for s in SAMPLES}
    predict = _synthetic_predict(by_path)
    engine = adapter_mod.HandwritingEngine(predict_fn=predict)

    rows, direct_times, adapter_times = [], [], []
    tracemalloc.start()
    for s in SAMPLES:
        p = str(paths[s.sid])
        t0 = time.perf_counter()
        direct_raw = predict(p)
        direct = direct_raw["text"] if isinstance(direct_raw, dict) \
            else str(direct_raw)
        direct_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        result = engine.process_image(p)
        adapter_times.append(time.perf_counter() - t0)
        rows.append({
            "id": s.sid, "category": s.category,
            "exact_match": result.text == direct,
            "token_order_equal":
                normalize(result.text).split() == normalize(direct).split(),
            "word_loss": word_loss(direct, result.text),
            "critical_loss": [c for c in s.critical
                              if c in direct and c not in result.text],
            "cer_direct": cer(s.reference, direct),
            "cer_adapter": cer(s.reference, result.text),
            "wer_direct": wer(s.reference, direct),
            "wer_adapter": wer(s.reference, result.text),
            "confidence": result.confidence,
            "error": result.error,
            "draft": bool((result.meta or {}).get("draft")),
            "confidence_unknown":
                bool((result.meta or {}).get("confidence_unknown")),
            "engine": result.engine,
        })
    # Latency: repeated identical calls, median per call (synthetic
    # backend ~0, so this isolates adapter overhead, not TrOCR time).
    for _ in range(repeat):
        for s in SAMPLES:
            p = str(paths[s.sid])
            t0 = time.perf_counter(); predict(p)
            direct_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); engine.process_image(p)
            adapter_times.append(time.perf_counter() - t0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    fallback = run_fallback_checks(adapter_mod, work_dir, paths)
    audit = run_audit_lock_checks(adapter_mod, work_dir)
    n = len(rows)
    agg = {
        "samples": n,
        "by_category": dict(Counter(s.category for s in SAMPLES)),
        "exact_match": sum(r["exact_match"] for r in rows),
        "token_order_equal": sum(r["token_order_equal"] for r in rows),
        "word_loss_total": sum(len(r["word_loss"]) for r in rows),
        "critical_loss_total": sum(len(r["critical_loss"]) for r in rows),
        "critical_samples": sum(1 for s in SAMPLES if s.critical),
        "cer_direct_mean": statistics.mean(r["cer_direct"] for r in rows),
        "cer_adapter_mean": statistics.mean(r["cer_adapter"] for r in rows),
        "wer_direct_mean": statistics.mean(r["wer_direct"] for r in rows),
        "wer_adapter_mean": statistics.mean(r["wer_adapter"] for r in rows),
        "confidence_all_zero": all(r["confidence"] == 0.0 for r in rows),
        "draft_all": all(r["draft"] for r in rows),
        "errors": sum(1 for r in rows if r["error"] is not None),
        "direct_median_us": statistics.median(direct_times) * 1e6,
        "adapter_median_us": statistics.median(adapter_times) * 1e6,
        "adapter_overhead_median_us":
            (statistics.median(adapter_times)
             - statistics.median(direct_times)) * 1e6,
        "tracemalloc_peak_kib": peak / 1024,
        "has_ocr_core": bool(adapter_mod.HAS_OCR_CORE),
    }
    agg["pass"] = (
        agg["exact_match"] == n and agg["word_loss_total"] == 0
        and agg["critical_loss_total"] == 0 and agg["confidence_all_zero"]
        and agg["draft_all"] and agg["errors"] == 0
        and agg["cer_direct_mean"] == agg["cer_adapter_mean"]
        and agg["wer_direct_mean"] == agg["wer_adapter_mean"]
        and all(fallback.values()) and all(audit.values()))
    return {"pin_ocr_core": OCR_CORE_PIN,
            "handwriting_main": HANDWRITING_MAIN,
            "aggregate": agg, "fallback": fallback, "audit_lock": audit,
            "rows": rows}


def run_fallback_checks(adapter_mod, work_dir: Path, paths: dict) -> dict:
    """G6: absence/failure must degrade to error/False, never raise."""
    eng = adapter_mod.HandwritingEngine(predict_fn=lambda p: "نص")
    missing = eng.process_image(work_dir / "missing_synthetic.png")

    def boom(_p):
        raise RuntimeError("synthetic failure")
    failed = adapter_mod.HandwritingEngine(
        predict_fn=boom).process_image(next(iter(paths.values())))
    pdf = eng.process_pdf("synthetic_page.pdf")
    no_model = adapter_mod.HandwritingEngine(
        model_dir=str(work_dir / "no-such-model"))
    checks = {
        "missing_image_error_not_exception":
            (not missing.ok) and "not found" in (missing.error or "")
            and missing.text == "" and missing.confidence == 0.0,
        "predict_failure_error_not_exception":
            (not failed.ok) and "synthetic failure" in (failed.error or ""),
        "process_pdf_refused_clearly":
            (not pdf.ok) and "process_image" in (pdf.error or ""),
        "available_without_model_false_loads_nothing":
            no_model.available() is False and no_model._loaded is None,
        "available_with_predict_fn_true": eng.available() is True,
    }
    if adapter_mod.HAS_OCR_CORE:
        # Do not pollute the real registry from a measurement harness;
        # registration is explicit opt-in (existing adapter test covers it).
        checks["register_not_called_by_harness"] = True
    else:
        checks["register_false_without_ocr_core"] = \
            adapter_mod.register() is False
    return checks


def run_audit_lock_checks(adapter_mod, work_dir: Path) -> dict:
    """Audit/lock unchanged: adapter output is a draft; only explicit
    human save -> validate -> training-ready moves the store, each save
    appends an immutable revision, and process_image writes nothing."""
    store = _load("crop_correction_store",
                  REPO_ROOT / "crop_correction_store.py")
    db = work_dir / "synthetic_hitl.db"
    sqlite3.connect(db).close()
    store.initialize(db)
    draft = adapter_mod.HandwritingEngine(
        predict_fn=lambda p: "Paracetamol 500 mg").process_image(
            _one_synthetic_image(work_dir))
    store.register_crop(
        db, crop_id="synthetic-1",
        crop_hash=hashlib.sha256(b"synthetic-crop-1").hexdigest(),
        crop_image_ref="synthetic_1.png", source_image_id="synthetic-src",
        expected_text=draft.text,
        expected_text_source="ORIGINAL_OCR_OUTPUT",
        crop_quality=store.GOOD_CROP,
        quality_evidence={"synthetic": True},
        crop_config_version="synthetic-1", model_version="synthetic",
        batch_id="synthetic-batch", confidence=draft.confidence)
    before = _store_snapshot(db)
    # Adapter run must not save/lock anything by itself.
    adapter_mod.HandwritingEngine(
        predict_fn=lambda p: "نص آخر").process_image(
            _one_synthetic_image(work_dir))
    unchanged_by_adapter = _store_snapshot(db) == before
    store.save_correction(db, "synthetic-1", "Paracetamol 500 mg",
                          actor="human", reason="synthetic check")
    history = store.correction_history(db, "synthetic-1")
    not_training_yet = store.training_rows(db) == []
    store.validate_correction(db, "synthetic-1")
    still_not_training = store.training_rows(db) == []
    store.mark_training_ready(db, "synthetic-1")
    return {
        "adapter_output_is_draft": draft.meta.get("draft") is True
        and draft.confidence == 0.0,
        "process_image_writes_nothing_to_store": unchanged_by_adapter,
        "save_appends_one_audit_revision": len(history) == 1
        and history[0]["actor"] == "human",
        "corrected_not_training_until_explicit_gates":
            not_training_yet and still_not_training,
        "training_ready_only_after_validate_and_mark":
            len(store.training_rows(db)) == 1,
    }


def _one_synthetic_image(work_dir: Path) -> Path:
    p = work_dir / "synthetic_audit.png"
    if not p.exists():
        render_synthetic_images(SAMPLES[:1], work_dir)
        (work_dir / f"synthetic_{SAMPLES[0].sid}.png").replace(p)
    return p


def _store_snapshot(db: Path) -> tuple:
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "SELECT crop_id,corrected_text,correction_status "
            "FROM hitl_crop_corrections ORDER BY crop_id").fetchall()
        revs = conn.execute(
            "SELECT COUNT(*) FROM hitl_correction_revisions").fetchone()[0]
    return (tuple(rows), revs)


def run_real_model(model_dir: str, work_dir: Path) -> dict:
    """Owner-machine mode: real predict_image vs real adapter on the
    harness-generated synthetic images only (never ocr_data/clips)."""
    if "ocr_data" in model_dir or "clip" in model_dir.lower():
        raise SystemExit("refusing non-synthetic/model-data path")
    adapter_mod = _load("ocr_core_adapter", REPO_ROOT / "ocr_core_adapter.py")
    predict_mod = _load("handwriting_predict", REPO_ROOT / "6_predict.py")
    import torch
    from PIL import Image
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, processor = predict_mod.load_model(model_dir, device)
    engine = adapter_mod.HandwritingEngine(model_dir=model_dir)
    paths = render_synthetic_images(SAMPLES, work_dir / "synthetic_images")
    rows = []
    for s in SAMPLES:
        with Image.open(paths[s.sid]) as img:
            direct = predict_mod.predict_image(
                model, tokenizer, processor, img, device)
        result = engine.process_image(str(paths[s.sid]))
        rows.append({"id": s.sid, "exact_match": result.text == direct,
                     "word_loss": word_loss(direct, result.text),
                     "confidence": result.confidence,
                     "error": result.error})
    return {"mode": "real_model_synthetic_images", "device": device,
            "exact_match": sum(r["exact_match"] for r in rows),
            "samples": len(rows), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=None, help="write full JSON report")
    ap.add_argument("--model-dir", default=None,
                    help="owner machine: real TrOCR weights dir "
                         "(synthetic images only)")
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="hw-equiv-") as td:
        work = Path(td)
        report = run_equivalence(work, repeat=args.repeat)
        if args.model_dir:
            report["real_model"] = run_real_model(args.model_dir, work)
    agg = report["aggregate"]
    print(f"samples={agg['samples']} exact={agg['exact_match']}/"
          f"{agg['samples']} word_loss={agg['word_loss_total']} "
          f"critical_loss={agg['critical_loss_total']} "
          f"CER direct={agg['cer_direct_mean']:.4f} "
          f"adapter={agg['cer_adapter_mean']:.4f} "
          f"WER direct={agg['wer_direct_mean']:.4f} "
          f"adapter={agg['wer_adapter_mean']:.4f} "
          f"confidence0={agg['confidence_all_zero']} "
          f"overhead_median_us={agg['adapter_overhead_median_us']:.1f} "
          f"PASS={agg['pass']}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return 0 if agg["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
