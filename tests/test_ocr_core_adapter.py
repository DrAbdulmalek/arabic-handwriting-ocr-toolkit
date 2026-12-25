"""Synthetic tests for the handwriting ocr-core adapter.

Mocked prediction only — no model, no clips, no personal data. The
adapter is loaded by file path so the test does not depend on sys.path
layout or on torch/transformers being installed.
"""
import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "ocr_core_adapter.py"
_spec = importlib.util.spec_from_file_location("ocr_core_adapter", _PATH)
adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapter)


def _crop(tmp_path):
    p = tmp_path / "synthetic_crop.png"
    p.write_bytes(b"not-a-real-image")  # predict_fn is mocked
    return p


def test_process_image_with_mocked_model(tmp_path):
    eng = adapter.HandwritingEngine(predict_fn=lambda path: "نص تجريبي")
    assert eng.name == "handwriting-trocr"
    assert eng.available() is True
    out = eng.process_image(_crop(tmp_path))
    assert out.ok and out.error is None
    assert out.text == "نص تجريبي"
    assert out.engine == "handwriting-trocr"
    assert out.confidence == 0.0  # unknown, never invented
    assert out.meta.get("draft") is True


def test_missing_image_is_error_not_exception(tmp_path):
    eng = adapter.HandwritingEngine(predict_fn=lambda path: "x")
    out = eng.process_image(tmp_path / "missing.png")
    assert not out.ok and "not found" in out.error
    assert out.text == "" and out.confidence == 0.0


def test_predict_failure_is_error_not_exception(tmp_path):
    def boom(path):
        raise RuntimeError("synthetic failure")

    out = adapter.HandwritingEngine(predict_fn=boom).process_image(
        _crop(tmp_path))
    assert not out.ok and "synthetic failure" in out.error


def test_available_without_model_is_false_and_loads_nothing(tmp_path):
    eng = adapter.HandwritingEngine(model_dir=str(tmp_path / "no-model"))
    assert eng.available() is False
    assert eng._loaded is None


def test_process_pdf_refused_clearly():
    out = adapter.HandwritingEngine(
        predict_fn=lambda path: "x").process_pdf("page.pdf")
    assert not out.ok and "process_image" in out.error


def test_register_only_when_ocr_core_present():
    if adapter.HAS_OCR_CORE:
        assert adapter.register() is True
        from ocr_core.engines.registry import engine_names, get_engine

        assert "handwriting-trocr" in engine_names()
        eng = get_engine("handwriting-trocr",
                         predict_fn=lambda path: "y")
        assert isinstance(eng, adapter.HandwritingEngine)
    else:
        assert adapter.register() is False
