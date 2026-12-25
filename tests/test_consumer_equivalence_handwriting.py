"""G0-G7 consumer equivalence tests (synthetic only).

No personal clips, corrections, weights or ocr-core install required:
the harness injects a deterministic predict_fn standing in for
6_predict.predict_image's return value. TrOCR itself is not replaced.
"""
import importlib.util
import sys
from pathlib import Path

_PATH = (Path(__file__).resolve().parents[1] / "scripts"
         / "consumer_equivalence_handwriting.py")
_spec = importlib.util.spec_from_file_location(
    "consumer_equivalence_handwriting", _PATH)
harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = harness  # dataclasses resolve via sys.modules
_spec.loader.exec_module(harness)


def test_synthetic_sample_set_covers_required_categories():
    cats = {s.category for s in harness.SAMPLES}
    assert cats == {"single_word", "line", "drug", "dose_number", "hard"}
    assert len(harness.SAMPLES) == 36
    assert sum(1 for s in harness.SAMPLES if s.critical) == 19


def test_adapter_preserves_direct_output_exactly(tmp_path):
    report = harness.run_equivalence(tmp_path, repeat=2)
    agg = report["aggregate"]
    assert agg["exact_match"] == agg["samples"] == 36
    assert agg["token_order_equal"] == 36
    assert agg["word_loss_total"] == 0
    assert agg["critical_loss_total"] == 0
    assert agg["cer_direct_mean"] == agg["cer_adapter_mean"]
    assert agg["wer_direct_mean"] == agg["wer_adapter_mean"]
    assert agg["errors"] == 0


def test_confidence_stays_zero_and_output_is_draft(tmp_path):
    report = harness.run_equivalence(tmp_path, repeat=1)
    assert report["aggregate"]["confidence_all_zero"] is True
    assert report["aggregate"]["draft_all"] is True
    assert all(r["confidence"] == 0.0 for r in report["rows"])


def test_fallback_and_audit_lock_unchanged(tmp_path):
    report = harness.run_equivalence(tmp_path, repeat=1)
    assert all(report["fallback"].values()), report["fallback"]
    assert all(report["audit_lock"].values()), report["audit_lock"]
    assert report["aggregate"]["pass"] is True


def test_metrics_detect_loss_when_it_exists():
    # Guard against a harness that always reports zero loss.
    assert harness.word_loss("Paracetamol 500 mg", "Paracetamol") == \
        ["500", "mg"]
    assert harness.cer("كسر", "كسر") == 0.0
    assert harness.wer("ألم في الركبة", "ألم الركبة") > 0.0
