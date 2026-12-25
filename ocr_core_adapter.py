"""Handwriting engine adapter implementing the ocr-core engine interface.

Code only. Inference stays where it already lives: ``6_predict.py``
(``load_model(model_dir, device)`` / ``predict_image(model, tokenizer,
processor, img, device, num_beams=4) -> str``), loaded lazily by file
path because its name is not importable. No clips, corrections, training
data, or model weights are read, copied, or referenced beyond the model
directory the caller passes in; nothing here moves data anywhere.

Contract (ocr-core ``engines/base.py``): ``name`` + ``available()`` +
``process_image(path) -> OCRResult`` + ``process_pdf(...)``. Failures are
reported in ``OCRResult.error``, never raised. ``predict_image`` returns
no score, so ``confidence`` stays ``0.0`` (= unknown in ocr-core) and is
never invented.

When ocr-core is not installed, minimal local stand-ins with the same
shape are used, so importing this module never requires ocr-core, torch,
or a model. ``available()`` never loads the model.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any, Callable, Optional

try:  # guarded optional dependency — absence is a supported state
    from ocr_core import OCREngine, OCRResult

    HAS_OCR_CORE = True
except Exception:  # ImportError or a broken optional install
    HAS_OCR_CORE = False

    class OCRResult:  # same shape as ocr_core.OCRResult (schema 1.0)
        def __init__(self, text="", engine="", confidence=0.0,
                     processing_time=0.0, error=None, pages=1, meta=None):
            self.text = text
            self.engine = engine
            self.confidence = confidence  # 0.0 = unknown, never invented
            self.processing_time = processing_time
            self.error = error
            self.pages = pages
            self.meta = dict(meta or {})

        @property
        def ok(self) -> bool:
            return self.error is None

    class OCREngine:  # same shape as ocr_core.OCREngine
        name: str = "base"

        def available(self) -> bool:
            return False

        def process_image(self, image_path) -> "OCRResult":
            raise NotImplementedError

        def process_pdf(self, pdf_path, max_pages=None) -> "OCRResult":
            raise NotImplementedError


class HandwritingEngine(OCREngine):
    """TrOCR handwriting recognition behind the ocr-core interface.

    ``predict_fn`` is an injection point (tests / alternative backends):
    called with the image path, returns the recognised text as ``str``
    (a dict with a ``"text"`` key is also accepted). Without it, the
    model in ``model_dir`` is loaded on first use via ``6_predict.py``.
    The output is a draft reading for the existing review/lock workflow,
    not ground truth.
    """

    name = "handwriting-trocr"

    def __init__(self, model_dir: str = "trocr-arabic-handwritten",
                 device: Optional[str] = None, num_beams: int = 4,
                 predict_fn: Optional[Callable[[str], Any]] = None):
        self.model_dir = model_dir
        self.device = device
        self.num_beams = num_beams
        self._predict_fn = predict_fn
        self._loaded = None  # (model, tokenizer, processor, device)

    def available(self) -> bool:
        """Cheap check only — never loads the model or torch weights."""
        if self._predict_fn is not None:
            return True
        if not Path(self.model_dir).exists():
            return False
        return all(importlib.util.find_spec(m) is not None
                   for m in ("torch", "PIL", "transformers"))

    def _predict(self, image_path: str) -> str:
        if self._predict_fn is not None:
            out = self._predict_fn(image_path)
            return str(out.get("text", "")) if isinstance(out, dict) \
                else str(out)
        if self._loaded is None:
            import torch
            from PIL import Image  # noqa: F401  (checked in available)

            spec = importlib.util.spec_from_file_location(
                "handwriting_predict",
                Path(__file__).resolve().parent / "6_predict.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            device = self.device or (
                "cuda" if torch.cuda.is_available() else "cpu")
            model, tokenizer, processor = module.load_model(
                self.model_dir, device)
            self._loaded = (module, model, tokenizer, processor, device)
        module, model, tokenizer, processor, device = self._loaded
        from PIL import Image

        with Image.open(image_path) as img:
            return module.predict_image(model, tokenizer, processor, img,
                                        device, self.num_beams)

    def process_image(self, image_path) -> OCRResult:
        start = time.monotonic()
        path = Path(image_path)
        if not path.is_file():
            return OCRResult(engine=self.name,
                             error=f"image not found: {path}")
        try:
            text = self._predict(str(path))
        except Exception as exc:  # report, never raise (ocr-core contract)
            return OCRResult(
                engine=self.name,
                processing_time=time.monotonic() - start,
                error=f"{type(exc).__name__}: {exc}")
        return OCRResult(
            text=text, engine=self.name,
            confidence=0.0,  # predict_image gives no score: unknown
            processing_time=time.monotonic() - start,
            meta={"confidence_unknown": True, "draft": True})

    def process_pdf(self, pdf_path, max_pages: Optional[int] = None
                    ) -> OCRResult:
        # This engine reads single word/line crops, not pages. Callers
        # segment first (existing crop tooling) and call process_image.
        return OCRResult(
            engine=self.name,
            error="handwriting-trocr reads single crops via "
                  "process_image; PDF/page input is not supported")


def register() -> bool:
    """Register in the ocr-core registry, if ocr-core is installed.

    Explicit opt-in only; importing this module registers nothing.
    Returns True when registered. Registration is local to this process
    and this repository — no engine, weights, or data enter ocr-core.
    """
    if not HAS_OCR_CORE:
        return False
    from ocr_core.engines.registry import EngineInfo, register_engine

    register_engine(
        EngineInfo(
            name=HandwritingEngine.name,
            module=__name__,
            class_name="HandwritingEngine",
            description="Local TrOCR handwriting (single crops); "
                        "confidence unknown (0.0)",
            license_note="Code in this repository; model weights are "
                         "loaded locally and never bundled"),
        factory=lambda **kwargs: HandwritingEngine(**kwargs))
    return True


__all__ = ["HAS_OCR_CORE", "HandwritingEngine", "OCRResult", "register"]
