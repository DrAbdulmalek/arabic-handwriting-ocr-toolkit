#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a local Hugging Face DatasetDict from a locked JSONL + base64 ZIP export.

This adapter is intentionally offline and fail-closed:
- verifies the complete source manifest against every image in the ZIP;
- verifies train-clean is an exact, locked-only subset of that manifest;
- never edits the source and never overwrites an existing output directory;
- creates only a single 'train' split, allowing the training script to create
  its explicitly diagnostic same-page 10% holdout when no val split exists.

No dataset, image, model, or report is uploaded anywhere.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image


_ALLOWED_SCRIPT_CLASSES = {"ar", "en", "number", "mixed", "symbol"}
_ALLOWED_SAMPLE_TYPES = {"WORD", "PHRASE", "NUMBER", "LATIN", "MIXED", "PUNCTUATION", "SYMBOL"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path.name}:{line_no}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row must be an object at {path.name}:{line_no}")
        rows.append(row)
    return rows


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_zip_name(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(name)
        and not name.startswith("/")
        and "\\" not in name
        and not path.is_absolute()
        and ".." not in path.parts
        and len(path.parts) == 1
        and path.name == name
    )


def _verify_image(data: bytes, clip: str) -> None:
    if not data:
        raise ValueError(f"Empty image payload for {clip}")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
    except Exception as exc:
        raise ValueError(f"Invalid image payload for {clip}") from exc


def validate_locked_export(
    source_dir: str | Path,
    *,
    view_name: str = "train-clean.jsonl",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate the full archive and the selected locked training view."""
    root = Path(source_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Source path must be a directory")

    manifest_path = root / "manifest.jsonl"
    view_path = root / "analysis-v2" / view_name
    archive_path = root / "clips.zip.b64"
    for path in (manifest_path, view_path, archive_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest_bytes = manifest_path.read_bytes()
    view_bytes = view_path.read_bytes()
    archive_text = archive_path.read_text(encoding="ascii")
    compact_b64 = re.sub(r"\s+", "", archive_text)
    try:
        archive_bytes = base64.b64decode(compact_b64, validate=True)
    except Exception as exc:
        raise ValueError("clips.zip.b64 is not valid base64") from exc

    manifest = _read_jsonl(manifest_path)
    view = _read_jsonl(view_path)
    if not manifest or not view:
        raise ValueError("Manifest and selected training view must be non-empty")

    manifest_by_id: dict[str, dict[str, Any]] = {}
    manifest_names: set[str] = set()
    manifest_hashes: set[str] = set()
    for row in manifest:
        clip_id = str(row.get("id", ""))
        clip = str(row.get("clip", ""))
        digest = str(row.get("sha256", ""))
        if not clip_id or clip_id in manifest_by_id:
            raise ValueError("Manifest contains a missing or duplicate clip id")
        if not _safe_zip_name(clip):
            raise ValueError(f"Unsafe clip filename in manifest: {clip!r}")
        if clip in manifest_names:
            raise ValueError(f"Duplicate clip filename in manifest: {clip}")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in manifest_hashes:
            raise ValueError(f"Missing, invalid, or duplicate SHA-256 for {clip}")
        if not str(row.get("text", "")).strip() or not row.get("source"):
            raise ValueError(f"Missing locked text/source for {clip}")
        manifest_by_id[clip_id] = row
        manifest_names.add(clip)
        manifest_hashes.add(digest)

    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("clips.zip.b64 does not contain a valid ZIP archive") from exc

    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("ZIP archive contains duplicate member names")
        unsafe = [name for name in names if not _safe_zip_name(name)]
        if unsafe:
            raise ValueError(f"ZIP archive contains unsafe member name: {unsafe[0]}")
        if set(names) != manifest_names:
            missing = sorted(manifest_names - set(names))
            extra = sorted(set(names) - manifest_names)
            raise ValueError(
                f"ZIP members differ from manifest (missing={missing[:5]}, extra={extra[:5]})"
            )

        image_by_clip: dict[str, bytes] = {}
        for row in manifest:
            clip = str(row["clip"])
            payload = archive.read(clip)
            if _sha256(payload) != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {clip}")
            _verify_image(payload, clip)
            image_by_clip[clip] = payload

    seen_ids: set[str] = set()
    seen_clips: set[str] = set()
    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []
    for row in view:
        clip_id = str(row.get("id", ""))
        clip = str(row.get("clip", ""))
        digest = str(row.get("sha256", ""))
        if clip_id in seen_ids or clip in seen_clips or digest in seen_hashes:
            raise ValueError("Training view contains duplicate ids, clips, or hashes")
        source_row = manifest_by_id.get(clip_id)
        if source_row is None:
            raise ValueError(f"Training view id {clip_id!r} is absent from the source manifest")
        for key in ("clip", "sha256", "text"):
            if row.get(key) != source_row.get(key):
                raise ValueError(f"Training view {key} differs from source manifest for id {clip_id}")
        flags = set(row.get("cleaning_flags") or [])
        if row.get("exclude_from_training") is True or "unlocked_retained" in flags:
            raise ValueError(f"Training view contains an ineligible row: {clip_id}")
        if "duplicate_confirmed" in flags:
            raise ValueError(f"Training view contains a confirmed duplicate: {clip_id}")
        text = str(row.get("text", "")).strip()
        if not text:
            raise ValueError(f"Training view contains empty text: {clip_id}")
        script_class = str(row.get("script_class", ""))
        sample_type = str(row.get("sample_type", ""))
        if script_class not in _ALLOWED_SCRIPT_CLASSES:
            raise ValueError(f"Unknown script_class for id {clip_id}: {script_class!r}")
        if sample_type not in _ALLOWED_SAMPLE_TYPES:
            raise ValueError(f"Unknown sample_type for id {clip_id}: {sample_type!r}")

        records.append({
            "image": {"bytes": image_by_clip[clip], "path": clip},
            "text": text,
            "page": str(row.get("split_key") or row.get("page_id_canonical") or "unknown"),
            "language": str(row.get("language") or "unknown"),
            "sample_type": sample_type,
            "script_class": script_class,
            "clip_id": clip_id,
        })
        seen_ids.add(clip_id)
        seen_clips.add(clip)
        seen_hashes.add(digest)

    if not records:
        raise ValueError("No eligible training rows remain")

    metadata = {
        "format_version": 1,
        "source": "LOCKED_MANIFEST_TRAIN_CLEAN",
        "source_dir_name": root.name,
        "view_name": view_name,
        "manifest_rows": len(manifest),
        "training_rows": len(records),
        "manifest_sha256": _sha256(manifest_bytes),
        "training_view_sha256": _sha256(view_bytes),
        "archive_sha256": _sha256(archive_bytes),
        "archive_members": len(manifest_names),
        "verified_image_hashes": len(image_by_clip),
        "unique_training_pages": len({row["page"] for row in records}),
        "diagnostic_holdout_required": True,
        "independent_golden_available": False,
        "uploaded": False,
    }
    return records, metadata


def build_hf_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    view_name: str = "train-clean.jsonl",
) -> dict[str, Any]:
    """Validate source data and save a new, local, train-only DatasetDict."""
    root = Path(source_dir).expanduser().resolve(strict=True)
    out = Path(output_dir).expanduser().resolve(strict=False)
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("Dataset output must be separate from the source directory")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")

    records, metadata = validate_locked_export(root, view_name=view_name)
    try:
        from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value
    except ImportError as exc:
        raise RuntimeError("Install the project requirements (datasets) to build the HF dataset") from exc

    features = Features({
        "image": HFImage(),
        "text": Value("string"),
        "page": Value("string"),
        "language": Value("string"),
        "sample_type": Value("string"),
        "script_class": Value("string"),
        "clip_id": Value("string"),
    })
    dataset = Dataset.from_dict({
        key: [record[key] for record in records]
        for key in features
    }, features=features)

    out.parent.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": dataset}).save_to_disk(str(out))
    (out / "locked_dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(out),
        "training_rows": len(records),
        "dataset_splits": ["train"],
        "unique_training_pages": metadata["unique_training_pages"],
        "verified_image_hashes": metadata["verified_image_hashes"],
        "uploaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="تحويل v422 train-clean + clips.zip.b64 إلى DatasetDict محلي موثّق"
    )
    parser.add_argument("--source-dir", required=True, help="مجلد v422 الذي يحتوي manifest وanalysis-v2 وclips.zip.b64")
    parser.add_argument("--out", required=True, help="مجلد إخراج جديد؛ الموجود يُرفض")
    parser.add_argument(
        "--view",
        default="train-clean.jsonl",
        choices=("train-clean.jsonl", "train-clean-nopunct.jsonl"),
        help="عرض التدريب المقفل المراد تصديره",
    )
    args = parser.parse_args()
    result = build_hf_dataset(args.source_dir, args.out, view_name=args.view)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
