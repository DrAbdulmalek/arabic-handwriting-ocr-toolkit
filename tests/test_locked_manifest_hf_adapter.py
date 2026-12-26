"""Tests for the locked-manifest to local HF Dataset adapter."""
import base64
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from locked_manifest_hf_adapter import validate_locked_export, build_hf_dataset


class LockedManifestAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "v422"
        (self.root / "analysis-v2").mkdir(parents=True)
        self.payloads = {}
        manifest_rows = []
        for index, text in enumerate(("عظم", "valgus", "153"), 1):
            buffer = io.BytesIO()
            Image.new("RGB", (16 + index, 12), (index * 30, 20, 90)).save(buffer, format="PNG")
            payload = buffer.getvalue()
            clip = f"clip_{index:04d}.png"
            self.payloads[clip] = payload
            manifest_rows.append({
                "id": index,
                "clip": clip,
                "text": text,
                "source": "synthetic-test-page",
                "sha256": hashlib.sha256(payload).hexdigest(),
            })
        self.manifest_rows = manifest_rows
        self.view_rows = [
            {
                **manifest_rows[0],
                "language": "ar",
                "script_class": "ar",
                "sample_type": "WORD",
                "split_key": "physical-page-1",
                "cleaning_flags": [],
                "exclude_from_training": False,
            },
            {
                **manifest_rows[1],
                "language": "en",
                "script_class": "en",
                "sample_type": "LATIN",
                "split_key": "physical-page-1",
                "cleaning_flags": ["overlapping_review"],
                "exclude_from_training": False,
            },
        ]
        self._write_manifest()
        self._write_view()
        self._write_archive()

    def tearDown(self):
        self.tmp.cleanup()

    def _write_jsonl(self, path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def _write_manifest(self):
        self._write_jsonl(self.root / "manifest.jsonl", self.manifest_rows)

    def _write_view(self):
        self._write_jsonl(self.root / "analysis-v2" / "train-clean.jsonl", self.view_rows)

    def _write_archive(self, *, omit=(), extra=()):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in self.payloads.items():
                if name not in omit:
                    archive.writestr(name, payload)
            for name, payload in extra:
                archive.writestr(name, payload)
        (self.root / "clips.zip.b64").write_text(
            base64.b64encode(buffer.getvalue()).decode("ascii"),
            encoding="ascii",
        )

    def test_validates_all_manifest_hashes_and_locked_subset(self):
        records, metadata = validate_locked_export(self.root)
        self.assertEqual(len(records), 2)
        self.assertEqual(metadata["manifest_rows"], 3)
        self.assertEqual(metadata["verified_image_hashes"], 3)
        self.assertEqual(metadata["training_rows"], 2)
        self.assertEqual(metadata["unique_training_pages"], 1)
        self.assertFalse(metadata["independent_golden_available"])
        self.assertEqual(records[0]["text"], "عظم")
        self.assertEqual(records[1]["sample_type"], "LATIN")

    def test_rejects_image_hash_mismatch(self):
        self.payloads["clip_0001.png"] = b"not-an-image"
        self._write_archive()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            validate_locked_export(self.root)

    def test_rejects_missing_zip_member(self):
        self._write_archive(omit=("clip_0003.png",))
        with self.assertRaisesRegex(ValueError, "ZIP members differ"):
            validate_locked_export(self.root)

    def test_rejects_unexpected_zip_member(self):
        self._write_archive(extra=(("../escape.png", b"bad"),))
        with self.assertRaisesRegex(ValueError, "unsafe member"):
            validate_locked_export(self.root)

    def test_rejects_training_view_text_tampering(self):
        self.view_rows[0]["text"] = "نص مختلف"
        self._write_view()
        with self.assertRaisesRegex(ValueError, "text differs"):
            validate_locked_export(self.root)

    def test_rejects_confirmed_duplicate_in_training_view(self):
        self.view_rows[0]["cleaning_flags"] = ["duplicate_confirmed"]
        self._write_view()
        with self.assertRaisesRegex(ValueError, "confirmed duplicate"):
            validate_locked_export(self.root)

    def test_rejects_duplicate_training_ids(self):
        self.view_rows.append(dict(self.view_rows[0]))
        self._write_view()
        with self.assertRaisesRegex(ValueError, "duplicate ids"):
            validate_locked_export(self.root)

    def test_existing_output_is_not_overwritten(self):
        out = Path(self.tmp.name) / "existing"
        out.mkdir()
        marker = out / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            build_hf_dataset(self.root, out)
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_builds_train_only_hf_dataset_when_dependency_is_available(self):
        try:
            from datasets import load_from_disk
        except ImportError:
            self.skipTest("datasets is installed in the dedicated CI workflow")
        out = Path(self.tmp.name) / "hf-dataset"
        result = build_hf_dataset(self.root, out)
        self.assertEqual(result["dataset_splits"], ["train"])
        self.assertEqual(result["training_rows"], 2)
        self.assertFalse(result["uploaded"])
        dataset = load_from_disk(str(out))
        self.assertEqual(set(dataset.keys()), {"train"})
        self.assertEqual(len(dataset["train"]), 2)
        self.assertEqual(dataset["train"][0]["text"], "عظم")
        metadata = json.loads((out / "locked_dataset_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["verified_image_hashes"], 3)
        self.assertFalse(metadata["independent_golden_available"])


if __name__ == "__main__":
    unittest.main()
