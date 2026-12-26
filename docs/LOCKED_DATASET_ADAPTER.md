# Locked manifest → local Hugging Face DatasetDict

Use this adapter for a locked JSONL + base64 ZIP dataset such as the private
`handwriting-notes` v422 export. It is separate from the SQLite exporter and
from the HITL-only exporter: it does not infer labels or create new page splits.

## Inputs

The source directory must contain:

- `manifest.jsonl` — complete clip manifest with unique IDs, filenames, text,
  source labels, and SHA-256 digests;
- `clips.zip.b64` — ZIP archive encoded as base64;
- `analysis-v2/train-clean.jsonl` — the approved locked training view;
- optionally `analysis-v2/train-clean-nopunct.jsonl` for a controlled
  punctuation-free comparison run.

## Run locally or in Colab

```bash
python locked_manifest_hf_adapter.py \
  --source-dir /content/handwriting-locked-2026-12-25-v422 \
  --out /content/handwriting-v422-hf
```

Optional comparison view:

```bash
python locked_manifest_hf_adapter.py \
  --source-dir /content/handwriting-locked-2026-12-25-v422 \
  --view train-clean-nopunct.jsonl \
  --out /content/handwriting-v422-hf-nopunct
```

The output path must not already exist. The adapter creates a DatasetDict with
only a `train` split. The current v422 source has one physical page, so the
training script's automatic 10% holdout is diagnostic only; it is not an
independent validation or test set.

## Integrity and privacy

Before creating output, the adapter:

1. checks manifest ID, filename, and digest uniqueness;
2. checks ZIP member names exactly match the complete manifest, rejecting
   missing, extra, duplicate, or unsafe paths;
3. recomputes SHA-256 for every archived image and verifies image decoding;
4. confirms every training-view row is an exact `id/clip/sha256/text` subset
   of the source manifest;
5. rejects confirmed duplicates, unlocked-retained rows, and rows marked
   excluded from training;
6. preserves text, language, sample type, script class, and clip ID.

It writes a metadata JSON containing source fingerprints and counts. It does
not upload data, call external services, or overwrite an existing output.
Keep the source images, generated DatasetDict, model weights, and checkpoints
in private local/Colab storage; do not commit them to this public toolkit.
