# Gemini word-box import (page 001)

External vision-model reading imported as red predicted boxes with draft text.

## Coordinate calibration (measured, 2026-12-21)
- Gemini returned 322 words, percent coordinates, y from 26.6% to 99.9%.
- The UI page context (`page_cropsdb_001.png`, original orientation) has a blank
  top margin: ink starts at 24.4% of height and runs to the bottom. That blank
  margin explains y starting at 26.6% — **no vertical offset correction**.
- Ink check (threshold <150): 292/322 boxes contain ink as-is on the original
  page, vs 182/322 on the upside-down `page-001-upright.png` copy. The
  "upright" file is in fact upside down; do not use it as coordinate reference.
- 30 no-ink boxes were right-edge words shifted right of the ink; each was
  x-snapped left onto ink (search -14%..+4%, maximize ink in line band),
  `snapDx` recorded per word in `gemini_import.json`. After snapping 322/322
  boxes contain ink.
- 5 words are `confident:false` and marked `(?)` in the draft text; they stay
  visually distinct for review.
- Drafts are never patterns: a word becomes training data only when the owner
  presses «حفظ وقفل والتالي».

## Files
- `gemini_raw.json` — Gemini words as supplied (private data).
- `gemini_import.json` — prepared import (fractions, ink counts, snap record).
- `prepare_import.py` — calibration + snap script.

Private texts/boxes belong in the private archive repo only; this README and
the script are the public-safe documentation.
