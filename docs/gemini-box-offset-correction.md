# External vision-model word-box offset correction

Finding (2026-12-21, owner review): an external vision model read the
handwriting page text correctly, but its word boxes were shifted by one
word: each box sat over the previous word in Arabic reading order
(to the right), not over its own word.

Measured against the owner's locked boxes on the same page
(104 matched words): median horizontal offset -7.3% of page width
(the correct box is about one word-width to the left of the model's),
vertical offset near zero.

## Correction prompt pattern

Send the model the same page image with a prompt that:
1. States the one-word shift explicitly, with the measured median offset.
2. Defines coordinates unambiguously: `x` = left edge, `y` = top edge,
   `w`/`h` = size, all as percent of page width/height (0-100);
   Arabic reading order is right-to-left but `x` is always measured
   from the left of the page.
3. Gives reference examples from the owner's own corrected/locked boxes
   on that page (text + lang + x/y/w/h) for calibration.
   These examples are private data: keep the filled prompt in the
   private archive, never in a public repo.
4. Asks for a full re-read, JSON only:
   `{"page_text": "...", "words": [{"text","lang","x","y","w","h","confident"}]}`,
   with `(?)` on unsure words and a self-check that first/last word
   boxes of each line sit over their own words.

## Import rule

Corrected model output is imported as red predicted boxes with draft
text only. A word becomes training data only when the owner presses
save-and-lock; corrected/locked boxes are never overwritten.
