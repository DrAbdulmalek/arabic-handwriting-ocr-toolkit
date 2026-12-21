# Gemini box alignment: ink snapping, per-line affine, fusion

Measured 2026-12-22 on page 1 of the owner's handwriting (private page and
texts stay private; only numbers and code are here).

## Why Gemini's text is strong but its boxes drift

Gemini is a multimodal vision-language model: a vision encoder turns the page
image into visual tokens, and a language model generates the reading token by
token, attending to the image. It was trained on vast image/text pairs, so it
recognises handwriting the way a reader does — by shape, context and language
prior together. That is why the transcription is near-perfect.

Coordinates are different: the model has no native word detector. When asked
for boxes it *generates* numbers that describe where it believes each word is,
in the same token stream as the text. Those numbers are approximate,
quantised, and can drift systematically across a line (our first import was
shifted by one whole word, median dx -7.34% of page width; after anchor
calibration the median shift fell to -0.01%).

What can be inferred / reused practically:

- Anchor calibration: give it ~30 owner-locked boxes as reference examples.
- Strict JSON schema, x = left edge, percent coordinates, uncertain flags.
- A validation gate: median dx/dy against locked anchors, quarantine > 2%.
- Local geometric correction after import (this document).
- What cannot be reused: its weights or internal algorithm. We can only use
  its output (text + approximate boxes) and fix geometry locally.

## Methods implemented (`align_gemini_boxes.py`)

1. **Ink snapping (projection profiles)** — choose the ink column-run that
   overlaps the Gemini box (neighbour words separated by a blank gap are
   excluded), then the ink row-run with dots/hamzas merged across small gaps.
2. **Per-line affine calibration** — for each text line, fit `x' = a*x + b`
   (and y, and both edges) from the owner's locked anchor boxes in that line
   (global fit when a line has < 3 anchors), with safety clamps on
   width/height ratio and centre shift so few-anchor lines cannot produce
   degenerate boxes.
3. **Fusion** — weighted-edge merge of the Gemini box with the classical v3
   extractor box (`extract_word_clips.py`), optionally ink-snapped after.

## Measured results (leave-one-out, n=117)

Evaluation set: clips whose initial box came from Gemini and whose final box
the owner locked on page 1. IoU of each method vs the owner's final box.

| method | median IoU | mean IoU | IoU>=0.75 | IoU>=0.5 |
|---|---:|---:|---:|---:|
| Gemini raw | 0.340 | 0.342 | 3/117 | 20/117 |
| ink snapping | 0.426 | 0.410 | 3/117 | 38/117 |
| **per-line affine (clamped)** | **0.591** | **0.552** | **16/117** | **77/117** |
| affine + ink | 0.490 | 0.478 | 7/117 | 58/117 |
| classical v3 alone | 0.256 | 0.299 | 2/117 | 18/117 |
| fusion Gemini+classic | 0.317 | 0.361 | 5/117 | 34/117 |
| fusion + ink | 0.308 | 0.345 | 4/117 | 27/117 |
| affine + fusion + ink | 0.369 | 0.369 | 2/117 | 27/117 |

Findings:

- Gemini's drift is mostly **systematic per line**, so per-line affine from
  locked anchors is the single biggest win (median IoU 0.34 -> 0.59;
  boxes reaching IoU>=0.5: 20 -> 77 of 117).
- Ink snapping alone helps (0.34 -> 0.43) but **hurts after affine**
  (0.59 -> 0.49): owner boxes are deliberately wider/taller than the ink
  extent (median owner/Gemini width ratio 1.09, height ratio 1.14), and
  touching neighbour words pull ink runs sideways.
- Classical v3 boxes alone are weak on this page (0.256); fusion does not
  beat affine. Keep fusion only as a fallback where no anchors exist.

## Applied to the live UI (2026-12-22)

Only 20 Gemini boxes were still pending on page 1 (the owner had corrected
the rest; 363 locked). Per-line affine was applied to the 14 that changed;
6 were already identical to their line fit and were left untouched.
Corrected/locked boxes were never modified. Remaining manual work on this
page: review those 20 pending boxes (now pre-aligned), then save-and-lock.
