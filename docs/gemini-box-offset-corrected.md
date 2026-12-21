# Gemini box offset correction (page 001, corrected import)

External vision-model reading imported as red predicted boxes with draft text.
Drafts are never patterns until the owner presses «حفظ وقفل والتالي».

## Offset measured against owner locked boxes
- First Gemini output: boxes lagged by about one word. Against 105 matched
  owner locked boxes: median dx -7.34% of page width, median dy -0.30%,
  median IoU 0.000.
- Corrected output (calibrated with 30 owner locked-box examples in the
  prompt): 322 words, 4 uncertain. Against 106 matched locked boxes:
  median dx -0.01%, median dy +0.01%, mean |dx| 1.34%, median IoU 0.657.
- Lesson: give the vision model owner locked boxes as coordinate anchors and
  state explicitly that x is the left edge measured from page left, even for
  Arabic RTL reading order.

## Replacement rule
Old uncorrected Gemini boxes/drafts are deleted/replaced; corrected and
locked boxes and missed-recall boxes are never touched by the replacement.
Private texts/boxes stay in the private archive repo only.
