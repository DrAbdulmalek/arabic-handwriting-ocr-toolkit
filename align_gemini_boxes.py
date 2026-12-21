#!/usr/bin/env python3
"""Align Gemini word boxes to handwriting ink + per-line affine calibration.

Gemini (vision-language model) reads the text almost perfectly but its
coordinates are approximate: it generates text, it does not run a native
word detector. So we keep Gemini's text/order and fix geometry locally:

1. ink snapping   - redraw the box on the actual ink components of the word
                    (core components intersecting the Gemini box, grown to
                    dots/hamzas above/below and to letter parts separated
                    by small gaps; neighbour words are protected by a gap
                    threshold and by the line band).
2. line affine    - per text line, fit x' = a*x + b (and y) from the owner's
                    locked anchor boxes in that line, apply to pending boxes.
3. fusion         - merge Gemini box with the classical v3 extractor box
                    (weighted edges / union), then ink-snap.

Evaluation is against the owner's locked boxes on page 1 for clips whose
initial box came from Gemini (leave-one-out for the affine anchors).
"""
import json, statistics, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
from extract_word_clips import extract_page, components, filter_noise, otsu

import os
PAGE = Path(os.environ.get("HW_PAGE", "page-001.png"))
CLIPS_JSON = Path(os.environ.get("HW_CLIPS_JSON", "clips.json"))


def load_page():
    img = Image.open(PAGE)
    gray = np.asarray(img.convert("L"))
    t = otsu(gray)
    binary = gray < (150 if t < 50 else min(t, 150))
    binary[:3, :] = binary[-3:, :] = False
    binary[:, :3] = binary[:, -3:] = False
    comps = [c for c in components(binary) if c["area"] >= 6
             and not (c["w"] > 0.6 * img.width and c["h"] < 6)]
    return img, binary, comps


def to_px(b, W, H):
    return [b["x"] * W, b["y"] * H, (b["x"] + b["w"]) * W, (b["y"] + b["h"]) * H]


def to_rel(px, W, H):
    x1, y1, x2, y2 = px
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(W), x2), min(float(H), y2)
    return {"x": x1 / W, "y": y1 / H, "w": (x2 - x1) / W, "h": (y2 - y1) / H}


def iou(a, b):
    ix = max(0.0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
    iy = max(0.0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
    inter = ix * iy
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def ink_snap(box, comps, W, H, pad_x=0.03, pad_top=0.10, pad_bot=0.05):
    """Redraw box on ink: core = components intersecting the box (slightly
    dilated); grow to dots (x-overlap, within line band) and to letter parts
    across small horizontal gaps. Returns (rel_box, n_components)."""
    x1, y1, x2, y2 = to_px(box, W, H)
    bw, bh = x2 - x1, y2 - y1
    # core: intersect box expanded a little (Gemini box may clip ascenders)
    ex1, ex2 = x1 - 0.08 * bw, x2 + 0.08 * bw
    ey1, ey2 = y1 - 0.25 * bh, y2 + 0.15 * bh
    core = [c for c in comps if c["x2"] > ex1 and c["x1"] < ex2
            and c["y2"] > ey1 and c["y1"] < ey2
            and c["h"] < 2.2 * bh]  # drop tall neighbour-line strokes
    if not core:
        return box, 0
    # keep components whose centre is not far outside horizontally
    core = [c for c in core if x1 - 0.35 * bw < (c["x1"] + c["x2"]) / 2 < x2 + 0.35 * bw]
    if not core:
        return box, 0
    sel = list(core)
    def bbox(cs):
        return [min(c["x1"] for c in cs), min(c["y1"] for c in cs),
                max(c["x2"] for c in cs), max(c["y2"] for c in cs)]
    # grow: dots/hamzas (x-overlap with current bbox, y within line band)
    # and letter parts across small gaps (gap < 0.16*bh, vertical overlap)
    for _ in range(4):
        bx1, by1, bx2, by2 = bbox(sel)
        added = False
        for c in comps:
            if c in sel:
                continue
            cx_overlap = c["x2"] > bx1 - 0.05 * bw and c["x1"] < bx2 + 0.05 * bw
            in_band = c["y2"] > y1 - 0.9 * bh and c["y1"] < y2 + 0.6 * bh
            small = c["area"] < 0.25 * bw * bh and c["h"] < 0.8 * bh
            gap = max(c["x1"] - bx2, bx1 - c["x2"])
            v_overlap = c["y2"] > by1 and c["y1"] < by2
            if cx_overlap and in_band and small:
                sel.append(c); added = True
            elif 0 <= gap < 0.16 * bh and v_overlap and c["h"] < 1.6 * bh \
                    and (c["x2"] - c["x1"]) < 0.9 * bw:
                sel.append(c); added = True
        if not added:
            break
    bx1, by1, bx2, by2 = bbox(sel)
    # sanity: do not explode beyond 1.8x Gemini width / 2x height
    if bx2 - bx1 > 1.8 * bw or by2 - by1 > 2.0 * bh:
        return box, 0
    w_, h_ = bx2 - bx1, by2 - by1
    px = [bx1 - pad_x * w_, by1 - pad_top * h_, bx2 + pad_x * w_, by2 + pad_bot * h_]
    return to_rel(px, W, H), len(sel)


def line_key(box):
    return round((box["y"] + box["h"] / 2) / 0.016)  # ~line pitch 1.6% of height


def fit_affine(pairs):
    """pairs: [(src, dst)] -> (a, b) least squares, robust-ish (median fallback)."""
    if len(pairs) < 3:
        ds = [d - s for s, d in pairs]
        return 1.0, (statistics.median(ds) if ds else 0.0)
    s = np.array([p[0] for p in pairs]); d = np.array([p[1] for p in pairs])
    a, b = np.polyfit(s, d, 1)
    if not (0.7 < a < 1.4):
        return 1.0, float(np.median(d - s))
    return float(a), float(b)


def affine_apply(box, anchors):
    """anchors: [(gemini_box, owner_box)] from same line (or global)."""
    fx1 = fit_affine([(g["x"], o["x"]) for g, o in anchors])
    fx2 = fit_affine([(g["x"] + g["w"], o["x"] + o["w"]) for g, o in anchors])
    fy1 = fit_affine([(g["y"], o["y"]) for g, o in anchors])
    fy2 = fit_affine([(g["y"] + g["h"], o["y"] + o["h"]) for g, o in anchors])
    x1 = fx1[0] * box["x"] + fx1[1]
    x2 = fx2[0] * (box["x"] + box["w"]) + fx2[1]
    y1 = fy1[0] * box["y"] + fy1[1]
    y2 = fy2[0] * (box["y"] + box["h"]) + fy2[1]
    if x2 <= x1 or y2 <= y1:
        return box
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


def clamp_affine(g, aff):
    """Safety clamps: width/height ratio and centre shift vs Gemini box,
    so a line fit with few anchors cannot produce degenerate boxes."""
    w = max(.55 * g["w"], min(1.8 * g["w"], aff["w"]))
    h = max(.65 * g["h"], min(1.9 * g["h"], aff["h"]))
    cx = max(g["x"] + g["w"] / 2 - .04, min(g["x"] + g["w"] / 2 + .04, aff["x"] + aff["w"] / 2))
    cy = max(g["y"] + g["h"] / 2 - .012, min(g["y"] + g["h"] / 2 + .012, aff["y"] + aff["h"] / 2))
    return {"x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h}


def _runs(profile, merge_gap):
    idx = np.where(profile > 0)[0]
    if len(idx) == 0:
        return []
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap:
            out.append((start, prev + 1)); start = i
        prev = i
    out.append((start, prev + 1))
    return out


def proj_snap(box, binary, W, H, xmerge=0.22, ymerge=0.45):
    """Ink snapping by projection profiles: choose the ink column-run that
    overlaps the Gemini box (neighbour words separated by a blank gap are
    excluded), then the ink row-run (dots merged across small gaps)."""
    x1, y1, x2, y2 = to_px(box, W, H)
    bw, bh = x2 - x1, y2 - y1
    rx1, rx2 = int(max(0, x1 - .6 * bw)), int(min(W, x2 + .6 * bw))
    by1, by2 = int(max(0, y1 - .35 * bh)), int(min(H, y2 + .25 * bh))
    col = binary[by1:by2, rx1:rx2].sum(axis=0)
    cr = _runs(col, max(4, int(xmerge * bh)))
    if not cr:
        return box
    def score_x(r):
        a, b = rx1 + r[0], rx1 + r[1]
        return max(0, min(b, x2) - max(a, x1)) + (0.3 * bw if a <= (x1 + x2) / 2 <= b else 0)
    r = max(cr, key=score_x); nx1, nx2 = rx1 + r[0], rx1 + r[1]
    if nx2 - nx1 > 1.9 * bw or nx2 - nx1 < 0.25 * bw:
        nx1, nx2 = x1, x2
    ry1, ry2 = int(max(0, y1 - .8 * bh)), int(min(H, y2 + .6 * bh))
    row = binary[ry1:ry2, int(nx1):int(nx2)].sum(axis=1)
    rr = _runs(row, max(4, int(ymerge * bh)))
    if not rr:
        return box
    def score_y(r):
        a, b = ry1 + r[0], ry1 + r[1]
        return max(0, min(b, y2) - max(a, y1)) + (0.3 * bh if a <= (y1 + y2) / 2 <= b else 0)
    r = max(rr, key=score_y); ny1, ny2 = ry1 + r[0], ry1 + r[1]
    if ny2 - ny1 > 2.0 * bh or ny2 - ny1 < 0.3 * bh:
        ny1, ny2 = y1, y2
    w_, h_ = nx2 - nx1, ny2 - ny1
    return to_rel([nx1 - .03 * w_, ny1 - .08 * h_, nx2 + .03 * w_, ny2 + .04 * h_], W, H)


def classic_boxes(img):
    words = extract_page(img, dpi=300)
    out = []
    for w in words:
        ww, wh = w["x2"] - w["x1"], w["y2"] - w["y1"]
        pad_x, pad_top, pad_bot = 0.03 * ww, 0.22 * wh, 0.05 * wh
        out.append(to_rel([w["x1"] - pad_x, w["y1"] - pad_top,
                           w["x2"] + pad_x, w["y2"] + pad_bot],
                          img.width, img.height))
    return out


def fuse(gem, classic, wg=0.4):
    """Weighted-edge fusion of Gemini and best-matching classic box."""
    if not classic:
        return gem, None
    cand = max(classic, key=lambda c: iou(gem, c))
    if iou(gem, cand) < 0.15:
        return gem, None
    wc = 1 - wg
    x1 = wg * gem["x"] + wc * cand["x"]
    y1 = wg * gem["y"] + wc * cand["y"]
    x2 = wg * (gem["x"] + gem["w"]) + wc * (cand["x"] + cand["w"])
    y2 = wg * (gem["y"] + gem["h"]) + wc * (cand["y"] + cand["h"])
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}, cand


def main():
    img, binary, comps = load_page()
    W, H = img.width, img.height
    clips = json.loads(CLIPS_JSON.read_text())["data"]["clips"]
    p1 = [c for c in clips if c["contextFilename"] == "page_cropsdb_001.png"]
    eval_set = [c for c in p1 if c["status"] == "done" and c["boxLocked"]
                and "Gemini" in c["source"] and c["initialBoxRel"] and c["boxRel"]]
    pending = [c for c in p1 if c["status"] == "pending" and not c["boxLocked"]]
    classic = classic_boxes(img)
    print(f"page {W}x{H} ink comps={len(comps)} classic boxes={len(classic)}")
    print(f"eval (Gemini-initial, owner-locked)={len(eval_set)} pending={len(pending)}")

    anchors_all = [(c["initialBoxRel"], c["boxRel"]) for c in eval_set]
    methods = ["gemini", "ink", "affine_line", "affine+ink", "classic",
               "fuse", "fuse+ink", "affine+fuse+ink"]
    scores = {m: [] for m in methods}
    for c in eval_set:
        g, gt = c["initialBoxRel"], c["boxRel"]
        others = [(a, b) for (a, b), cc in zip(anchors_all, eval_set) if cc is not c]
        line_anchors = [(a, b) for a, b in others if line_key(a) == line_key(g)]
        anchors = line_anchors if len(line_anchors) >= 3 else others
        aff = clamp_affine(g, affine_apply(g, anchors))
        fused, cand = fuse(g, classic)
        aff_fused, _ = fuse(aff, classic)
        cand_box = cand if cand else g
        results = {
            "gemini": g,
            "ink": proj_snap(g, binary, W, H),
            "affine_line": aff,
            "affine+ink": proj_snap(aff, binary, W, H),
            "classic": cand_box,
            "fuse": fused,
            "fuse+ink": proj_snap(fused, binary, W, H),
            "affine+fuse+ink": proj_snap(aff_fused, binary, W, H),
        }
        for m in methods:
            scores[m].append(iou(results[m], gt))
    print(f"\n{'method':<18} {'medianIoU':>9} {'meanIoU':>8} {'IoU>=0.75':>9} {'IoU>=0.5':>8}")
    for m in methods:
        s = scores[m]
        print(f"{m:<18} {statistics.median(s):9.3f} {statistics.mean(s):8.3f} "
              f"{sum(v>=0.75 for v in s):4d}/{len(s)} {sum(v>=0.5 for v in s):4d}/{len(s)}")
    best = max(methods[1:], key=lambda m: statistics.median(scores[m]))
    print("BEST:", best)

    # Apply best pipeline to pending red boxes (anchors = all locked Gemini)
    out = []
    for c in pending:
        g = c["boxRel"]
        line_anchors = [(a, b) for a, b in anchors_all if line_key(a) == line_key(g)]
        anchors = line_anchors if len(line_anchors) >= 3 else anchors_all
        aff = clamp_affine(g, affine_apply(g, anchors))
        fused, cand = fuse(g, classic)
        aff_fused, _ = fuse(aff, classic)
        cand_box = cand if cand else g
        results = {
            "ink": proj_snap(g, binary, W, H),
            "affine_line": aff,
            "affine+ink": proj_snap(aff, binary, W, H),
            "classic": cand_box,
            "fuse": fused,
            "fuse+ink": proj_snap(fused, binary, W, H),
            "affine+fuse+ink": proj_snap(aff_fused, binary, W, H),
        }
        new = results[best]
        moved = max(abs(new[k] - g[k]) for k in "xywh")
        out.append({"id": c["id"], "text": c["geminiText"], "old": g,
                    "new": new, "moved": moved,
                    "method": best, "line_anchors": len(line_anchors)})
    Path(os.environ.get("HW_OUT", "aligned_pending.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    changed = [o for o in out if o["moved"] > 0.001]
    print(f"\npending={len(out)} changed(>0.1%)={len(changed)}")
    for o in out:
        print(o["id"], o["text"], "old", {k: round(v, 4) for k, v in o["old"].items()},
              "new", {k: round(v, 4) for k, v in o["new"].items()},
              "anchors", o["line_anchors"])


if __name__ == "__main__":
    main()
