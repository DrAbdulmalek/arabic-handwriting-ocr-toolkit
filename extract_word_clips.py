#!/usr/bin/env python3
"""Extract word clips from handwritten scanned PDFs (Arabic + English).

Pipeline (no OpenCV needed; numpy + scipy + Pillow + pdftoppm):
  render page -> grayscale -> Otsu binarize -> connected components
  -> drop noise/ruled-line components -> group components into lines
     (vertical overlap) -> group into words (adaptive horizontal gap,
     dots/diacritics merged by x-overlap with their base word)
  -> emit padded word crops + JSONL manifest with coordinates/source.

Arabic words are internally connected, so a word is usually one large
component plus dot components above/below; English words are several
letter components. The gap threshold adapts to median component height.
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage


def otsu(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist / hist.sum(); omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256)); mu_t = mu[-1]
    denom = omega * (1 - omega); denom[denom == 0] = np.nan
    sigma2 = (mu_t * omega - mu) ** 2 / denom
    return int(np.nanargmax(sigma2)) if np.isfinite(sigma2).any() else 135


def components(binary):
    lab, n = ndimage.label(binary, structure=np.ones((3, 3)))
    objs = ndimage.find_objects(lab)
    comps = []
    for i, sl in enumerate(objs, 1):
        if sl is None: continue
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        area = int((lab[sl] == i).sum())
        comps.append(dict(x1=sl[1].start, y1=sl[0].start, x2=sl[1].stop,
                          y2=sl[0].stop, w=w, h=h, area=area))
    return comps


def filter_noise(comps, W, H):
    out = []
    for c in comps:
        if c["area"] < 8: continue                      # specks
        if c["w"] > 0.6 * W and c["h"] < 6: continue    # ruled lines
        if c["h"] > 0.5 * H and c["w"] < 6: continue    # margin lines
        if c["w"] > 0.95 * W or c["h"] > 0.95 * H: continue
        if c["h"] > max(0.09 * H, 150): continue                  # spiral/border/diagram frames
        if c["w"] > 0.5 * W and c["h"] > 0.05 * H: continue
        out.append(c)
    return out


def group_lines(comps, scale=1.0):
    """Cluster components into written lines by centre-y.

    v1 used a fixed first-centre and 0.6*median-height tolerance,
    splitting one line into several (106 lines on a ~25-line page) and
    cutting words vertically. The centre here is the running median of
    member centres, with tolerance ~32px at 200dpi, so dots, ascenders
    and descenders stay with their line without chaining into the next.
    """
    tol = 32 * scale
    lines = []
    for c in sorted(comps, key=lambda c: (c["y1"] + c["y2"]) / 2):
        cy = (c["y1"] + c["y2"]) / 2
        cand = [ln for ln in lines if abs(cy - ln["cy"]) <= tol]
        if cand:
            ln = min(cand, key=lambda ln: abs(cy - ln["cy"]))
            ln["items"].append(c)
            ln["cy"] = float(np.median([(i["y1"] + i["y2"]) / 2 for i in ln["items"]]))
            ln["y1"] = min(ln["y1"], c["y1"]); ln["y2"] = max(ln["y2"], c["y2"])
        else:
            lines.append(dict(cy=cy, y1=c["y1"], y2=c["y2"], items=[c]))
    return sorted(lines, key=lambda l: l["cy"])


def group_words(line, scale=1.0):
    """Merge neighbouring components; wide phrase boxes are split later."""
    items = sorted(line["items"], key=lambda c: c["x1"])
    gap_max = 14 * scale
    words = []
    for c in items:
        if words and c["x1"] - words[-1]["x2"] <= gap_max:
            w = words[-1]
            w["x2"] = max(w["x2"], c["x2"]); w["y1"] = min(w["y1"], c["y1"])
            w["y2"] = max(w["y2"], c["y2"]); w["n"] += 1
        else:
            words.append(dict(x1=c["x1"], y1=c["y1"], x2=c["x2"], y2=c["y2"], n=1))
    return [w for w in words if (w["x2"] - w["x1"]) >= 8 * scale
            and (w["y2"] - w["y1"]) >= 10 * scale]


def split_wide(word, binary, scale=1.0, depth=0):
    """Split phrase-sized boxes at vertical-projection valleys.

    Handwritten Arabic words often touch, so component grouping yields
    2-4 word phrases. A wide box is cut recursively at the emptiest
    column in its middle half; each part is trimmed to its ink bbox.
    Remaining imperfection is handled by the adjustable/lockable box
    in the mobile UI, whose saved coordinates feed back into tuning.
    """
    width = word["x2"] - word["x1"]; height = word["y2"] - word["y1"]
    if depth > 4 or width < 2.6 * height or width < 160 * scale:
        return [word]
    sub = binary[word["y1"]:word["y2"], word["x1"]:word["x2"]]
    proj = np.convolve(sub.sum(axis=0).astype(float), np.ones(5) / 5, mode="same")
    lo, hi = int(width * 0.25), int(width * 0.75)
    cut = lo + int(np.argmin(proj[lo:hi]))
    if proj[cut] > 0.20 * height:
        return [word]
    out = []
    for part in (dict(word, x2=word["x1"] + cut), dict(word, x1=word["x1"] + cut)):
        s = binary[part["y1"]:part["y2"], part["x1"]:part["x2"]]
        ys, xs = np.where(s)
        if len(xs) < 20:
            continue
        out.append(dict(x1=int(part["x1"] + xs.min()), x2=int(part["x1"] + xs.max() + 1),
                        y1=int(part["y1"] + ys.min()), y2=int(part["y1"] + ys.max() + 1),
                        n=word.get("n", 1)))
    if len(out) < 2:
        return [word]
    return sum((split_wide(p, binary, scale, depth + 1) for p in out), [])


def extract_page(img, dpi=200):
    scale = dpi / 200.0
    gray = np.asarray(img.convert("L"))
    H, W = gray.shape
    t = otsu(gray)
    # 150 keeps light pen strokes the old 135 cap dropped, while still
    # excluding the pale diary grid (ink fraction jumps only near 190)
    binary = gray < (150 if t < 50 else min(t, 150))
    binary[:3, :] = binary[-3:, :] = False; binary[:, :3] = binary[:, -3:] = False
    kw = max(3, int(round(11 * scale)) | 1)
    closed = ndimage.binary_dilation(binary, structure=np.ones((5, kw)))
    closed = ndimage.binary_erosion(closed, structure=np.ones((3, 5)))
    comps = filter_noise(components(closed), W, H)
    words = []
    for li, line in enumerate(group_lines(comps, scale)):
        for w in group_words(line, scale):
            for part in split_wide(w, binary, scale):
                part["line"] = li; words.append(part)
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--out", default="clips_out")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--max-pages", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); (out / "clips").mkdir(parents=True, exist_ok=True)
    manifest = []
    for pdf in a.pdfs:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["pdftoppm", "-png", "-r", str(a.dpi), pdf, f"{td}/p"],
                           check=True, capture_output=True)
            pages = sorted(Path(td).glob("p-*.png"))
            if a.max_pages: pages = pages[:a.max_pages]
            for pi, page in enumerate(pages, 1):
                img = Image.open(page)
                words = extract_page(img, dpi=a.dpi)
                stem = Path(pdf).stem.replace(" ", "_")
                for wi, w in enumerate(words):
                    wh = max(1, w["y2"] - w["y1"]); ww = max(1, w["x2"] - w["x1"])
                    scale = a.dpi / 200.0
                    # Measured on 144 owner patterns (2026-12-20, v3):
                    # two initial-box generations are mixed. Old boxes
                    # were too small (final/initial h 1.30, w 1.08);
                    # the padded missed-recall boxes were too large
                    # (h 0.82, w 0.78; owner trimmed left 11% and
                    # right 13% of padded width, bottom 13% of padded
                    # height, top ~0). So v2 padding overshot: reduce
                    # x pad 10%->3%, bottom 15%->5%, keep top generous
                    # for dots/ascenders at 22% (old gen needed +20%).
                    pad_x = int(max(4 * scale, 0.03 * ww))
                    pad_top = int(max(8 * scale, 0.22 * wh))
                    pad_bottom = int(max(4 * scale, 0.05 * wh))
                    ctx_x = int(max(70 * scale, 1.2 * wh)); ctx_y = int(max(50 * scale, 0.9 * wh))
                    box = (max(0, w["x1"]-ctx_x), max(0, w["y1"]-ctx_y),
                           min(img.width, w["x2"]+ctx_x), min(img.height, w["y2"]+ctx_y))
                    name = f"{stem}_p{pi:03d}_l{w['line']:02d}_w{wi:03d}.png"
                    img.crop(box).save(out / "clips" / name)
                    manifest.append(dict(file=name, source_pdf=Path(pdf).name,
                        page=pi, line=w["line"], bbox=[w["x1"], w["y1"], w["x2"], w["y2"]],
                        context_bbox=list(box),
                        initial_box_rel=[w["x1"]-pad_x-box[0], w["y1"]-pad_top-box[1],
                                         w["x2"]+pad_x-box[0], w["y2"]+pad_bottom-box[1]],
                        components=w["n"], dpi=a.dpi, text="", language=""))
                print(f"{Path(pdf).name} p{pi}: {len(words)} words")
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest: f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"TOTAL {len(manifest)} clips -> {out}")


if __name__ == "__main__":
    main()
