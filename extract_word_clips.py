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


def group_lines(comps):
    heights = [c["h"] for c in comps if 8 < c["h"] < 200]
    med_h = float(np.median(heights)) if heights else 30.0
    lines = []
    for c in sorted(comps, key=lambda c: (c["y1"] + c["y2"]) / 2):
        cy = (c["y1"] + c["y2"]) / 2
        best = None
        for ln in lines:
            if abs(cy - ln["cy"]) <= 0.6 * med_h:
                best = ln; break
        if best is None:
            lines.append(dict(cy=cy, y1=c["y1"], y2=c["y2"], items=[c]))
        else:
            best["items"].append(c)
            best["y1"] = min(best["y1"], c["y1"]); best["y2"] = max(best["y2"], c["y2"])
    return sorted(lines, key=lambda l: l["cy"])


def group_words(line):
    items = sorted(line["items"], key=lambda c: c["x1"])
    heights = [c["h"] for c in items if c["h"] > 8]
    med_h = float(np.median(heights)) if heights else 20.0
    gap_max = max(10.0, 0.65 * med_h)   # intra-word letter gap (EN) / dot offset
    words = []
    for c in items:
        if words and c["x1"] - words[-1]["x2"] <= gap_max:
            w = words[-1]
            w["x2"] = max(w["x2"], c["x2"]); w["y1"] = min(w["y1"], c["y1"])
            w["y2"] = max(w["y2"], c["y2"]); w["n"] += 1
        else:
            words.append(dict(x1=c["x1"], y1=c["y1"], x2=c["x2"], y2=c["y2"], n=1))
    # drop tiny fragments (stray dots far from any word already filtered by area)
    return [w for w in words if (w["x2"] - w["x1"]) >= 6 and (w["y2"] - w["y1"]) >= 8]


def extract_page(img, pad=8):
    gray = np.asarray(img.convert("L"))
    H, W = gray.shape
    # grid/ruled lines are light gray, ink is dark: cap Otsu so grid drops out
    t = otsu(gray)
    binary = gray < (135 if t < 50 else min(t, 135))
    # remove page border frame if present
    binary[:3, :] = binary[-3:, :] = False; binary[:, :3] = binary[:, -3:] = False
    # horizontal closing joins letters/dots of one word before component split
    closed = ndimage.binary_dilation(binary, structure=np.ones((5, 15)))
    closed = ndimage.binary_erosion(closed, structure=np.ones((3, 5)))
    comps = filter_noise(components(closed), W, H)
    words = []
    for li, line in enumerate(group_lines(comps)):
        for w in group_words(line):
            w["line"] = li; words.append(w)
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
                words = extract_page(img)
                stem = Path(pdf).stem.replace(" ", "_")
                for wi, w in enumerate(words):
                    pad = 8
                    box = (max(0, w["x1"]-pad), max(0, w["y1"]-pad),
                           min(img.width, w["x2"]+pad), min(img.height, w["y2"]+pad))
                    name = f"{stem}_p{pi:03d}_l{w['line']:02d}_w{wi:03d}.png"
                    img.crop(box).save(out / "clips" / name)
                    manifest.append(dict(file=name, source_pdf=Path(pdf).name,
                        page=pi, line=w["line"], bbox=[w["x1"], w["y1"], w["x2"], w["y2"]],
                        components=w["n"], dpi=a.dpi, text="", language=""))
                print(f"{Path(pdf).name} p{pi}: {len(words)} words")
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest: f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"TOTAL {len(manifest)} clips -> {out}")


if __name__ == "__main__":
    main()
