import numpy as np
from PIL import Image, ImageDraw
import extract_word_clips as e

def test_synthetic_words():
    img = Image.new("L", (800, 300), 255)
    d = ImageDraw.Draw(img)
    for x in (60, 260, 460):  # three synthetic "words": joined strokes
        d.line([(x, 120), (x+90, 120)], fill=0, width=6)
        d.line([(x+20, 90), (x+20, 150)], fill=0, width=6)
        d.ellipse([x+45, 70, x+55, 80], fill=0)  # dot above
    words = e.extract_page(img)
    assert 2 <= len(words) <= 6
    assert all(w["x2"] > w["x1"] and w["y2"] > w["y1"] for w in words)

def test_blank_page():
    assert e.extract_page(Image.new("L", (400, 400), 255)) == []
