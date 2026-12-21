import json, os
from PIL import Image
import numpy as np
base=os.path.expanduser('~/workspace/handwriting-clips/gemini-page001/')
words=json.load(open(base+'gemini_raw.json'))['words']
# UI page context is the original-orientation page (ink 24.4%-100%); Gemini y starts 26.6%
# because the top margin is blank. Verified: 292/322 boxes contain ink on page-001.png
# vs 182/322 on the upside-down page-001-upright.png. No offset correction applied.
p=os.path.expanduser('~/workspace/handwriting-clips/private-crops/page-001.png')
im=np.array(Image.open(p).convert('L')); ink=im<150; H,W=ink.shape
out=[]
for i,w in enumerate(words):
    x1=int(w['x']/100*W); x2=int((w['x']+w['w'])/100*W)
    y1=int(w['y']/100*H); y2=int((w['y']+w['h'])/100*H)
    n=int(ink[max(0,y1):min(H,y2),max(0,x1):min(W,x2)].sum())
    out.append({"index":i,"text":w['text'],"lang":w['lang'],"confident":w['confident'],
      "boxRel":{"x":w['x']/100,"y":w['y']/100,"w":w['w']/100,"h":w['h']/100},
      "inkPixels":n,"hasInk":n>50})
json.dump({"anchorClipId":102,"contextImage":"page_cropsdb_001.png",
  "coordinateNote":"Gemini percent coords match UI page as-is; top 24.4% is blank margin. No offset.",
  "words":out},open(base+'gemini_import.json','w'),ensure_ascii=False,indent=1)
print(len(out),'with ink',sum(1 for o in out if o['hasInk']),'uncertain',sum(1 for o in out if not o['confident']))
print('no-ink:',[(o['index'],o['text'],o['boxRel']['y']) for o in out if not o['hasInk']])
# --- x-snap for no-ink boxes: search horizontal shift maximizing ink in the line band
for o in out:
    if o['hasInk']: continue
    b=o['boxRel']; best=(o['inkPixels'],0.0)
    for dx100 in range(-1400,401,25):
        dx=dx100/10000
        x1=int((b['x']+dx)*W); x2=int((b['x']+dx+b['w'])*W)
        y1=int(b['y']*H); y2=int((b['y']+b['h'])*H)
        if x1<0 or x2>W: continue
        n=int(ink[y1:y2,x1:x2].sum())
        if n>best[0]: best=(n,dx)
    o['snapDx']=best[1]; o['inkAfterSnap']=best[0]
    if best[0]>50:
        o['boxRelOriginal']=dict(b); b['x']=round(b['x']+best[1],5); o['hasInk']=True; o['xSnapped']=True
json.dump({"anchorClipId":102,"contextImage":"page_cropsdb_001.png",
  "coordinateNote":"Gemini percent coords match UI page as-is; top 24.4% blank margin, no y offset. No-ink right-edge boxes x-snapped left onto ink (snapDx recorded).",
  "words":out},open(base+'gemini_import.json','w'),ensure_ascii=False,indent=1)
print('after snap with ink',sum(1 for o in out if o['hasInk']),'snapped',sum(1 for o in out if o.get('xSnapped')))
print('still no ink',[(o['index'],o['text']) for o in out if not o['hasInk']])
