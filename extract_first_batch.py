#!/usr/bin/env python3
"""Extract first 50 uncorrected clips from crops.db into batch/ for the mobile UI.
Run on Manjaro where crops.db exists, or after placing crops.db beside this script.
No patient names are read or exported."""
import sqlite3, os, json, sys
db = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "crops.db")
out = os.path.join(os.path.dirname(__file__), "batch"); os.makedirs(out, exist_ok=True)
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True); con.row_factory = sqlite3.Row
tables = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
print("tables:", tables)
for t in tables:
    print(t, [r[1] + ":" + r[2] for r in con.execute(f"pragma table_info({t})")])
# Heuristic: find table with a BLOB column (image) and pick 50 rows.
for t in tables:
    cols = con.execute(f"pragma table_info({t})").fetchall()
    blob = [c[1] for c in cols if "BLOB" in (c[2] or "").upper()]
    if not blob: continue
    rows = con.execute(f"select * from {t} limit 50").fetchall()
    meta = []
    for i, r in enumerate(rows):
        data = r[blob[0]]
        if not data: continue
        ext = "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
        fn = f"clip_{i:03d}.{ext}"
        open(os.path.join(out, fn), "wb").write(data)
        meta.append({"file": fn, "row": {k: r[k] for k in r.keys() if k != blob[0] and not isinstance(r[k], bytes)}})
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print(f"wrote {len(meta)} clips to {out}")
    break
