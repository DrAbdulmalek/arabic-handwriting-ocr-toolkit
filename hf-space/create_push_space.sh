#!/usr/bin/env bash
# create_push_space.sh — إنشاء Space جديد ورفع ملفاته
# الاستخدام: HF_TOKEN=hf_xxx ./create_push_space.sh
# التوكن من البيئة حصرًا — لا يُكتب في أي ملف ولا يُطبع. ألغِ التوكن فور انتهاء الرفع.
set -euo pipefail
SPACE_ID="${SPACE_ID:-DrAbdulmalek/arabic-handwriting-ocr-toolkit}"
DIR="$(cd "$(dirname "$0")" && pwd)"
: "${HF_TOKEN:?❌ HF_TOKEN غير موجود في البيئة}"

echo "=== 1) فحص الملفات قبل الرفع ==="
python3 - "$DIR" <<'PY'
import py_compile, shutil, sys, pathlib
d = pathlib.Path(sys.argv[1])
for f in ("app.py", "toolkit_core.py", "make_sample.py"):
    py_compile.compile(str(d / f), cfile=str(pathlib.Path(f + ".pyc")), doraise=True)
    pathlib.Path(f + ".pyc").unlink()
    print("  ✓", f)
shutil.rmtree(d / "__pycache__", ignore_errors=True)  # لا ترفع .pyc
for f in ("Dockerfile", "requirements.txt", "README.md"):
    p = d / f
    assert p.is_file() and p.stat().st_size > 100, f"ملف مفقود أو فارغ: {f}"
    print("  ✓", f)
print("الملفات جاهزة")
PY

echo "=== 2) الإنشاء والرفع عبر huggingface_hub ==="
HF_TOKEN="$HF_TOKEN" python3 - "$DIR" "$SPACE_ID" <<'PY'
import os, sys
from huggingface_hub import HfApi
d, space_id = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
url = api.create_repo(repo_id=space_id, repo_type="space", space_sdk="docker",
                      private=False, exist_ok=True)
print("repo:", url)
api.upload_folder(folder_path=d, repo_id=space_id, repo_type="space",
                  commit_message="HITL demo: page->crops->corrections->export (synthetic sample, metadata-only private tab)")
info = api.space_info(space_id)
print("sdk:", info.sdk, "| private:", info.private)
PY

echo "=== 3) المتابعة ==="
echo "البناء يستغرق عادة 3-6 دقائق: https://huggingface.co/spaces/$SPACE_ID"
echo "⚠ ألغِ التوكن الآن: https://huggingface.co/settings/tokens"
