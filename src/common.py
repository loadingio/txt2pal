"""路徑、JSONL 讀寫、下載等共用函式。"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # 下載暫存 ( 不進 git )
OUT = DATA / "out"          # 萃取後資料 ( 不進 git )
QA = DATA / "qa"            # QA 用縮圖 ( 不進 git )
for d in (RAW, OUT, QA):
  d.mkdir(parents=True, exist_ok=True)

def write_jsonl(path, rows, mode="w"):
  with open(path, mode) as f:
    for r in rows:
      f.write(json.dumps(r, ensure_ascii=False) + "\n")

def read_jsonl(path):
  if not os.path.exists(path):
    return []
  with open(path) as f:
    return [json.loads(l) for l in f if l.strip()]

def sha256(path, chunk=1 << 20):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    while True:
      b = f.read(chunk)
      if not b:
        break
      h.update(b)
  return h.hexdigest()

def download(url, dest, expected_size=None, retries=5):
  """以 curl 續傳下載 ( -C - ), 失敗自動重試; 已完整存在則跳過。回傳檔案路徑。"""
  dest = Path(dest)
  if expected_size and dest.exists() and dest.stat().st_size == expected_size:
    return dest
  dest.parent.mkdir(parents=True, exist_ok=True)
  cmd = ["curl", "-L", "--fail", "-C", "-", "--retry", str(retries), "--retry-delay", "3",
    "--retry-all-errors", "-o", str(dest), "-sS", url]
  subprocess.run(cmd, check=True)
  if expected_size and dest.stat().st_size != expected_size:
    raise IOError("size mismatch: %s ( %d != %d )" % (dest, dest.stat().st_size, expected_size))
  return dest

def remote_size(url):
  r = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True, check=True)
  size = None
  for line in r.stdout.splitlines():
    if line.lower().startswith("content-length:"):
      size = int(line.split(":")[1])
  return size
