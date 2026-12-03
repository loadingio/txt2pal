"""DiffusionDB ( 2M 版 ) 資料管線: metadata → 逐包下載 → 萃取色盤 → JSONL。

    uv run src/ddb.py meta                 # 下載 metadata.parquet ( 約 195 MB )
    uv run src/ddb.py part 1 [2 3 ...]     # 逐包下載 ( 每包約 633 MB / 1,000 張 ) 並萃取
        --delete      處理完刪除 zip ( 預設保留, 重新萃取時不必重抓 )
        --qa N        每包保留 N 張 256px 縮圖供 QA ( 預設 100 )
        --workers N   萃取用的 process 數 ( 預設 CPU 數 - 2 )
        --redo        重新萃取已完成的分包 ( 需 zip 仍在或重新下載 )
    uv run src/ddb.py fetch 2 3 ...        # 只下載 zip ( 例如補抓已萃取過但刪掉的分包 ), 不萃取
    uv run src/ddb.py status

輸出:
    data/out/ddb.jsonl                每張圖一筆, 含三種萃取器結果
    data/out/ddb-state.json           各分包處理狀態 ( 可續跑 )
    data/out/ddb-errors.jsonl         錯誤日誌
    data/raw/ddb/manifest.json        已下載檔案的大小與 sha256
    data/qa/ddb/<image>.webp          QA 縮圖
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RAW, OUT, QA, download, remote_size, sha256, write_jsonl, read_jsonl
from palette import extract, sharpness, EXTRACTORS
from prompt_clean import clean_prompt, CLEAN_VERSION
from PIL import Image

BASE = "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main"
DIR = RAW / "ddb"
META = DIR / "metadata.parquet"
STATE = OUT / "ddb-state.json"
OUTFILE = OUT / "ddb.jsonl"
ERRORS = OUT / "ddb-errors.jsonl"
MANIFEST = DIR / "manifest.json"
QADIR = QA / "ddb"

def _load(path, default):
  return json.loads(Path(path).read_text()) if Path(path).exists() else default

def _save(path, obj):
  Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1))

def _fetch(url, dest):
  size = remote_size(url)
  t = time.time()
  download(url, dest, expected_size=size)
  manifest = _load(MANIFEST, {})
  if manifest.get(dest.name, {}).get("size") != size:
    manifest[dest.name] = {"url": url, "size": size, "sha256": sha256(dest)}
    _save(MANIFEST, manifest)
  print("  %s %.1f MB %.1fs" % (dest.name, size / 1e6, time.time() - t))
  return dest

def cmd_meta(args):
  _fetch(BASE + "/metadata.parquet", META)

def _metadata_for_part(part):
  import pyarrow.parquet as pq
  t = pq.read_table(META, filters=[("part_id", "=", part)])
  return {r["image_name"]: r for r in t.to_pylist()}

_zips = {}

def _process(job):
  """worker: 一張圖 → (row, None) 或 (None, err)。每個 worker 各自開 zip。"""
  zpath, n, want_qa, m, part = job
  try:
    if zpath not in _zips:
      _zips[zpath] = zipfile.ZipFile(zpath)
    img = Image.open(io.BytesIO(_zips[zpath].read(n)))
    img.load()
    if m is None:
      raise KeyError("no metadata for " + n)
    ex = {k: extract(img, k) for k in EXTRACTORS}
    if want_qa:
      q = img.convert("RGB")
      q.thumbnail((256, 256))
      q.save(QADIR / (Path(n).stem + ".webp"), quality=80)
    return {
      "id": "ddb-" + Path(n).stem,
      "source": "diffusiondb-2m",
      "part_id": part,
      "image_name": n,
      "raw_prompt": m["prompt"],
      "text": clean_prompt(m["prompt"]),
      "clean_version": CLEAN_VERSION,
      "lang": "en",
      "seed": m.get("seed"),
      "steps": m.get("step"),
      "cfg": m.get("cfg"),
      "sampler": m.get("sampler"),
      "width": m.get("width"),
      "height": m.get("height"),
      "image_nsfw": m.get("image_nsfw"),
      "prompt_nsfw": m.get("prompt_nsfw"),
      "sharpness": round(sharpness(img), 3),
      "qa_thumb": want_qa,
      # 主要標籤為 salient-v2, 另兩種保留供比較
      "palette": ex["salient-v2"]["palette"],
      "weights": ex["salient-v2"]["weights"],
      "oklab": ex["salient-v2"]["oklab"],
      "extractor_version": ex["salient-v2"]["extractor_version"],
      "alt": {k: {"palette": v["palette"], "weights": v["weights"]} for k, v in ex.items() if k != "salient-v2"},
    }, None
  except Exception as e:
    return None, {"part": part, "image": n, "error": repr(e), "trace": traceback.format_exc()[-500:]}

def _drop_part(part):
  rows = [r for r in read_jsonl(OUTFILE) if r.get("part_id") != part]
  write_jsonl(OUTFILE, rows)

def cmd_part(args):
  if not META.exists():
    cmd_meta(args)
  state = _load(STATE, {})
  QADIR.mkdir(parents=True, exist_ok=True)
  for part in args.parts:
    key = str(part)
    if state.get(key, {}).get("status") == "done" and not args.redo:
      print("part %d: done, skip" % part)
      continue
    print("part %d" % part)
    name = "part-%06d.zip" % part
    zpath = DIR / name
    state[key] = {"status": "downloading", "t": time.time()}
    _save(STATE, state)
    _fetch(BASE + "/images/" + name, zpath)
    meta = _metadata_for_part(part)
    if args.redo:
      _drop_part(part)
    # 若之前處理到一半, 跳過已寫入的圖片
    done = {r["image_name"] for r in read_jsonl(OUTFILE) if r.get("part_id") == part}
    rows, n_err, t0 = [], 0, time.time()
    with zipfile.ZipFile(zpath) as z:
      names = sorted(n for n in z.namelist() if n.lower().endswith((".png", ".webp", ".jpg")))
    jobs = [(str(zpath), n, i < args.qa, meta.get(n), part) for i, n in enumerate(names) if n not in done]
    with mp.Pool(args.workers) as pool:
      for i, (row, err) in enumerate(pool.imap_unordered(_process, jobs, chunksize=8)):
        if err:
          n_err += 1
          write_jsonl(ERRORS, [err], "a")
        else:
          rows.append(row)
        if len(rows) >= 200:
          write_jsonl(OUTFILE, rows, "a")
          rows = []
          print("  %d/%d  %.1f img/s" % (i + 1, len(jobs), (i + 1) / (time.time() - t0)), flush=True)
    write_jsonl(OUTFILE, rows, "a")
    state[key] = {"status": "done", "images": len(names), "extractor": "salient-v2.0", "errors": n_err, "seconds": round(time.time() - t0, 1)}
    _save(STATE, state)
    if args.delete:
      zpath.unlink()
    print("part %d done: %d images, %d errors, %.1fs" % (part, len(names), n_err, time.time() - t0))

def cmd_fetch(args):
  for part in args.parts:
    _fetch(BASE + "/images/part-%06d.zip" % part, DIR / ("part-%06d.zip" % part))

def cmd_status(args):
  print(json.dumps(_load(STATE, {}), indent=1))
  print("rows:", len(read_jsonl(OUTFILE)))

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  sp = ap.add_subparsers(dest="cmd", required=True)
  sp.add_parser("meta")
  p = sp.add_parser("part")
  p.add_argument("parts", type=int, nargs="+")
  p.add_argument("--keep", action="store_true", help="舊參數, 現在預設即保留")
  p.add_argument("--delete", action="store_true")
  p.add_argument("--qa", type=int, default=100)
  p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
  p.add_argument("--redo", action="store_true")
  p = sp.add_parser("fetch")
  p.add_argument("parts", type=int, nargs="+")
  sp.add_parser("status")
  args = ap.parse_args()
  {"meta": cmd_meta, "part": cmd_part, "fetch": cmd_fetch, "status": cmd_status}[args.cmd](args)
