"""合併各來源 → data/out/dataset/{train,val,test}.jsonl。

    uv run src/build_dataset.py [--no-local] [--no-llm]

 - DiffusionDB: NSFW 全部保留 ( 輸出只是色盤 )。被 SD 安全機制模糊化的圖 ( image_nsfw == 2.0 或銳利度 < BLUR_THRESHOLD )
   也保留並標 blurred: 模擬實驗中重度模糊只讓色盤偏移約 0.02 ( 萃取器本身雜訊約 0.05 ), 見 report.md;
   --drop-blurred 可排除。text 以目前的 prompt_clean 重算, 清理後為空者略過。
 - 分組切分: DiffusionDB 以正規化後的原始提詞分組 ( 同提詞多張圖必在同一集合 ),
   本地生成與 LLM 以 concept 分組 ( 兩者共用 concept, 因此也在同一集合 )。
 - llm-color.jsonl ( src/color_prompts.py + llm_palette.py ) 以 color concept 分組, source 為 llm-color。
   以分組 key 的雜湊決定 80 / 10 / 10。
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, read_jsonl, write_jsonl
from palette import BLUR_THRESHOLD
from prompt_clean import clean_prompt, CLEAN_VERSION

DIR = OUT / "dataset"

def split_of(key):
  h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 100
  return "train" if h < 80 else ("val" if h < 90 else "test")

def norm(t):
  return re.sub(r"\s+", " ", (t or "").lower()).strip()

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--no-local", action="store_true")
  ap.add_argument("--no-llm", action="store_true")
  ap.add_argument("--no-color", action="store_true", help="不含 llm-color.jsonl ( 明確顏色詞的 LLM 色盤 )")
  ap.add_argument("--drop-blurred", action="store_true")
  args = ap.parse_args()
  DIR.mkdir(parents=True, exist_ok=True)
  out = {"train": [], "val": [], "test": []}
  skipped = Counter()

  for r in read_jsonl(OUT / "ddb.jsonl"):
    if len(r["oklab"]) != 5:
      # 萃不到 5 色: 目前只有被 SD 整張塗黑的圖 ( 純黑, 無色彩資訊 )
      skipped["ddb_degenerate"] += 1
      continue
    blurred = r.get("image_nsfw") == 2.0 or (r.get("sharpness") is not None and r["sharpness"] < BLUR_THRESHOLD)
    if blurred and args.drop_blurred:
      skipped["ddb_blurred"] += 1
      continue
    text = clean_prompt(r["raw_prompt"])
    if not text:
      skipped["ddb_empty_text"] += 1
      continue
    group = "ddb:" + norm(r["raw_prompt"])
    out[split_of(group)].append({"id": r["id"], "source": "ddb", "text": text, "group": group,
      "oklab": r["oklab"], "weights": r["weights"], "style": None, "prompt_nsfw": r.get("prompt_nsfw"), "blurred": blurred})

  if not args.no_local:
    for r in read_jsonl(OUT / "local.jsonl"):
      group = "concept:" + r["group_id"]
      out[split_of(group)].append({"id": r["id"], "source": "local", "text": norm(r["text"]), "group": group,
        "oklab": r["oklab"], "weights": r["weights"], "style": r["style"], "prompt_nsfw": None})
  if not args.no_llm:
    for r in read_jsonl(OUT / "llm.jsonl"):
      group = "concept:" + r["group_id"]
      out[split_of(group)].append({"id": r["id"], "source": "llm", "text": norm(r["text"]), "group": group,
        "oklab": r["oklab"], "weights": None, "style": None, "prompt_nsfw": None})

  if not args.no_color:
    for r in read_jsonl(OUT / "llm-color.jsonl"):
      group = "color:" + r["group_id"]
      out[split_of(group)].append({"id": r["id"], "source": "llm-color", "text": norm(r["text"]), "group": group,
        "oklab": r["oklab"], "weights": None, "style": None, "prompt_nsfw": None})

  for k, rows in out.items():
    write_jsonl(DIR / ("%s.jsonl" % k), rows)
  meta = {"clean_version": CLEAN_VERSION, "blur_threshold": BLUR_THRESHOLD, "drop_blurred": args.drop_blurred,
    "blurred": sum(1 for v in out.values() for r in v if r.get("blurred")), "skipped": dict(skipped),
    "counts": {k: dict(Counter(r["source"] for r in v)) for k, v in out.items()},
    "groups": {k: len({r["group"] for r in v}) for k, v in out.items()}}
  (DIR / "meta.json").write_text(json.dumps(meta, indent=1))
  print(json.dumps(meta, indent=1))

if __name__ == "__main__":
  main()
