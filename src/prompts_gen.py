"""以結構化隨機抽樣產生本地合成用的提詞 ( concept )。

    uv run src/prompts_gen.py -n 100 [--llm-ratio 0.4] [--model qwen3.5:9b] [--seed 1]

每筆 concept 由一種「句型」組成 ( 單字、修飾+物件、複合場景、抽象概念、產業品牌、明確顏色 ),
抽到的維度記在 dims 欄位。--llm-ratio 比例的 concept 交給本地 LLM ( Ollama ) 改寫成自然短句,
改寫失敗則保留模板句。輸出 data/out/prompts.jsonl。
"""
import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, OUT, write_jsonl

DIMS = json.loads((ROOT / "configs/prompt-dims.json").read_text())

# 句型: (名稱, 權重, 產生函式)
def _single(r): o = r.choice(DIMS["object"] + DIMS["abstract"]); return o, {"word": o}
def _mod_obj(r):
  m, o = r.choice(DIMS["mood"] + DIMS["style"]), r.choice(DIMS["object"]); return "%s %s" % (m, o), {"mod": m, "object": o}
def _scene(r):
  m, s, t, c = r.choice(DIMS["mood"]), r.choice(DIMS["season"]), r.choice(DIMS["time"]), r.choice(DIMS["culture"])
  return "%s %s %s in %s" % (m, s, t, c), {"mood": m, "season": s, "time": t, "culture": c}
def _abstract(r):
  a, l = r.choice(DIMS["abstract"]), r.choice(DIMS["lightness"] + DIMS["saturation"]); return "%s %s" % (l, a), {"abstract": a, "tone": l}
def _industry(r):
  m, i = r.choice(DIMS["mood"] + DIMS["style"]), r.choice(DIMS["industry"]); return "%s %s" % (m, i), {"mod": m, "industry": i}
def _color(r):
  c, o, s = r.choice(DIMS["color"]), r.choice(DIMS["object"]), r.choice(DIMS["saturation"] + DIMS["lightness"])
  return "%s %s %s" % (s, c, o), {"color": c, "object": o, "tone": s}

PATTERNS = [("single", 2, _single), ("mod_obj", 3, _mod_obj), ("scene", 2, _scene),
  ("abstract", 1, _abstract), ("industry", 2, _industry), ("color", 1, _color)]

LLM_INSTRUCTION = """Rewrite the following keywords into ONE short natural English phrase (2-8 words) that a designer might type to request a color palette.
Keep every concept and any explicit color word; do not add new colors. Output only the phrase, no quotes.
Keywords: %s"""

COLOR_WORDS = set("red orange yellow green teal blue navy purple violet pink brown beige gold golden silver black white gray grey "
  "cream turquoise magenta crimson amber emerald ivory".split())

def _words(t):
  return set(re.findall(r"[a-z]+", t.lower()))

def llm_rewrite(text, model, host="http://127.0.0.1:11434"):
  """回傳改寫句; 加入模板沒有的顏色詞 ( 改變色彩語意 ) 時回傳 None。"""
  body = json.dumps({"model": model, "prompt": LLM_INSTRUCTION % text, "stream": False, "think": False,
    "options": {"temperature": 0.7, "num_predict": 40}}).encode()
  req = urllib.request.Request(host + "/api/generate", body, {"content-type": "application/json"})
  out = json.loads(urllib.request.urlopen(req, timeout=120).read())["response"].strip().strip('"').splitlines()[0]
  out = re.sub(r"\s*\b(colou?r\s+)?(palette|scheme)s?\b\.?$", "", out, flags=re.I).strip()
  if _words(out) & COLOR_WORDS - _words(text):
    return None
  return out if 1 <= len(out.split()) <= 12 else None

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("-n", type=int, default=100)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--llm-ratio", type=float, default=0.4)
  ap.add_argument("--model", default="qwen3.5:9b")
  ap.add_argument("--out", default=str(OUT / "prompts.jsonl"))
  args = ap.parse_args()
  r = random.Random(args.seed)
  names, weights = [p[0] for p in PATTERNS], [p[1] for p in PATTERNS]
  fns = {p[0]: p[2] for p in PATTERNS}
  rows, seen = [], set()
  while len(rows) < args.n:
    pat = r.choices(names, weights)[0]
    text, dims = fns[pat](r)
    if text in seen:
      continue
    seen.add(text)
    row = {"concept_id": "c%04d" % len(rows), "text": text, "template_text": text, "pattern": pat, "dims": dims,
      "lang": "en", "rewritten_by": None}
    if r.random() < args.llm_ratio:
      try:
        t = llm_rewrite(text, args.model)
        if t:
          row["text"], row["rewritten_by"] = t, args.model
      except Exception as e:
        print("llm failed:", e, file=sys.stderr)
    rows.append(row)
    print(row["concept_id"], pat, "|", row["template_text"], "->", row["text"] if row["rewritten_by"] else "", flush=True)
  write_jsonl(args.out, rows)

if __name__ == "__main__":
  main()
