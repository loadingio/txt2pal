"""產生含明確顏色詞的提詞, 補足 DiffusionDB 中顏色詞與圖片顏色對不上的問題。

    uv run src/color_prompts.py -n 1500 [--seed 2]

句型: 單色、修飾 + 色、雙色、三色、雙色 + 情境、物件 + in 色。情境與物件取自 configs/prompt-dims.json。
輸出 data/out/prompts-color.jsonl ( 格式同 prompts.jsonl, concept_id 以 k 開頭 ), 之後交給
    uv run src/llm_palette.py --prompts data/out/prompts-color.jsonl --out data/out/llm-color.jsonl
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, OUT, write_jsonl

COLORS = ("red crimson scarlet maroon burgundy orange coral peach amber yellow mustard gold lime olive green "
  "emerald sage mint teal turquoise cyan aqua blue navy cobalt indigo purple violet lavender lilac magenta "
  "pink fuchsia rose blush brown chocolate tan beige cream ivory white gray charcoal black silver copper bronze").split()
MODS = "pastel dark light muted neon deep soft vibrant dusty bright warm cool".split()
DIMS = json.loads((ROOT / "configs/prompt-dims.json").read_text())
CONTEXT = DIMS["industry"] + DIMS["style"] + DIMS["mood"]

def _single(r): c = r.choice(COLORS); return c, {"colors": [c]}
def _mod(r): m, c = r.choice(MODS), r.choice(COLORS); return "%s %s" % (m, c), {"colors": [c], "mod": m}
def _two(r): a, b = r.sample(COLORS, 2); return "%s and %s" % (a, b), {"colors": [a, b]}
def _three(r): a, b, c = r.sample(COLORS, 3); return "%s, %s and %s" % (a, b, c), {"colors": [a, b, c]}
def _two_ctx(r):
  a, b = r.sample(COLORS, 2)
  x = r.choice(CONTEXT)
  return "%s and %s %s" % (a, b, x), {"colors": [a, b], "context": x}
def _obj(r):
  o, c = r.choice(DIMS["object"]), r.choice(COLORS)
  return "%s in %s" % (o, c), {"colors": [c], "object": o}

PATTERNS = [("color", 1, _single), ("mod_color", 2, _mod), ("two_colors", 3, _two), ("three_colors", 1, _three),
  ("two_colors_ctx", 3, _two_ctx), ("object_in_color", 2, _obj)]

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("-n", type=int, default=1500)
  ap.add_argument("--seed", type=int, default=2)
  ap.add_argument("--out", default=str(OUT / "prompts-color.jsonl"))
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
    rows.append({"concept_id": "k%04d" % len(rows), "text": text, "template_text": text, "pattern": pat, "dims": dims,
      "lang": "en", "rewritten_by": None})
  write_jsonl(args.out, rows)
  print("wrote %d prompts → %s" % (len(rows), args.out))

if __name__ == "__main__":
  main()
