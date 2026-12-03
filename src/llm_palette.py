"""對照組: 讓本地 LLM ( Ollama ) 直接產生 5 色色盤。

    uv run src/llm_palette.py [--model qwen3.5:35b] [--samples 1] [--prompts FILE] [--out FILE]

對 data/out/prompts.jsonl 的每個 concept 要求 JSON 格式的 5 個 HEX, 寫 data/out/llm.jsonl ( 可續跑 )。
同一 concept 用不同 seed 取樣 --samples 次, 以觀察多樣性。
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, read_jsonl, write_jsonl
from palette import hex_to_rgb, rgb_to_oklab

INSTRUCTION = """You are a color designer. Create a 5-color palette for: "%s".
Order colors from most to least prominent. Reply with JSON only: {"palette": ["#RRGGBB", "#RRGGBB", "#RRGGBB", "#RRGGBB", "#RRGGBB"]}"""

def ask(text, model, seed, host="http://127.0.0.1:11434"):
  body = json.dumps({"model": model, "prompt": INSTRUCTION % text, "stream": False, "think": False, "format": "json",
    "options": {"temperature": 0.8, "seed": seed, "num_predict": 120}}).encode()
  req = urllib.request.Request(host + "/api/generate", body, {"content-type": "application/json"})
  res = json.loads(urllib.request.urlopen(req, timeout=300).read())["response"]
  pal = [h.upper() for h in json.loads(res).get("palette", []) if re.fullmatch(r"#[0-9A-Fa-f]{6}", str(h))]
  if len(pal) != 5:
    raise ValueError("bad palette: " + res[:200])
  return pal

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", default="qwen3.5:35b")
  ap.add_argument("--samples", type=int, default=1)
  ap.add_argument("--prompts", default=str(OUT / "prompts.jsonl"))
  ap.add_argument("--out", default=str(OUT / "llm.jsonl"))
  args = ap.parse_args()
  out = Path(args.out)
  done = {(r["group_id"], r["gen"]["model"], r["gen"]["seed"]) for r in read_jsonl(out)}
  for c in read_jsonl(args.prompts):
    for seed in range(1, args.samples + 1):
      if (c["concept_id"], args.model, seed) in done:
        continue
      t = time.time()
      try:
        pal = ask(c["text"], args.model, seed)
      except Exception as e:
        print("error", c["concept_id"], e, flush=True)
        continue
      write_jsonl(out, [{
        "id": "llm-%s-%s-%d" % (c["concept_id"], args.model.replace(":", "_"), seed),
        "source": "llm", "group_id": c["concept_id"], "pattern": c.get("pattern"), "text": c["text"], "lang": c.get("lang", "en"),
        "gen": {"model": args.model, "seed": seed, "seconds": round(time.time() - t, 2)},
        "palette": pal, "weights": None,
        "oklab": [[round(float(v), 4) for v in rgb_to_oklab(hex_to_rgb(h))] for h in pal],
        "extractor_version": None,
      }], "a")
      print(c["concept_id"], "%.1fs" % (time.time() - t), c["text"], " ".join(pal), flush=True)

if __name__ == "__main__":
  main()
