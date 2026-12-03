"""呼叫本機生圖閘道 ( mssh image, 預設 http://127.0.0.1:8913 ) 生圖並萃取色盤。

    uv run src/local_gen.py bench [--concepts 3]
        比較尺寸 × 模式的耗時與色盤差異, 結果寫 data/out/local-bench.jsonl
    uv run src/local_gen.py gen [--styles photo,illustration,moodboard] [--seeds 1] [--size 384]
                                    [--model moss] [--mode "IDM 2 步"] [--limit N]
        對 data/out/prompts.jsonl 的每個 concept × style × seed 生圖, 寫 data/out/local.jsonl ( 可續跑 )

生成的圖也會留在閘道的 outputs/ ( imagelab 圖庫看得到 ); 這裡另存一份到 data/raw/local/。
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RAW, OUT, QA, read_jsonl, write_jsonl
from palette import extract, EXTRACTORS
from PIL import Image

GATEWAY = "http://127.0.0.1:8913"
IMGDIR = RAW / "local"
QADIR = QA / "local"

STYLES = {
  "photo": "%s, photograph, natural light",
  "illustration": "%s, flat vector illustration, simple shapes",
  "moodboard": "abstract color moodboard evoking %s, soft gradients and color fields, no text",
}

def generate(prompt, model, mode, size, steps, seed):
  body = json.dumps({"model": model, "mode": mode, "prompt": prompt, "width": size, "height": size,
    "steps": steps, "seed": seed, "format": "png"}).encode()
  req = urllib.request.Request(GATEWAY + "/api/generate", body, {"content-type": "application/json"})
  t = time.time()
  res = json.loads(urllib.request.urlopen(req, timeout=900).read())
  wall = time.time() - t
  dest = IMGDIR / Path(res["url"]).name
  dest.parent.mkdir(parents=True, exist_ok=True)
  urllib.request.urlretrieve(GATEWAY + res["url"], dest)
  return dest, res, wall

def _row(concept, style, prompt, model, mode, size, steps, seed, dest, res, wall):
  img = Image.open(dest)
  ex = {k: extract(img, k) for k in EXTRACTORS}
  QADIR.mkdir(parents=True, exist_ok=True)
  q = img.convert("RGB")
  q.thumbnail((256, 256))
  q.save(QADIR / (dest.stem + ".webp"), quality=80)
  return {
    "id": "local-" + dest.stem,
    "source": "local",
    "group_id": concept["concept_id"],
    "text": concept["text"],
    "raw_prompt": prompt,
    "lang": concept.get("lang", "en"),
    "pattern": concept.get("pattern"),
    "style": style,
    "gen": {"model": model, "mode": mode, "size": size, "steps": steps, "seed": seed,
      "seconds": res.get("seconds"), "load_seconds": res.get("load_seconds"), "wall": round(wall, 2)},
    "image": str(dest.relative_to(RAW.parent.parent)),
    "qa_thumb": True,
    "palette": ex["salient-v2"]["palette"],
    "weights": ex["salient-v2"]["weights"],
    "oklab": ex["salient-v2"]["oklab"],
    "extractor_version": ex["salient-v2"]["extractor_version"],
    "alt": {k: {"palette": v["palette"], "weights": v["weights"]} for k, v in ex.items() if k != "salient-v2"},
  }

def cmd_bench(args):
  concepts = read_jsonl(OUT / "prompts.jsonl")[:args.concepts]
  configs = [("moss", "IDM 2 步", 2, s) for s in (256, 384, 512)] + \
    [("moss", "akhaliq 4 步（推薦）", 4, s) for s in (256, 512)] + [("mageflow", "Turbo 4 步", 4, 512)]
  out = OUT / "local-bench.jsonl"
  for model, mode, steps, size in configs:
    for c in concepts:
      prompt = STYLES["photo"] % c["text"]
      dest, res, wall = generate(prompt, model, mode, size, steps, 1)
      row = _row(c, "photo", prompt, model, mode, size, steps, 1, dest, res, wall)
      write_jsonl(out, [row], "a")
      print("%-8s %-12s %4d  %5.1fs (gen %.1fs, load %s)  %s  %s" % (model, mode[:12], size, wall,
        res.get("seconds") or 0, res.get("load_seconds"), c["text"][:30], " ".join(row["palette"])), flush=True)

def cmd_gen(args):
  concepts = read_jsonl(OUT / "prompts.jsonl")[:args.limit]
  out = OUT / "local.jsonl"
  done = {(r["group_id"], r["style"], r["gen"]["seed"]) for r in read_jsonl(out)}
  styles = args.styles.split(",")
  jobs = [(c, s, seed) for c in concepts for s in styles for seed in range(1, args.seeds + 1)]
  t0, n = time.time(), 0
  for c, style, seed in jobs:
    if (c["concept_id"], style, seed) in done:
      continue
    prompt = STYLES[style] % c["text"]
    try:
      dest, res, wall = generate(prompt, args.model, args.mode, args.size, args.steps, seed)
      write_jsonl(out, [_row(c, style, prompt, args.model, args.mode, args.size, args.steps, seed, dest, res, wall)], "a")
    except Exception as e:
      write_jsonl(OUT / "local-errors.jsonl", [{"concept": c["concept_id"], "style": style, "seed": seed, "error": repr(e)}], "a")
      print("error", c["concept_id"], style, e, flush=True)
      continue
    n += 1
    print("%d/%d  %.1fs/img  %s %s" % (len(done) + n, len(jobs), (time.time() - t0) / n, c["concept_id"], style), flush=True)

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  sp = ap.add_subparsers(dest="cmd", required=True)
  p = sp.add_parser("bench")
  p.add_argument("--concepts", type=int, default=3)
  p = sp.add_parser("gen")
  p.add_argument("--styles", default="photo,illustration,moodboard")
  p.add_argument("--seeds", type=int, default=1)
  p.add_argument("--size", type=int, default=384)
  p.add_argument("--model", default="moss")
  p.add_argument("--mode", default="IDM 2 步")
  p.add_argument("--steps", type=int, default=2)
  p.add_argument("--limit", type=int, default=None)
  args = ap.parse_args()
  {"bench": cmd_bench, "gen": cmd_gen}[args.cmd](args)
