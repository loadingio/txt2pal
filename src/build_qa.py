"""整理 QA gallery 用的資料 → web/static/qa/data.json, 縮圖以 symlink 掛在 web/static/qa/thumbs。

    uv run src/build_qa.py

同時對各萃取器 / 來源計算簡單的色盤指標, 印出並寫入 data.json 的 stats:
  min_de       色盤內最近兩色的 OKLab 距離 ( 平均 ); 太小代表近似色重複
  dup_ratio    最近兩色距離 < 0.04 的色盤比例
  chroma       平均彩度
  gray_ratio   彩度 < 0.03 的顏色比例
  l_range      色盤明度範圍 ( 平均 )
另外比較同一 concept 下不同來源的色盤: 以最佳配對 ( 窮舉 5! 排列 ) 的平均 OKLab 距離表示差異。
"""
import json
import os
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, OUT, QA, read_jsonl
from palette import hex_to_rgb, rgb_to_oklab, chroma
from prompt_clean import clean_prompt

WEB = ROOT / "web/static/qa"

def is_nsfw(r):
  # image_nsfw == 2.0 代表已被 SD 模糊化; 其餘以 0.5 為門檻
  return (r.get("image_nsfw") or 0) >= 0.5 or (r.get("prompt_nsfw") or 0) >= 0.5

def metrics(palettes):
  labs = [np.array([rgb_to_oklab(hex_to_rgb(h)) for h in p]) for p in palettes if p]
  if not labs:
    return {}
  mins = np.array([min(np.linalg.norm(a - b) for a, b in combinations(l, 2)) for l in labs])
  allc = np.concatenate([chroma(l) for l in labs])
  return {
    "n": len(labs),
    "min_de": round(float(mins.mean()), 4),
    "dup_ratio": round(float((mins < 0.04).mean()), 3),
    "chroma": round(float(allc.mean()), 4),
    "gray_ratio": round(float((allc < 0.03).mean()), 3),
    "l_range": round(float(np.mean([l[:, 0].max() - l[:, 0].min() for l in labs])), 4),
  }

_PERMS = list(permutations(range(5)))

def _lab(p):
  return np.array([rgb_to_oklab(hex_to_rgb(h)) for h in p])

def matched_distance(p, q):
  """兩個 5 色色盤的最佳配對平均 OKLab 距離 ( permutation-invariant )。"""
  a, b = _lab(p), _lab(q)
  d = np.linalg.norm(a[:, None] - b[None], axis=2)
  return float(min(d[range(5), perm].mean() for perm in _PERMS))

def pair_stats(concepts):
  """同 concept 內: 各風格 vs LLM、風格之間、LLM 不同 seed 之間的平均配對距離。"""
  acc = {}
  def add(k, v):
    acc.setdefault(k, []).append(v)
  for c in concepts:
    imgs = {r["style"]: r["palette"] for r in c["images"]}
    llms = [r["palette"] for r in c["llm"]]
    for st, p in imgs.items():
      for q in llms:
        add("%s vs llm" % st, matched_distance(p, q))
    for (s1, p1), (s2, p2) in combinations(sorted(imgs.items()), 2):
      add("%s vs %s" % (s1, s2), matched_distance(p1, p2))
    for q1, q2 in combinations(llms, 2):
      add("llm seed vs seed", matched_distance(q1, q2))
  # 基準: 不同 concept 隨機配對的距離, 用來判斷上面的數字是否有意義
  rng = np.random.default_rng(0)
  pals = [r["palette"] for c in concepts for r in c["images"]]
  if len(pals) > 2:
    for _ in range(200):
      i, j = rng.choice(len(pals), 2, replace=False)
      add("random image pair", matched_distance(pals[i], pals[j]))
  return {k: {"n": len(v), "mean": round(float(np.mean(v)), 4)} for k, v in sorted(acc.items())}

def main():
  WEB.mkdir(parents=True, exist_ok=True)
  thumbs = WEB / "thumbs"
  if not thumbs.exists():
    os.symlink(os.path.relpath(QA, WEB), thumbs)

  ddb_all = read_jsonl(OUT / "ddb.jsonl")
  ddb = [r for r in ddb_all if not is_nsfw(r)]
  for r in ddb:
    r["text"] = clean_prompt(r["raw_prompt"])
  local = read_jsonl(OUT / "local.jsonl")
  llm = read_jsonl(OUT / "llm.jsonl")
  bench = read_jsonl(OUT / "local-bench.jsonl")
  prompts = read_jsonl(OUT / "prompts.jsonl")

  stats = {}
  for name, rows in (("ddb", ddb), ("local", local)):
    stats[name + "/salient-v2"] = metrics([r["palette"] for r in rows])
    for k in ("kmeans-v1", "mediancut"):
      stats[name + "/" + k] = metrics([r["alt"][k]["palette"] for r in rows])
  stats["llm"] = metrics([r["palette"] for r in llm])
  for k, v in stats.items():
    print("%-22s %s" % (k, v))

  # 依 concept 整理本地生成與 LLM 對照
  concepts = []
  for c in prompts:
    cid = c["concept_id"]
    concepts.append({
      "id": cid, "text": c["text"], "template_text": c["template_text"], "pattern": c["pattern"],
      "images": [{k: r[k] for k in ("id", "style", "palette", "weights", "alt", "raw_prompt")} | {"thumb": "local/%s.webp" % r["id"][6:], "seconds": r["gen"]["wall"]}
        for r in local if r["group_id"] == cid],
      "llm": [{"palette": r["palette"], "model": r["gen"]["model"], "seed": r["gen"]["seed"]} for r in llm if r["group_id"] == cid],
    })

  pairs = pair_stats(concepts)
  for k, v in pairs.items():
    print("%-30s %s" % (k, v))

  data = {
    "stats": stats,
    "pairs": pairs,
    "counts": {"ddb_total": len(ddb_all), "ddb_nsfw_excluded": len(ddb_all) - len(ddb), "local": len(local), "llm": len(llm)},
    "ddb": [{k: r[k] for k in ("id", "text", "raw_prompt", "palette", "weights", "alt", "image_nsfw")} | {"thumb": "ddb/%s.webp" % r["id"][4:]}
      for r in ddb if r.get("qa_thumb")],
    "concepts": concepts,
    "bench": [{"text": r["text"], "gen": r["gen"], "palette": r["palette"], "thumb": "local/%s.webp" % r["id"][6:]} for r in bench],
  }
  (WEB / "data.json").write_text(json.dumps(data, ensure_ascii=False))
  print("wrote", WEB / "data.json", "ddb", len(data["ddb"]), "concepts", len(concepts))

if __name__ == "__main__":
  main()
