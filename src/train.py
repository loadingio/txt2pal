"""訓練 tiny text → palette 模型, 並與簡單 baseline 比較。

    uv run src/train.py [--heads 8] [--dim 64] [--hidden 256] [--epochs 60] [--name mlp-v1]

模型 ( 推論可用純 JS 重現, 見 dist/index.js ):
  文字 → token ids: 單字 ( 訓練集詞頻 >= 2, 上限 vocab ) + 該字的字元 n-gram ( 3–5, FNV-1a 雜湊到 buckets )
  → embedding 平均 ( fastText 式, 未見過的字也能靠 n-gram 得到向量 )
  → MLP → K 組候選色盤 ( 各 5 色 OKLab ) + K 個機率 logit

Loss:
  每組候選與目標先做排列不變的配對 ( 窮舉 5! = 120 種排列取最小平方距離 ),
  只對最接近目標的那組計算 ( winner-take-all, 讓各組學到不同的合理色盤, 避免平均成灰濁色 ),
  另加 0.05 倍全組平均以免有組閒置, 以及 cross-entropy 讓機率頭預測哪組會勝出。

推論時的選組: 分數 = 機率 × 平均彩度^chroma_alpha ( 預設 0.5 )。只看機率時常選到灰濁的平均解,
  加入彩度後輸出平均彩度接近資料 ( mlp-v1 實測, 見 report.md )。

評估 ( test ): 配對距離 = 最佳一對一配對後的平均 OKLab 距離
  top1     取機率最高的一組
  pick     依上述選組分數 ( 實際前端行為 )
  oracle   K 組中最接近目標者 ( 上限, 表示多樣性是否涵蓋答案 )
  baseline mean: 訓練集平均色盤; nn: 以 token 重疊 ( TF-IDF cosine ) 找最近訓練樣本的色盤
"""
import argparse
import json
import math
import re
import struct
import sys
import time
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, OUT, read_jsonl
from palette import oklab_to_rgb, rgb_to_hex, chroma

DATA = OUT / "dataset"
MODELS = ROOT / "models"
WEBMODEL = ROOT / "dist/model"
PERMS = torch.tensor(list(permutations(range(5))))   # (120, 5)


# ---- tokenizer ( 與 JS 版一致 ) ----

def words(text):
  return re.findall(r"[a-z0-9]+", text.lower())

def fnv1a(s):
  h = 0x811C9DC5
  for b in s.encode("utf-8"):
    h ^= b
    h = (h * 0x01000193) & 0xFFFFFFFF
  return h

def ngrams(w, lo=3, hi=5):
  w = "<" + w + ">"
  return [w[i:i + n] for n in range(lo, hi + 1) for i in range(len(w) - n + 1)]

class Tokenizer:
  def __init__(self, vocab, buckets):
    self.vocab = vocab                      # list of words; id = index
    self.index = {w: i for i, w in enumerate(vocab)}
    self.buckets = buckets

  @classmethod
  def fit(cls, texts, max_vocab, buckets, min_freq=2):
    c = Counter(w for t in texts for w in words(t))
    vocab = [w for w, n in c.most_common(max_vocab) if n >= min_freq]
    return cls(vocab, buckets)

  def encode(self, text):
    ids = []
    for w in words(text):
      if w in self.index:
        ids.append(self.index[w])
      ids.extend(len(self.vocab) + fnv1a(g) % self.buckets for g in ngrams(w))
    return ids

  @property
  def size(self):
    return len(self.vocab) + self.buckets


# ---- 模型 ----

class PaletteModel(nn.Module):
  def __init__(self, n_tokens, dim, hidden, heads):
    super().__init__()
    self.heads = heads
    self.emb = nn.EmbeddingBag(n_tokens, dim, mode="mean")
    self.l1 = nn.Linear(dim, hidden)
    self.l2 = nn.Linear(hidden, hidden)
    self.out = nn.Linear(hidden, heads * 15 + heads)

  def forward(self, ids, offsets):
    x = self.emb(ids, offsets)
    x = F.gelu(self.l1(x))
    x = F.gelu(self.l2(x))
    y = self.out(x)
    pal = y[:, :self.heads * 15].view(-1, self.heads, 5, 3)
    # L 在 0–1, a/b 約在 ±0.4
    pal = torch.cat([torch.sigmoid(pal[..., :1]), 0.4 * torch.tanh(pal[..., 1:])], -1)
    return pal, y[:, self.heads * 15:]

def matched_sq(pred, target):
  """pred (B,K,5,3), target (B,5,3) → (B,K) 最佳排列的平均平方距離。"""
  d = ((pred[:, :, :, None, :] - target[:, None, None, :, :]) ** 2).sum(-1)   # (B,K,5,5)
  perms = PERMS.to(pred.device)
  cost = d[:, :, torch.arange(5, device=pred.device)[None, :], perms].mean(-1)   # (B,K,120)
  return cost.min(-1).values

def batches(rows, tok, bs, shuffle, device, rng):
  idx = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
  for s in range(0, len(idx), bs):
    chunk = [rows[i] for i in idx[s:s + bs]]
    seqs = [tok.encode(r["text"]) or [0] for r in chunk]
    offsets = torch.tensor([0] + [len(x) for x in seqs[:-1]]).cumsum(0)
    ids = torch.tensor([i for x in seqs for i in x])
    target = torch.tensor([r["oklab"] for r in chunk], dtype=torch.float32)
    yield ids.to(device), offsets.to(device), target.to(device), chunk


# ---- baseline ----

def matched_dist_np(p, q):
  d = np.linalg.norm(p[:, None] - q[None], axis=2)
  return min(d[range(5), list(perm)].mean() for perm in PERMS.tolist())

def baseline_eval(train, test):
  tgt = [np.array(r["oklab"]) for r in test]
  # mean: 依權重排序後逐位置平均
  mean_pal = np.mean([r["oklab"] for r in train], axis=0)
  res = {"mean": float(np.mean([matched_dist_np(mean_pal, t) for t in tgt]))}
  # nn: TF-IDF cosine 最近鄰
  df = Counter(w for r in train for w in set(words(r["text"])))
  n = len(train)
  def vec(t):
    c = Counter(words(t))
    return {w: v * math.log(n / (1 + df.get(w, 0))) for w, v in c.items()}
  tv = [vec(r["text"]) for r in train]
  inv = {}
  for i, v in enumerate(tv):
    for w in v:
      inv.setdefault(w, []).append(i)
  norms = [math.sqrt(sum(x * x for x in v.values())) or 1 for v in tv]
  ds = []
  for r, t in zip(test, tgt):
    q = vec(r["text"])
    qn = math.sqrt(sum(x * x for x in q.values())) or 1
    score = Counter()
    for w, x in q.items():
      for i in inv.get(w, []):
        score[i] += x * tv[i][w]
    best = max(score, key=lambda i: score[i] / norms[i]) if score else None
    pal = np.array(train[best]["oklab"]) if best is not None else mean_pal
    ds.append(matched_dist_np(pal, t))
  res["nn"] = float(np.mean(ds))
  return res


# ---- 評估與匯出 ----

def pick(pal, logit, alpha):
  """選組: 機率 × 平均彩度^alpha。pal (B,K,5,3) → (B,) index。"""
  c = torch.sqrt(pal[..., 1] ** 2 + pal[..., 2] ** 2).mean(-1)
  return (logit.softmax(-1) * c.clamp_min(1e-6) ** alpha).argmax(-1)

def evaluate(model, rows, tok, device, alpha=0.5):
  model.eval()
  top1, picked, oracle, outs = [], [], [], []
  with torch.no_grad():
    for ids, offsets, target, _ in batches(rows, tok, 512, False, device, None):
      pal, logit = model(ids, offsets)
      d = matched_sq(pal, target).sqrt()     # 近似: 平方平均的平方根
      best = logit.argmax(-1)
      sel = pick(pal, logit, alpha)
      top1.append(d[torch.arange(len(d)), best].cpu())
      picked.append(d[torch.arange(len(d)), sel].cpu())
      oracle.append(d.min(-1).values.cpu())
      outs.append(pal[torch.arange(len(d)), sel].cpu())
  outs = torch.cat(outs).numpy()
  c = chroma(outs)
  mins = np.array([min(np.linalg.norm(p[i] - p[j]) for i in range(5) for j in range(i + 1, 5)) for p in outs])
  return {"top1": float(torch.cat(top1).mean()), "pick": float(torch.cat(picked).mean()), "oracle": float(torch.cat(oracle).mean()),
    "chroma": float(c.mean()), "gray_ratio": float((c < 0.03).mean()), "dup_ratio": float((mins < 0.04).mean())}

def export(model, tok, cfg, path_bin, path_json):
  """權重以 fp16 連續存放, 順序與 shape 記在 json; 前端以 DataView 讀取。"""
  tensors = []
  blob = bytearray()
  for name, t in model.state_dict().items():
    a = t.detach().cpu().numpy().astype(np.float16)
    tensors.append({"name": name, "shape": list(a.shape), "offset": len(blob)})
    blob += a.tobytes()
  Path(path_bin).write_bytes(bytes(blob))
  Path(path_json).write_text(json.dumps({"config": cfg, "vocab": tok.vocab, "tensors": tensors}, ensure_ascii=False))
  return len(blob)

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--name", default="mlp-v1")
  ap.add_argument("--heads", type=int, default=8)
  ap.add_argument("--dim", type=int, default=64)
  ap.add_argument("--hidden", type=int, default=256)
  ap.add_argument("--vocab", type=int, default=20000)
  ap.add_argument("--buckets", type=int, default=8192)
  ap.add_argument("--epochs", type=int, default=60)
  ap.add_argument("--bs", type=int, default=128)
  ap.add_argument("--lr", type=float, default=2e-3)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--ce", type=float, default=0.1, help="機率頭 cross-entropy 權重 ( mlp-v1 為 0.01, 機率幾乎沒學到 )")
  ap.add_argument("--chroma-alpha", type=float, default=0.5)
  ap.add_argument("--extra", nargs="*", default=[], help="額外訓練資料 ( jsonl, 格式同 dataset ), 只加入 train")
  ap.add_argument("--device", default="cpu")   # 模型很小, CPU 通常比 MPS 快
  args = ap.parse_args()
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)

  train, val, test = (read_jsonl(DATA / ("%s.jsonl" % k)) for k in ("train", "val", "test"))
  for f in args.extra:
    train += read_jsonl(f)
  tok = Tokenizer.fit([r["text"] for r in train], args.vocab, args.buckets)
  model = PaletteModel(tok.size, args.dim, args.hidden, args.heads).to(args.device)
  n_params = sum(p.numel() for p in model.parameters())
  print("train %d val %d test %d | vocab %d buckets %d | params %d ( fp16 %.2f MB )" % (
    len(train), len(val), len(test), len(tok.vocab), args.buckets, n_params, n_params * 2 / 1e6))
  opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

  best, best_state, t0 = 1e9, None, time.time()
  for ep in range(args.epochs):
    model.train()
    tot = 0
    for ids, offsets, target, _ in batches(train, tok, args.bs, True, args.device, rng):
      pal, logit = model(ids, offsets)
      d = matched_sq(pal, target)                    # (B,K)
      win = d.argmin(-1)
      loss = d.gather(1, win[:, None]).mean() + 0.05 * d.mean() + args.ce * F.cross_entropy(logit, win)
      opt.zero_grad()
      loss.backward()
      opt.step()
      tot += loss.item() * len(target)
    sched.step()
    v = evaluate(model, val, tok, args.device, args.chroma_alpha)
    if v["top1"] < best:
      best, best_state = v["top1"], {k: t.clone() for k, t in model.state_dict().items()}
    if ep % 5 == 0 or ep == args.epochs - 1:
      print("ep %3d  loss %.4f  val top1 %.4f pick %.4f oracle %.4f chroma %.3f gray %.2f  %.0fs" % (
        ep, tot / len(train), v["top1"], v["pick"], v["oracle"], v["chroma"], v["gray_ratio"], time.time() - t0), flush=True)

  model.load_state_dict(best_state)
  res = {"model": evaluate(model, test, tok, args.device, args.chroma_alpha), "baseline": baseline_eval(train, test)}
  # 依來源分開看
  for src in sorted({r["source"] for r in test}):
    sub = [r for r in test if r["source"] == src]
    if sub:
      res["model_" + src] = evaluate(model, sub, tok, args.device, args.chroma_alpha)
      res["baseline_" + src] = baseline_eval(train, sub)
  print(json.dumps(res, indent=1))

  MODELS.mkdir(exist_ok=True)
  WEBMODEL.mkdir(parents=True, exist_ok=True)
  cfg = {"name": args.name, "dim": args.dim, "hidden": args.hidden, "heads": args.heads, "buckets": args.buckets,
    "ngram": [3, 5], "params": n_params, "chroma_alpha": args.chroma_alpha}
  size = export(model, tok, cfg, WEBMODEL / (args.name + ".bin"), WEBMODEL / (args.name + ".json"))
  vocab_size = (WEBMODEL / (args.name + ".json")).stat().st_size
  torch.save({"state": model.state_dict(), "vocab": tok.vocab, "config": cfg}, MODELS / (args.name + ".pt"))
  res.update({"args": vars(args), "params": n_params, "weights_bytes": size, "json_bytes": vocab_size})
  (MODELS / (args.name + ".result.json")).write_text(json.dumps(res, indent=1))
  print("exported %.2f MB weights + %.2f MB vocab json" % (size / 1e6, vocab_size / 1e6))

  # 固定 QA 提詞的輸出
  qa = [l.strip() for l in (ROOT / "configs/qa-prompts.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
  model.eval()
  with torch.no_grad():
    for text in qa:
      ids = torch.tensor(tok.encode(text) or [0])
      pal, logit = model(ids, torch.tensor([0]))
      k = int(pick(pal, logit, args.chroma_alpha)[0])
      print("%-32s %s" % (text, " ".join(rgb_to_hex(oklab_to_rgb(c)) for c in pal[0, k].numpy())))

if __name__ == "__main__":
  main()
