"""色彩空間轉換與色盤萃取。

萃取器 ( 以 EXTRACTORS 的 key 指定 ):
  kmeans-v1    下採樣 → OKLab → K-means 5 色, 依面積排序。基準。
  mediancut    PIL median cut 5 色, 對照組。
  salient-v2   K-means 先取較多候選群, 以面積 × 彩度顯著性選 5 色, 並排除感知上過近的顏色。

所有萃取器回傳 dict: {palette: [hex], weights: [float], oklab: [[L,a,b]]}, 依 weights 由大到小。
"""
import numpy as np
from PIL import Image

EXTRACTOR_VERSION = {"kmeans-v1": "kmeans-v1.0", "mediancut": "mediancut-v1.0", "salient-v2": "salient-v2.0"}


# ---- 色彩空間 ( https://bottosson.github.io/posts/oklab/ ) ----

def srgb_to_linear(c):
  c = np.asarray(c, dtype=np.float64)
  return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(c):
  c = np.asarray(c, dtype=np.float64)
  return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)

_M1 = np.array([
  [0.4122214708, 0.5363325363, 0.0514459929],
  [0.2119034982, 0.6806995451, 0.1073969566],
  [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([
  [0.2104542553, 0.7936177850, -0.0040720468],
  [1.9779984951, -2.4285922050, 0.4505937099],
  [0.0259040371, 0.7827717662, -0.8086757660]])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)

def rgb_to_oklab(rgb):
  """rgb: (..., 3) in 0–1 sRGB → (..., 3) OKLab."""
  lms = srgb_to_linear(rgb) @ _M1.T
  return np.cbrt(lms) @ _M2.T

def oklab_to_rgb(lab):
  """OKLab → sRGB 0–1, 超出色域的值會被 clip ( 簡單色域映射 )。"""
  lms = (np.asarray(lab) @ _M2_INV.T) ** 3
  return np.clip(linear_to_srgb(lms @ _M1_INV.T), 0, 1)

def rgb_to_hex(rgb):
  r, g, b = (np.round(np.clip(rgb, 0, 1) * 255)).astype(int)
  return "#%02X%02X%02X" % (r, g, b)

def hex_to_rgb(h):
  h = h.lstrip("#")
  return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0

def chroma(lab):
  lab = np.asarray(lab)
  return np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)


# ---- 共用 ----

def load_pixels(img, size=64):
  """圖片 → 下採樣後的 (N, 3) sRGB 0–1 像素; 透明像素丟棄, 半透明以白底合成。"""
  if not isinstance(img, Image.Image):
    img = Image.open(img)
  img = img.convert("RGBA")
  img.thumbnail((size, size), Image.Resampling.BOX)
  a = np.asarray(img, dtype=np.float64) / 255.0
  h, w = a.shape[:2]
  px = a.reshape(-1, 4)
  keep = px[:, 3] > 0.5
  rgb = px[keep, :3] * px[keep, 3:4] + (1 - px[keep, 3:4])
  # 也回傳像素座標 ( 0–1 ), 供空間顯著性使用
  yy, xx = np.mgrid[0:h, 0:w]
  pos = np.stack([(xx.ravel() + 0.5) / w, (yy.ravel() + 0.5) / h], axis=1)[keep]
  return rgb, pos

def kmeans(x, k, w=None, iters=30, seed=0):
  """加權 K-means ( k-means++ 初始化 ), 固定 seed 以利重現。回傳 (centers, labels)。"""
  rng = np.random.default_rng(seed)
  n = len(x)
  w = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
  k = min(k, n)
  centers = [x[rng.choice(n, p=w / w.sum())]]
  d2 = ((x - centers[0]) ** 2).sum(1)
  for _ in range(1, k):
    p = d2 * w
    if p.sum() <= 0:
      break
    centers.append(x[rng.choice(n, p=p / p.sum())])
    d2 = np.minimum(d2, ((x - centers[-1]) ** 2).sum(1))
  centers = np.array(centers)
  for _ in range(iters):
    labels = ((x[:, None, :] - centers[None]) ** 2).sum(2).argmin(1)
    nc = np.array([
      np.average(x[labels == i], axis=0, weights=w[labels == i]) if (labels == i).any() else centers[i]
      for i in range(len(centers))])
    if np.allclose(nc, centers, atol=1e-6):
      break
    centers = nc
  labels = ((x[:, None, :] - centers[None]) ** 2).sum(2).argmin(1)
  return centers, labels

def _result(labs, weights):
  order = np.argsort(-np.asarray(weights))
  labs = np.asarray(labs)[order]
  weights = np.asarray(weights)[order]
  weights = weights / weights.sum()
  return {
    "palette": [rgb_to_hex(oklab_to_rgb(l)) for l in labs],
    "weights": [round(float(v), 4) for v in weights],
    "oklab": [[round(float(v), 4) for v in l] for l in labs],
  }


def sharpness(img, size=128):
  """灰階 Laplacian 絕對值平均。SD 安全機制模糊化的圖約 1.2, 一般圖 p10 約 13; 低於 5 視為被模糊化或壞圖。"""
  if not isinstance(img, Image.Image):
    img = Image.open(img)
  a = np.asarray(img.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64)
  lap = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
  return float(np.abs(lap).mean())

BLUR_THRESHOLD = 5.0


# ---- 萃取器 ----

def extract_kmeans_v1(img, k=5, seed=0):
  rgb, _ = load_pixels(img)
  lab = rgb_to_oklab(rgb)
  centers, labels = kmeans(lab, k, seed=seed)
  weights = np.bincount(labels, minlength=len(centers)).astype(float)
  return _result(centers, weights)

def extract_mediancut(img, k=5, seed=0):
  if not isinstance(img, Image.Image):
    img = Image.open(img)
  img = img.convert("RGB")
  img.thumbnail((64, 64), Image.Resampling.BOX)
  q = img.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
  pal = np.array(q.getpalette()[:k * 3]).reshape(-1, 3) / 255.0
  counts = np.bincount(np.asarray(q).ravel(), minlength=k)[:len(pal)].astype(float)
  keep = counts > 0
  return _result(rgb_to_oklab(pal[keep]), counts[keep])

def extract_salient_v2(img, k=5, seed=0, candidates=12, min_de=0.06):
  """
  1. 以 ( 1 + 彩度加成 + 中央加成 ) 為像素權重做 K-means, 取 candidates 個候選群。
     中央加成很弱, 只為了讓主體略優於邊角背景。
  2. 每群分數 = 面積^0.6 × ( 1 + 2 × 群彩度 ); 面積取次方讓小而鮮豔的點綴色有機會入選。
  3. 依分數貪婪挑選, 與已選色 OKLab 距離 < min_de 的跳過 ( 避免近似色、重複陰影 );
     不足 k 色時放寬門檻再補, 所以刻意的單色/低飽和圖仍會得到低飽和色盤。
  回傳的 weights 是各色群的原始面積占比 ( 非分數 )。
  """
  rgb, pos = load_pixels(img)
  lab = rgb_to_oklab(rgb)
  c = chroma(lab)
  center = 1 - np.sqrt(((pos - 0.5) ** 2).sum(1)) / np.sqrt(0.5)
  pw = 1 + 1.5 * np.clip(c / 0.15, 0, 1) + 0.3 * center
  centers, labels = kmeans(lab, candidates, w=pw, seed=seed)
  area = np.bincount(labels, minlength=len(centers)).astype(float) / len(labels)
  score = area ** 0.6 * (1 + 2 * np.clip(chroma(centers) / 0.15, 0, 1))
  order = [i for i in np.argsort(-score) if area[i] > 0]
  chosen = []
  threshold = min_de
  while len(chosen) < min(k, len(order)):
    for i in order:
      if len(chosen) >= k:
        break
      if i in chosen:
        continue
      if all(np.linalg.norm(centers[i] - centers[j]) >= threshold for j in chosen):
        chosen.append(i)
    threshold /= 2
    if threshold < 1e-4:
      break
  # 未入選群的面積併入最近的入選色, 讓 weights 反映整張圖
  merged = area[chosen].copy()
  for i in order:
    if i not in chosen:
      j = int(np.argmin([np.linalg.norm(centers[i] - centers[s]) for s in chosen]))
      merged[j] += area[i]
  return _result(centers[chosen], merged)

EXTRACTORS = {
  "kmeans-v1": extract_kmeans_v1,
  "mediancut": extract_mediancut,
  "salient-v2": extract_salient_v2,
}

def extract(img, method="salient-v2", k=5, seed=0):
  r = EXTRACTORS[method](img, k=k, seed=seed)
  r["extractor_version"] = EXTRACTOR_VERSION[method]
  return r
