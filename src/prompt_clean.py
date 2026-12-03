"""把 DiffusionDB 的長提詞整理成較接近使用者輸入的短文字。

只做保守的刪減: 去掉藝術家 ( by X )、平台、畫質與渲染修飾詞, 保留前幾個語意片段。
色彩相關的詞 ( red、pastel、neon... ) 一律保留, 因為它們直接決定色盤。
原始提詞另存於 raw_prompt, 清理規則有版本號以利追溯。
"""
import re

CLEAN_VERSION = "clean-v3"

# 從此處截斷段落: 藝術家與風格出處 ( 前半段保留, 如 "chernobyl in the autumn by nekro" )
_CUT = re.compile(r"""(
  \bby\s+(?!(a|an|the|its|his|her|their|night|day|moonlight|sunlight|candlelight|firelight|water)\b)\w |
  \bin\s+the\s+style\s+of\b | \bstyle\s+of\b | \bart\s+by\b
)""", re.I | re.X)

# 整段刪除: 平台、常見藝術家名
_DROP_SEG = re.compile(r"""(
  artstation | deviantart | pixiv | behance | cgsociety | unsplash | flickr | instagram | \bfanart\b |
  \bwlop\b | \brutkowski\b | \bmucha\b | \bsakimichan\b | \bartgerm\b | \bross\s+tran\b | \bloish\b | \bbeeple\b |
  \bkim\s+jung\s+gi\b | \bgreg\b | \bmakoto\s+shinkawa\b
)""", re.I | re.X)

# 段落內移除: 畫質、渲染、鏡頭等修飾詞
_STRIP = re.compile(r"""(
  \btrending(\s+on)?\b | \bfeatured(\s+on)?\b | award[- ]winning | masterpiece | \bbest\s+quality\b | \bhigh\s+quality\b |
  \b\d+\s*k\b | \buhd\b | \bhdr\b | \bhd\b | high[- ]?res(olution)? | (highly|ultra|hyper|very|extremely)[- ]?detailed |
  \bultra\s+high\s+details?\b | \bintricate(\s+details?)?\b | \bdetailed\b | \bsharp\s+focus\b | \bbokeh\b |
  \boctane(\s+render)?\b | unreal\s+engine(\s+\d)? | \bvray\b | v-ray | \bredshift\b | \bblender\b | \bcgi\b | \b3d\s+render\b |
  \bf/\s*\d[\d.]* | \b\d[\d\s]*mm\b | \bdslr\b | \bcanon\b | \bnikon\b | \bsony\b | \bleica\b |
  \bconcept\s+art\b | \bdigital\s+(art|painting)\b | \bphoto-?realistic\b | \bhyper-?realistic\b | \brealistic\b |
  \bcinematic(\s+lighting)?\b | \bsmooth\b | \bsymmetr(y|ical)\b | \bcentered\b | \bwallpaper\b | \bmatte\s+painting\b | \bvery\s+coherent\b |
  \bray\s+tracing\b | \bcel\s+shading\b | \bue\s*\d\b | \b[23]\s*d\b | \bvolumetric(\s+lighting)?\b |
  --\w+(\s+\S+)? | !+
)""", re.I | re.X)

_STOP = {"in", "and", "of", "with", "the", "a", "an", "very coherent", "coherent"}

_SPLIT = re.compile(r"[,;|]+|\.\s+|\s+-\s+(?=\w+\s)")

def clean_prompt(p, max_segments=3, max_chars=120):
  p = re.sub(r"[\(\)\[\]\{\}]", " ", p or "")
  p = re.sub(r":\s*[\d.]+", " ", p)   # (word:1.2) 權重
  segs = []
  for s in _SPLIT.split(p):
    m = _CUT.search(s or "")
    if m:
      s = s[:m.start()]
    if not s or _DROP_SEG.search(s):
      continue
    s = _STRIP.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" .-_'\"")
    s = re.sub(r"\s+(in|and|of|with|the|a|an)$", "", s, flags=re.I)
    if len(s) < 2 or s.lower() in _STOP:
      continue
    segs.append(s)
    if len(segs) >= max_segments:
      break
  text = ", ".join(segs)
  if len(text) > max_chars:
    text = text[:max_chars].rsplit(" ", 1)[0]
  return text.lower()

if __name__ == "__main__":
  import sys
  for line in sys.stdin:
    print(clean_prompt(line.strip()))
