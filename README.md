# txt2pal

English | [中文](README.zh.md)

![txt2pal demo](img/screenshot.png)

A tiny text-to-palette model: give it a short English phrase and it returns 5 HEX colors, fully offline in the browser. Inference is plain JavaScript with no dependencies; the weights are 3.6 MB (fp16) and one inference takes about 0.1 ms.

Demo: https://loadingio.github.io/txt2pal/


## Usage

`dist/` contains the inference code and the model:

 - `dist/index.js` — inference code; exposes a global `txt2pal` in the browser and `module.exports` in Node
 - `dist/model/ldio-txt2pal-v1.json` — config, vocabulary and tensor offsets
 - `dist/model/ldio-txt2pal-v1.bin` — fp16 weights

Example:

    <script src="dist/index.js"></script>
    <script>
    txt2pal.load("dist/model/ldio-txt2pal-v1").then(function(m) {
      m.generate("quiet autumn morning in kyoto");   // ["#RRGGBB", ...] 5 colors
      m.generate("forest", {sample: true});          // sample by probability, for rerolls
      m.candidates("forest");                        // all 8 candidates [{palette, prob, chroma, score}]
    });
    </script>

`load` fetches `<base>.json` and `<base>.bin`.


## Model

 - Text encoding is fastText-style: words (frequency >= 2 in the training set) plus character 3–5 grams hashed into 8,192 buckets with FNV-1a, averaged over their embeddings. Unseen words still get a vector from their n-grams.
 - A 2-layer MLP (GELU, hidden 256) outputs 8 candidate palettes (5 OKLab colors each) and 8 probability logits.
 - Selection: score = probability × mean chroma^0.5. Picking by probability alone tends to choose a dull, grayish average palette.
 - About 1.81M parameters, exported as fp16.


## Training

 - Loss: each candidate is matched to the target palette order-invariantly (all 5! orderings, minimum squared distance).
 - Only the closest candidate is trained (winner-take-all), so candidates learn different plausible palettes instead of averaging into gray.
 - Plus 0.05 × the mean over all candidates so none stays idle, and 0.1 × cross-entropy so the probability head predicts the winner.
 - Train / val / test split 80 / 10 / 10, grouped by prompt so multiple images of one prompt never cross splits.
 - Metric: matched distance, the mean OKLab distance after optimal one-to-one matching. Lower is better.
 - Baselines: the mean training palette, and TF-IDF nearest-neighbor retrieval.

Test results of the current model `ldio-txt2pal-v1` (experiment name `mlp-v2-color5`, see `report.md`):

 - Overall: 0.138 (mean palette 0.170, nearest neighbor 0.148)
 - Prompts with explicit color words: 0.146 (nearest neighbor 0.157)
 - Doubling the model size did not help; the bottleneck is data and method.
 - Known weaknesses: color-word combinations (e.g. "navy and gold" lacks navy) and skin-tone words come out too dark and greenish.

Detailed results are in `report.md` and background research in `research.md` (both in Chinese).


## Data sources

 - DiffusionDB 2M (CC0) — Stable Diffusion images with their prompts; the first 110 parts, 110,000 images.
   - Palettes are extracted with the salient-v2 extractor: OKLab K-means weighted toward chroma and the image center, with a minimum distance between colors.
   - Prompt cleaning: cut "by <artist>", strip quality keywords, keep at most 3 segments.
   - NSFW data is kept so categories such as skin tones are not missing; the output is only a palette.
   - Images altered by the SD safety checker are mostly blurred, which barely affects the palette; they are kept and flagged `blurred`. 3 fully black images are excluded.
 - Explicit color data — 1,500 prompts containing color words (e.g. "neon pink and teal"), 2 palettes each from a local LLM (qwen3.5:35b), 2,997 in total, weighted 5× in training.
 - Local image generation (small, 300 images) — structured prompts rendered with a local image model and extracted, used for comparison with LLM palettes.

Final dataset: train 90,042, val 11,110, test 11,405. Raw data and extracted results are not in the repo.


## Reproduce

Environment:

 - Python 3.13+ with uv: `uv sync`
 - Node.js: `npm install && npx fedep`
 - Color-word data and local image generation need Ollama (`127.0.0.1:11434`) and a local image gateway; training on DiffusionDB alone does not.

Data and training:

    # DiffusionDB: metadata and parts 1–110 (~600 MB / 1,000 images each), extract palettes
    uv run src/ddb.py meta
    uv run src/ddb.py part $(seq 1 110) --workers 26
    uv run src/ddb.py status

    # explicit color data (needs Ollama)
    uv run src/color_prompts.py -n 1500
    uv run src/llm_palette.py --prompts data/out/prompts-color.jsonl --out data/out/llm-color.jsonl --samples 2

    # local image generation and LLM comparison (optional)
    uv run src/prompts_gen.py -n 100
    uv run src/local_gen.py gen
    uv run src/llm_palette.py --samples 2

    # build the dataset and train; color data repeated 4 more times (5× total)
    uv run src/build_dataset.py
    grep '"source": "llm-color"' data/out/dataset/train.jsonl > data/out/dataset/train-color.jsonl
    C=data/out/dataset/train-color.jsonl
    uv run src/train.py --name ldio-txt2pal-v1 --epochs 25 --extra $C $C $C $C

Training takes about 8 minutes on CPU. The model is written to `dist/model/<name>.{bin,json}`, the PyTorch checkpoint and results to `models/`. All data steps can be interrupted and resumed.


## Development

    npm start          # http://localhost:3091, demo and QA gallery (/qa/)

 - `src/` — data pipeline and training (Python)
   - `palette.py` — OKLab conversion and extractors (kmeans-v1, mediancut, salient-v2)
   - `prompt_clean.py` — DiffusionDB prompt cleaning
   - `ddb.py` — DiffusionDB download (resumable, sha256 manifest) and extraction
   - `color_prompts.py`, `prompts_gen.py`, `local_gen.py`, `llm_palette.py` — synthetic data
   - `build_dataset.py`, `train.py` — dataset, training, evaluation and export
   - `build_qa.py` — QA gallery data
 - `dist/` — inference code and model
 - `configs/` — prompt sampling dimensions and fixed QA prompts
 - `web/` — demo and QA gallery (pug + plain JS); GitHub Pages is built by `.github/workflows/pages.yml`
 - `data/schema.md` — data format
 - `context/project/` — spec, original plan and work logs


## License

Code is MIT licensed. The DiffusionDB training data is CC0.
