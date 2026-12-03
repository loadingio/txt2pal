# txt2pal

[English](README.md) | 中文

![txt2pal demo](img/screenshot.png)

微型文字轉色盤模型：輸入英文短文字，在瀏覽器離線輸出 5 色 HEX。推論是純 JS、無相依套件，模型權重 3.6 MB ( fp16 )，單次推論約 0.1 ms。

Demo：https://loadingio.github.io/txt2pal/


## 使用

`dist/` 下是可直接使用的推論程式與模型：

 - `dist/index.js` — 推論程式，瀏覽器下為全域 `txt2pal`，Node 下為 `module.exports`
 - `dist/model/ldio-txt2pal-v1.json` — 設定、詞彙表與權重索引
 - `dist/model/ldio-txt2pal-v1.bin` — fp16 權重

範例：

    <script src="dist/index.js"></script>
    <script>
    txt2pal.load("dist/model/ldio-txt2pal-v1").then(function(m) {
      m.generate("quiet autumn morning in kyoto");   // ["#RRGGBB", ...] 5 色
      m.generate("forest", {sample: true});          // 依機率抽一組, 用於重抽
      m.candidates("forest");                        // 全部 8 組候選 [{palette, prob, chroma, score}]
    });
    </script>

`load` 會讀取 `<base>.json` 與 `<base>.bin` 兩個檔案。


## 模型

 - 文字編碼採 fastText 式做法：單字 ( 訓練集詞頻 >= 2 ) 加上字元 3–5 gram ( FNV-1a 雜湊到 8,192 個 bucket )，取 embedding 平均。沒看過的字也能靠 n-gram 得到向量。
 - 之後接兩層 MLP ( GELU, hidden 256 )，輸出 8 組候選色盤 ( 每組 5 色，OKLab ) 與 8 個機率 logit。
 - 輸出選組：分數 = 機率 × 平均彩度^0.5。只看機率時，常選到灰濁的平均解。
 - 參數約 181 萬，匯出為 fp16。


## 訓練方式

 - Loss：每組候選先與目標做排列不變的配對 ( 窮舉 5! 種順序，取最小平方距離 )。
 - 只對最接近目標的那組計算 ( winner-take-all )，讓各組學到不同的合理色盤，避免平均成灰色。
 - 另加 0.05 倍全組平均，避免有組閒置；再加 0.1 倍 cross-entropy，讓機率頭預測哪組會勝出。
 - 資料依提詞分組切分 train / val / test ( 80 / 10 / 10 )，同一提詞的多張圖不會跨組。
 - 評估指標是配對距離：最佳一對一配對後的平均 OKLab 距離，越小越好。
 - baseline 有兩個：訓練集平均色盤，與 TF-IDF 最近鄰檢索。

目前模型 `ldio-txt2pal-v1` ( 實驗代號 `mlp-v2-color5`，見 `report.md` ) 在測試集上的結果：

 - 整體：0.138 ( 平均色盤 0.170，最近鄰 0.148 )
 - 含明確顏色詞的提詞：0.146 ( 最近鄰 0.157 )
 - 模型加大一倍沒有改善，目前瓶頸在資料與方法。
 - 已知弱點：顏色詞組合 ( 如 navy and gold 缺少藏青 )、膚色類詞偏暗偏綠。

各版本的詳細結果與分析見 `report.md`，調研見 `research.md`。


## 資料來源

 - DiffusionDB 2M ( CC0 ) — Stable Diffusion 生成圖與對應提詞，取前 110 包共 11 萬張。
   - 用 salient-v2 萃取器從圖片取 5 色：OKLab K-means，偏重彩度與畫面中心，並保持色彩間最小距離。
   - 提詞清理：切掉 "by <藝術家>"、移除畫質詞，最多保留 3 段。
   - 保留 NSFW 資料，避免膚色等類別缺資料；輸出只是色盤，不涉及內容生成。
   - SD safety checker 處理過的圖多為模糊，對色盤影響小，予以保留並標記 `blurred`；3 張純黑圖排除。
 - 明確顏色詞資料 — 1,500 個含顏色詞的提詞 ( 如 "neon pink and teal" )，由本機 LLM ( qwen3.5:35b ) 各產生 2 組色盤，共 2,997 組。訓練時加權 5 倍。
 - 本機生圖 ( 小量，300 張 ) — 結構化抽樣提詞，用本機圖像模型生成後萃取色盤，與 LLM 色盤對照。

處理後的資料集：train 90,042、val 11,110、test 11,405 筆。原始資料與萃取結果不放進 repo。


## 重現

環境：

 - Python 3.13+ 與 uv：`uv sync`
 - Node.js：`npm install && npx fedep`
 - 顏色詞資料與本機生圖需要 Ollama ( `127.0.0.1:11434` ) 與生圖閘道；只用 DiffusionDB 訓練則不需要。

資料與訓練：

    # DiffusionDB: metadata 與第 1–110 包 ( 每包約 600 MB / 1,000 張 ), 萃取色盤
    uv run src/ddb.py meta
    uv run src/ddb.py part $(seq 1 110) --workers 26
    uv run src/ddb.py status

    # 明確顏色詞資料 ( 需 Ollama )
    uv run src/color_prompts.py -n 1500
    uv run src/llm_palette.py --prompts data/out/prompts-color.jsonl --out data/out/llm-color.jsonl --samples 2

    # 本機生圖與 LLM 對照 ( 選用 )
    uv run src/prompts_gen.py -n 100
    uv run src/local_gen.py gen
    uv run src/llm_palette.py --samples 2

    # 建資料集並訓練, 顏色詞資料額外重複 4 次 ( 共 5 倍 )
    uv run src/build_dataset.py
    grep '"source": "llm-color"' data/out/dataset/train.jsonl > data/out/dataset/train-color.jsonl
    C=data/out/dataset/train-color.jsonl
    uv run src/train.py --name ldio-txt2pal-v1 --epochs 25 --extra $C $C $C $C

訓練在 CPU 上約 8 分鐘。模型輸出到 `dist/model/<name>.{bin,json}`，PyTorch checkpoint 與結果到 `models/`。資料步驟都可中斷後續跑。


## 開發

    npm start          # http://localhost:3091, demo 與 QA gallery ( /qa/ )

 - `src/` — 資料管線與訓練 ( Python )
   - `palette.py` — OKLab 轉換與萃取器 ( kmeans-v1、mediancut、salient-v2 )
   - `prompt_clean.py` — DiffusionDB 提詞清理
   - `ddb.py` — DiffusionDB 下載 ( 續傳、sha256 manifest ) 與萃取
   - `color_prompts.py`、`prompts_gen.py`、`local_gen.py`、`llm_palette.py` — 合成資料
   - `build_dataset.py`、`train.py` — 資料集與訓練、評估、匯出
   - `build_qa.py` — QA gallery 資料
 - `dist/` — 推論程式與模型
 - `configs/` — 提詞抽樣維度與固定 QA 測試詞
 - `web/` — demo 與 QA gallery ( pug + 純 JS )，GitHub Pages 由 `.github/workflows/pages.yml` 建置
 - `data/schema.md` — 資料格式
 - `context/project/` — 規格、原始計畫與工作記錄


## 授權

程式碼採 MIT 授權。訓練資料 DiffusionDB 為 CC0。
