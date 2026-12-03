# Phase A 桌面研究：tiny text-to-palette model

調查日期：2026-12-03。資料來源以 GitHub API / raw README、Hugging Face API（`/api/models`、`/api/datasets`、`/api/spaces`）、arXiv API 為主。檔案大小皆取自 HF API 的 LFS size 或 GitHub tree API（bytes）。沒有下載任何大檔；PaletteLab 權重只用 HTTP Range 讀取 safetensors header（約 38 KB）來計算參數量。無法確認的項目標示為 **未驗證**。

---

## 1. PaletteLab

來源：
- Code：https://github.com/hcmok/palettelab（最後 push：2026-07-21；初始 commit 2025-12-31）
- Weights：https://huggingface.co/oako/palettelab
- Demo Space：https://huggingface.co/spaces/oako/palettelab（Gradio 6.3.0，cpu-basic，狀態 RUNNING）

### 1.1 授權

| 項目 | 授權 | 依據 |
|---|---|---|
| 程式碼 | MIT（"Copyright (c) 2025 HC Mok"） | GitHub `LICENSE`、repo API `license.spdx_id = MIT` |
| 權重 `oako/palettelab` | MIT | HF model card YAML `license: mit`（README 只有 21 bytes，沒有其他說明） |
| Space | MIT | Space cardData `license: mit` |
| 內含的 CLIP 權重（openai/clip-vit-base-patch16） | OpenAI CLIP repo 為 MIT；**但** HF model card 寫明「Any deployed use case of the model - whether commercial or not - is currently out of scope」 | https://github.com/openai/CLIP 、https://huggingface.co/openai/clip-vit-base-patch16 |

結論：PaletteLab 程式碼和權重在名義上都是 MIT，可以商用。不過權重裡約 71% 的參數是 OpenAI CLIP text encoder，而 CLIP model card 有「不建議部署」的 out-of-scope 聲明。這不是授權條款，但要列為需確認的風險。訓練資料沒有公開，來源只寫「multiple online sources」，因此資料本身的權利狀態 **未驗證**。

### 1.2 權重檔案與大小

HF `oako/palettelab` 的檔案清單：

| 檔案 | 大小 (bytes) |
|---|---|
| `.gitattributes` | 1,519 |
| `README.md` | 21 |
| `model.safetensors` | **355,204,500**（約 355 MB，全部為 F32） |

我用 Range request 讀取 safetensors header 並解析，共 322 個 tensor，全為 F32。參數分佈如下：

| 模組 | 參數數 |
|---|---|
| `clip_text`（完整 CLIP ViT-B/16 text tower） | 63,165,952 |
| `decoder`（6 層 TransformerDecoder） | 25,224,192 |
| `text_proj` | 263,680 |
| `z_proj` | 67,072 |
| `position_embed`（sinusoidal buffer 128×512） | 65,536 |
| `color_embed` / `start_embed` / `head_l` / `head_ab` | 3,072 / 512 / 513 / 1,026 |
| **合計** | **88,791,555** |

另外，Space 本身不含權重。它在啟動時用 `hf_hub_download(repo_id="oako/palettelab", filename="model.safetensors")` 下載權重（`utils/link_utils.py`）。tokenizer 從 `openai/clip-vit-base-patch16` 另外下載，該 repo 的 `tokenizer.json` 為 2,224,003 bytes，`vocab.json` 為 961,143 bytes，`merges.txt` 為 524,619 bytes。

### 1.3 架構（`models/model.py`、`configs/config.yaml`）

- Text encoder：`transformers.CLIPTextModel` 搭配 `openai/clip-vit-base-patch16`，`tokenizer_input_length: 77`。除了 `layer.11`（最後一層）以外全部凍結。輸出取 `last_hidden_state`（512 維，每個 token 一個向量），不是 pooled 向量。
- `text_proj`：Linear(512→512) + GELU + LayerNorm + Dropout。
- Palette decoder：`nn.TransformerDecoder`，`d_model 512`、`n_layers 6`、`n_heads 8`、`dim_ff 2048`、`dropout 0.2`、`max_seq_len 128`。採 autoregressive 生成，以 learned BOS 開頭，加上 sinusoidal positional encoding，並以 cross-attention 讀取 CLIP token features。
- Color 表示法為 normalized CIELAB。`color_embed` 是 MLP(3→512)。輸出頭 `head_l` 用 sigmoid 產生 L，`head_ab` 用 tanh 產生 a、b。
- Stochasticity 有兩個來源。一是 z ~ N(0, I)（`d_z 128`）經 `z_proj` 後加到 decoder 每一步的輸入。二是推論時對每個顏色加高斯噪音（`stochastic_output_noise_std 0.03`）。訓練時另有 noisy teacher forcing（0.02）。設定 `deterministic=True` 可關閉這些隨機性。
- 可產生 1–10 色（Gradio slider），預設 5 色。

### 1.4 Loss

`train.py` 中 `loss = 1.0 * MSE + 0.5 * Hungarian`。

**重要發現**：`compute_hungarian_loss` 先把 cost matrix `.cpu().detach().numpy()`，再用 `scipy.optimize.linear_sum_assignment` 算出結果，最後以 `torch.tensor(hungarian_losses)` 包回 tensor。這個值和計算圖完全斷開，**對梯度沒有貢獻**。因此實際上只有依序比對的 MSE（order-dependent）在訓練模型，Hungarian 項只是記錄用的 metric。如果我們自己訓練，應改用可微分的寫法：先算出 matching index，再用 torch 對 matched pairs 計算 loss。

其他超參數：AdamW，lr 2e-5，weight_decay 0.03，batch 32，20 epochs，學習率先 linear warmup 5000 步，再接 CosineAnnealingWarmRestarts。`logs/logs.csv` 顯示 val_total 最低值 0.167605 出現在 epoch 11，即 README 說的發佈版本。

### 1.5 訓練資料

- README 寫的是「curated from multiple online sources in January 2026」。作者用 dwyl/english-words 濾掉罕見字後剩 **98,863 組 text-palette pairs**，約 95% 為 5 色。README 明言 **「The training dataset is not released.」**
- `analysis/analyze_dataset.ipynb` 的輸出顯示調色盤色數分佈為：5 色 93,665 筆（94.74%）、4 色 4,362 筆、3 色 543 筆、2 色 140 筆、6–8 色合計 153 筆。檔名為 `text-palette-dataset.jsonl`，每筆格式為 `{"text": ..., "palette": [hex...]}`。
- 具體來源網站與授權：**未驗證**（repo 沒有寫）。從規模和 5 色比例推測可能爬自 Coolors、ColourLovers 一類網站，但這只是推測，沒有證據。

### 1.6 推論程式

- `gradio_app/app.py`：載入權重，執行 `model.generate(text, palette_size, deterministic)`，把 LAB 轉回 HEX 後輸出 HTML 和 JSON。
- `inference/run.ipynb`、`inference/test_prompts.py`：用於 notebook 推論和批次測試 prompt。
- 依賴套件：torch、transformers 4.57.3、scikit-image（LAB 轉換）、scipy、omegaconf、gradio 6.3.0。

### 1.7 能否縮小或蒸餾

- 355 MB 的權重裡，CLIP text tower 占 63M 參數（約 253 MB fp32），decoder 占 25M（約 101 MB fp32）。兩者都遠超 1–5 MB 的目標。
- 可行的作法是把 PaletteLab 當 teacher：
  1. 用 PaletteLab（`deterministic=True`，或取多個 z 樣本）對大量短文字產生 palette，當作 pseudo-label 或 soft target。權重為 MIT，名義上允許這樣用。
  2. Student 端把 CLIP 換成小型 text encoder，例如 hashed n-gram 或 word embedding bag（以 4–16k 詞彙、64–128 維、int8 計算約 0.5–2 MB），或從 CLIP 蒸餾出 token-level 小 embedding。decoder 則縮到 1–2 層、d_model 64–128，或直接改成一次輸出 5×3 的 MLP head。
  3. Teacher 品質本身有上限。README 自己承認有「some palettes are not aesthetically pleasing and contain highly similar colors」，也處理不好組合語意和否定句。
- 直接剪枝或量化 PaletteLab：int8 後大約 89 MB，仍然太大。真正的瓶頸是 CLIP。保留 CLIP 再裁層的空間有限，不建議走這條路。
- 資料集重用：資料未公開，**無法重用**。只能透過 teacher 輸出間接取得它的知識。

### 1.8 可否商用

程式碼和權重是 MIT，可以商用。風險有兩項：(a) 內嵌 CLIP 權重的 model card 寫著「deployed use out of scope」；(b) 訓練資料來源不明，用它的輸出做蒸餾時，權利鏈無法追溯。正式商用前應請法務確認，這裡不做法律判斷。

---

## 2. DiffusionDB

來源：
- GitHub：https://github.com/poloclub/diffusiondb（code license **MIT**，Copyright (c) 2022 Jay Wang 等人）
- HF：https://huggingface.co/datasets/poloclub/diffusiondb（card `license: cc0-1.0`，最後更新 2024-01-22，共 16,006 個檔案）
- Paper：arXiv 2210.14896
- Datasheet：https://github.com/poloclub/diffusiondb/blob/main/datasheet.md

### 2.1 授權

- 資料集：**CC0 1.0**。dataset card 原文為：「The DiffusionDB dataset is available under the CC0 1.0 License. The Python code in this repository is available under the MIT License.」
- datasheet 補充說明：「All images in this dataset have a CC0 1.0 License and follows the Stability AI's Terms of Use」。它引用 Stable Diffusion Discord 規則：「Feel free to use images from DreamStudio Beta and the Stable Diffusion beta Discord service for anything, including commercial purposes.」也就是說，除了 CC0 之外，資料集還附帶一層 Stability AI Terms of Use 的說明，這部分建議法務確認。

### 2.2 兩個子集

| 子集 | 圖數 | unique prompts | 官方標示大小 | 實測 HF zip 總和 | 圖片目錄 | metadata |
|---|---|---|---|---|---|---|
| DiffusionDB 2M | 2M | 1.5M | 1.6 TB | 1,242.2 GB（2,000 個 zip） | `images/` | `metadata.parquet` |
| DiffusionDB Large | 14M | 1.8M | 6.5 TB | 6,496.1 GB（14,000 個 zip） | `diffusiondb-large-part-1/`（part-000001~010000）、`diffusiondb-large-part-2/`（part-010001~014000） | `metadata-large.parquet` |

- 2M 為 PNG 格式，Large 為 lossless WebP。Large 是 2M 的 superset。
- 每個 part 裝 1,000 張圖，外加一個同名 JSON（如 `part-000001.json`），記錄 image filename 到 prompt 與參數的對應。

### 2.3 檔案 URL 與大小

URL 格式（`resolve/main`）：

    https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata.parquet
    https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata-large.parquet
    https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/images/part-000001.zip            (2M: 000001–002000)
    https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/diffusiondb-large-part-1/part-000001.zip  (Large: 000001–010000)
    https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/diffusiondb-large-part-2/part-010001.zip  (Large: 010001–014000)

| 檔案 | 大小 (bytes) |
|---|---|
| `metadata.parquet` | **194,548,652**（約 195 MB；HEAD 的 `x-linked-size` 也確認為此值） |
| `metadata-large.parquet` | **824,655,226**（約 825 MB） |
| `images/part-000001.zip`（2M） | **632,762,470**（約 633 MB） |
| `images/part-002000.zip` | 634,731,039 |
| 2M 每個 part 統計 | min 497,295,347 / avg 621,102,011 / max 1,019,543,737 |
| `diffusiondb-large-part-1/part-000001.zip`（Large） | **527,750,267**（約 528 MB） |
| `diffusiondb-large-part-2/part-010001.zip` | 516,600,997 |
| Large 每個 part 統計 | min 323,454,236 / avg 464,003,611 / max 810,275,024 |

換算：2M 每張圖約 0.62 MB（PNG），Large 每張約 0.46 MB（WebP）。如果只想取得約 9k 張圖，下載 9 個 Large part（約 4.2 GB）或 9 個 2M part（約 5.6 GB）即可。

### 2.4 metadata 欄位

`metadata.parquet` 的 shape 為 (2,000,000, 13)，`metadata-large.parquet` 為 (14,000,000, 13)，兩者 schema 相同：

| 欄位 | 型別 | 說明 |
|---|---|---|
| `image_name` | string | UUID 檔名 |
| `prompt` | string | 提詞 |
| `part_id` | uint16 | 所在 part 編號 |
| `seed` | uint32 | |
| `step` | uint16 | |
| `cfg` | float32 | guidance scale |
| `sampler` | uint8 | 1 ddim、2 plms、3 k_euler、4 k_euler_ancestral、5 k_heun、6 k_dpm_2、7 k_dpm_2_ancestral、8 k_lms、9 others |
| `width` / `height` | uint16 | |
| `user_name` | string | Discord ID 的 SHA256；"deleted_account"；None 表示二次爬取時已刪除 |
| `timestamp` | timestamp | UTC；重複圖可能不準 |
| `image_nsfw` | float32 | LAION-SAFETY 給出的分數 0–1；**2.0 表示已被 SD 的 NSFW filter 模糊化**（這類圖必須排除，否則萃取出的色盤是模糊圖的顏色） |
| `prompt_nsfw` | float32 | Detoxify 的 max(toxicity, sexual_explicit) |

每個 part 的 JSON 有更精簡的 key：`p`（prompt）、`se`（seed）、`c`（cfg）、`st`（steps）、`sa`（sampler 字串）。

注意：Large 的目錄示意圖中，`part-010001` 底下的 JSON 寫成 `part-000001.json`，看起來是 README 筆誤。官方說明是「The JSON file in a sub-folder has the same name as the sub-folder」，實際檔名以解壓結果為準（**未驗證**）。

另外，HF loader（`diffusiondb.py`）預先定義了 `2m_random_1k`、`large_random_1k`、`*_first_*` 等 subset，適合小量試驗。

### 2.5 已知注意事項

- 所有圖片都來自官方 Stable Diffusion Discord。訊息生成於 **2022 年 8 月**，爬取時間為 2022-10-18～24，資料集於 2022-10-25 發佈。卡片和 datasheet 都只寫「Stable Diffusion」，沒有寫出確切 checkpoint 版本，推測為 SD beta / v1.x，**確切版本未驗證**。
- NSFW：SD 內建的 filter 不完美，官方建議使用者自訂 `image_nsfw` / `prompt_nsfw` 的門檻。
- Prompt 偏長，常加藝術家名、畫質詞（如 "trending on artstation"），也包含非英文；使用者群偏 AI art 早期玩家。
- 官方提供 Google Form 下架機制，datasheet 寫「will update the dataset bimonthly」。如需可重現性，建議 pin 住 HF revision。

---

## 3. 其他參考

### 3.1 Text2Colors（Bahng et al., ECCV 2018）
- https://github.com/awesome-davian/Text2Colors，MIT（2018 年後無更新）。論文：arXiv 1804.04128。
- 架構為 TPN（text→palette，seq2seq GRU + conditional GAN）加上 PCN（palette-based colorization）。
- **Palette-and-Text (PAT)** 資料集：10,183 組 text 對 5 色 palette，含 4,312 個 unique words。README 只要求研究使用時引用論文，**沒有獨立的資料授權聲明**。repo 的 MIT 是否涵蓋資料，**未驗證**。原始資料放在 Google Drive（`install_pre.sh`，id `1CtYnsTASXFZZ4RCJXZaxEWvybz_4AMa4`）。palette 原始來源（例如是否來自 ColourLovers）**未驗證**。
- 方便的取得方式：CyberAgentAILab/text2palette repo 已附 PAT 的 train/val/test CSV，分別為 2,228,597 / 278,735 / 280,995 bytes，約 8,147 / 1,018 / 1,018 行。欄位為 `text_input`（token list）、`palette`（RGB）、`palette_lab`、`palette_lab_reorder`。例如：`['it','is','cold'] → 5 RGB`。

### 3.2 CyberAgentAILab/text2palette（Qiu et al., ACM MM 2023，arXiv 2308.04118）
- https://github.com/CyberAgentAILab/text2palette，**MIT**。
- 模型是 multimodal masked color model：以 self-attention 建模顏色之間的關係，以 cross-attention 讀取 CLIP text embedding（預先算好的 512 維）。顏色採 LAB 量化到 16 bins 的 vocabulary。
- 分兩個任務：
  - full palette generation：使用 PAT 資料。repo 已附 TF SavedModel，`variables.data` 約 28.0 MB，不含 CLIP。
  - palette completion：使用 Crello 資料。repo 附了從 Crello 萃取的色盤 CSV，train 為 47,361,902 bytes，欄位包含 image/svg/text colors、Google Vision image labels、text contents。
- Crello 資料集授權：**CDLA-Permissive-2.0**，但卡片另外要求使用者同意 VistaCreate License Agreements，且說明發佈者「do not own the copyrights of the original design templates」。HF 版本為 `cyberagent/crello`（`license: cdla-permissive-2.0`）。
- 部分資料的 image labels 來自 google-cloud-vision。

### 3.3 txt2palette（1ort）
- https://github.com/1ort/txt2palette，**沒有 LICENSE**（GitHub API license = null），最後更新 2022-11。
- 它是 AUTOMATIC1111 webui 的 script：先跑 txt2img，再用 KMeans 等方法萃取色盤，核心程式改自 Pylette（MIT）。
- 方法和我們的資料管線相同，但沒有授權，**不可直接重用程式碼**，只能參考作法。

### 3.4 Matt DesLauriers
- Gist：https://gist.github.com/mattdesl/314037a8cf1002c6c42766b478b339a0（"colour palette from text prompt using Stable Diffusion"），推文：https://twitter.com/mattdesl/status/1569457645182152705（2022-09）。
- 作法：在 prompt 後面固定附加 `", photograph, hd hq 8k 4k, canon, leica, 35mm, octane render"`，用 SD **v1.4**（`sd-v1-4.ckpt`，512×512，50 steps，scale 7）生成一張圖，再以 `gifenc` 的 `quantize(pixels, 5)` 取 5 色。不涉及任何模型訓練。
- gist 本身沒有標示授權（**未驗證**）；`gifenc` 為 MIT（https://github.com/mattdesl/gifenc）。
- 意義：這就是「文字→生成圖→量化取色」的 teacher pipeline 原型，和本專案的資料生成方式一致。

### 3.5 較新的工作與 HF 上的 palette 資料集（2023–2026）

論文：
- ColorGPT（arXiv 2508.08987，2025）：用 LLM 做 vector graphic 的顏色推薦，包含 full palette generation from text。資料與授權 **未驗證**。
- Exploring Palette based Color Guidance in Diffusion Models（arXiv 2508.08754，2025）：自建 palette-text-image 資料集，是否公開 **未驗證**。
- Music2Palette（arXiv 2507.04758，ACM MM 2025）：music→palette，MuCED 資料集共 2,634 組。不是文字輸入。
- Prompt2Color（Computers & Graphics，2025）：只看到期刊頁面，**未驗證**。
- 其他：Word2Color（TVCG，Stony Brook）、NL2Color（圖表配色），都只有搜尋結果，**未細讀**。

HF datasets（API 搜尋 "palette" 等關鍵字；只讀 metadata 和小檔）：

| Dataset | 授權 | 內容 / 規模 | 可用性評估 |
|---|---|---|---|
| `huggingface-projects/color-palettes-sd` | cc-by-4.0 | 2,714 筆。來自 HF 的 SD 色盤 Space，每筆有 prompt 加上多張圖各自的 5 色 HEX（`data.json` 1.9 MB） | **與本專案同類（text→SD 圖→5 色）**，可直接當驗證集或補充資料 |
| `1aurent/unsplash-lite-palette` | other（Unsplash terms） | 約 25k 張 Unsplash Lite 照片，有 `ai_description` 和 1–8 色 palettes（okolors 萃取），parquet 4.2 MB | 自然語言描述配上真實照片色盤。**依 Unsplash TERMS，有使用限制，需逐條確認** |
| `palettevault/color-palettes` | cc0-1.0 | 10,000 組 **4 色**，名稱和 tags 都是演算法生成（卡片自承「generated, not collected」） | 只適合當配色美學的 prior 或 tag 資料，不適合當 text→palette 的監督資料 |
| `fadhilakbar/color-palettes-dataset` | cc-by-4.0 | 10,000 筆 **單色**（Name, Hex, color family），例如 "A Dime a Dozen,#D3DDE4" | 可擴充 color-name 詞彙。名稱看起來像油漆品牌色名，**來源未驗證** |
| `GabrielVidal/dalle-3-palette` | cc0-1.0 | 1,000 筆 DALL·E 3 圖、palette 圖、text，共約 1.78 GB | 量少、檔大、palette 存成圖片，價值低 |
| `danielritchie/cinematic-mood-palette` | cc-by-4.0 | 約 80 組情緒對電影配色 | 太小，可做 eval prompt |
| `Hatman/plot-palette-100k` | apache-2.0 | 名稱看似 palette，**內容未驗證** | — |

沒有找到公開、授權乾淨、規模達 10 萬級的 Coolors 或 ColourLovers 衍生 text-palette 資料集。ColourLovers 的 API 和 CC 授權狀態 **未驗證**。

---

## 4. 本地生成圖片（MOSS-Image、Mage-Flow）的授權待查事項

只列出需要確認的項目，不做法律判斷。HF API 上查到的 license tag 如下：
- `OpenMOSS-Team/MOSS-Image-Base`、`OpenMOSS-Team/MOSS-Image-SFT`、`Comfy-Org/MOSS-Image`：tag 為 `apache-2.0`
- `natalie5/Mage-Flow`（以及 -Base、-Turbo、-Edit 系列）、`Comfy-Org/Mage-Flow`：tag 為 `mit`

需逐項確認：
1. 實際使用的 checkpoint 是哪一個 repo、哪一個 revision，以及它的 LICENSE 全文。HF tag 可能和 repo 內 LICENSE 或 model card 的附加條款不一致；Comfy-Org 的打包版也要和原始版本比對。
2. Model card 中是否另有 acceptable use policy、輸出用途限制，或「不得用輸出訓練其他模型」之類的條款。
3. 這些模型內部的 text encoder、VAE（例如 LLM / T5 / CLIP 元件）各自的授權，是否有傳遞到輸出的使用限制。
4. 生成時使用的 prompt 來源（例如 DiffusionDB 的 CC0 prompt）是否帶有限制。
5. 輸出圖片和由圖片萃取出的 palette，在不同司法轄區的著作權狀態。這部分交給法務。
6. 第三方 LoRA 或微調版（例如 `mossloras/...`、各種 uncensored LoRA）不要混用，否則權利鏈會變複雜。

---

## 5. 建議

**重用或從頭建？**
建議自己建一個 tiny student 模型，不要直接精簡 PaletteLab。
- PaletteLab 有 88.8M 參數、355 MB，其中 71% 是 CLIP，縮到 1–5 MB 等於重寫 text 端。它的 decoder 對 5 色固定輸出來說也過度設計。
- 但可以借用 PaletteLab 的設計和程式：LAB 表示法、L 用 sigmoid 而 ab 用 tanh、z-noise 帶來多樣性、Hungarian matching。注意要修正 Hungarian 不可微分的問題。它也可以當 (a) baseline 和 (b) 輔助 teacher；權重為 MIT，但有 CLIP model card 的注意事項。
- 它的訓練資料不公開，**無法重用**。

**最有用的資料來源（依優先順序）：**
1. DiffusionDB（CC0）：用 `metadata.parquet`（195 MB）先篩 prompt，包括短 prompt、去除畫質詞和藝術家名、`image_nsfw < 門檻` 且 `≠ 2.0`、去重。之後只下載需要的 part。每個 part 約 0.5–0.6 GB，每 part 1,000 張。
2. 本地 MOSS-Image / Mage-Flow 生成圖：可完全控制 prompt 分佈（短詞、情緒、季節、品牌語彙），但授權需依第 4 節確認。
3. PAT（約 10k，由 text2palette repo 直接取得 CSV）：人工整理的 text→5 色資料，適合當 **held-out 評估集** 或微調。資料授權不明確，商用前要確認。
4. `huggingface-projects/color-palettes-sd`（CC-BY-4.0，2.7k）：和本專案做法同類，可當外部驗證集。
5. 色名資料（`fadhilakbar/color-palettes-dataset` 等）：可補強「直接色名」類 prompt。PaletteLab README 指出模型在這類 prompt 上表現最好，代表資料裡色名的訊號很強。

**意外發現：**
- PaletteLab 的 Hungarian loss 實際上 detach 了，對梯度沒有作用，所以它的模型主要靠依序 MSE 訓練。這可能就是它常出現「相近色」輸出的原因之一（推測）。
- PaletteLab 權重是完整的 F32，沒有發佈量化版，也沒有拆出 decoder-only 的權重。
- DiffusionDB 實際 zip 總量（2M 約 1.24 TB）比 README 寫的 1.6 TB 小；Large 約 6.50 TB，和 README 相符。
- DiffusionDB 的 `image_nsfw == 2.0` 代表圖已被模糊化。這類圖若不排除，會汙染色盤資料。
- DesLauriers 的作法（SD v1.4 加 gifenc 量化取 5 色）和 txt2palette 的作法都不訓練模型，等於本專案的 teacher pipeline。DiffusionDB 正好提供大量這類「已生成」的 SD v1.x 圖，可以省去生成成本。
