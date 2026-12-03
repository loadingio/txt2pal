# Tiny Text-to-Palette：微型色盤生成模型研究與實作計畫

## 1. 目標與背景

為 makecolor.cc / loading.io 建立可在瀏覽器離線執行的文字轉色盤模型。使用者輸入單字、短句或抽象概念，模型輸出 3–8 個 HEX 色碼（第一版固定 5 色），同一輸入可生成多種合理配色。訓練階段使用大型教師模型，部署階段不需呼叫 LLM、圖像生成 API 或後端推論。

長期目標是建立可重複使用的微型專家模型生產流程，而不只是單一色盤工具。

### 目標規格（待實測）

- 模型權重：優先 1–5 MB；若品質不足，放寬至 20 MB。
- 執行：瀏覽器，ONNX Runtime Web / WASM / 純 JS，按需下載及快取。
- 暖機後推論：桌面端以 10 ms 為探索目標，另量測手機與首次載入。
- 第一版先以英文為主，再評估中文、日文及混合語言。
- 輸出結構化數據而非逐 token 生成 HEX；以 OKLab 表示顏色，再轉 sRGB/HEX。
- 使用既有 Mac Studio M3 Ultra 256GB、本地 LLM 與圖像模型進行實驗。

## 2. 核心構想：合成資料與廣義知識蒸餾

大型圖像模型已學習文字、物件、情緒、風格與色彩之間的關係。可利用其生成圖像作為中介，將部分視覺色彩知識轉移到小型模型。嚴格來說，這是合成資料監督學習／廣義知識蒸餾，而非必然使用教師 logits 的傳統蒸餾。

```mermaid
flowchart TD
  A[本地 LLM 生成結構化隨機提詞] --> B[本地圖像模型低解析度生圖]
  C[DiffusionDB 現成圖片與提詞] --> D[色盤萃取與品質篩選]
  B --> D
  E[LLM 直接生成色盤：對照組] --> F[Text-Palette Dataset]
  D --> F
  F --> G[微型文字編碼器與色盤生成器]
  G --> H[量化與瀏覽器部署]
```

不必從零生產全部圖片。優先利用公開圖庫驗證資料處理及訓練流程，再以本地生成補足欠缺主題。也應比較 LLM 直接產生色盤的成本與品質，不預設圖像蒸餾一定較優。

## 3. 相關研究與現有專案

以下為先前討論中的候選參考；本文件未重新下載或驗證各專案現行版本、授權及權重大小。Agent 應先查閱原始 README、論文與 model card。

| 專案 | 關聯 | 連結 |
|---|---|---|
| Text2Colors (2018) | 文字轉色盤生成模型；約 10,183 組人工整理配對 | https://hjbahng.github.io/Text2Colors/ |
| Text2Palette (2021) | 文字搜尋圖片、萃取色盤並分群 | https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2021.18559 |
| Matt DesLauriers (2022) | Stable Diffusion 生圖後萃取六色 | https://arstechnica.com/information-technology/2022/09/artist-uses-ai-to-extract-color-palettes-from-text-descriptions/ |
| txt2palette | Stable Diffusion WebUI 擴充，使用 Pylette 萃取色盤 | https://github.com/1ort/txt2palette |
| CyberAgent text2palette (2023) | Crello 設計資料、文字條件色盤生成及補全 | https://github.com/CyberAgentAILab/text2palette |
| PaletteLab | 最接近目標的文字轉色盤專案；先前查得約 98,863 組配對、CLIP encoder、conditional Transformer decoder、Hungarian matching loss | https://github.com/hcmok/palettelab |
| PaletteLab Demo | 可用於比較輸出品質 | https://huggingface.co/spaces/oako/palettelab |
| DiffusionDB | 大量現成 AI 圖片、prompt 與生成參數 | https://github.com/poloclub/diffusiondb |

PaletteLab 應優先研究：實際權重及 tokenizer 大小、訓練腳本、資料可得性、授權、推論架構、量化可能性。若可直接縮小或替換 encoder，優先考慮重用，不必重造整套架構。先前討論指出其程式碼可能為 MIT、權重已公開但訓練資料未公開，均需再次確認。

目前尚未確認有公開專案完整採用「大量圖像生成合成資料 → 色盤萃取 → 幾 MB 的瀏覽器模型」全部步驟；不代表沒有先例或具備研究新穎性。

## 4. DiffusionDB 資料來源

- GitHub: https://github.com/poloclub/diffusiondb
- Hugging Face: https://huggingface.co/datasets/poloclub/diffusiondb

先前討論所引用的規模估計：

| 項目 | 2M | Large |
|---|---:|---:|
| 圖片 | 200 萬 | 1,400 萬 |
| 不重複提詞 | 約 150 萬 | 約 180 萬 |
| 容量 | 約 1.6 TB | 約 6.5 TB |
| 格式 | PNG | Lossless WebP |
| 分包 | 2,000 | 14,000 |

每包約 1,000 張。實際版本、大小、路徑及資料集 CC0 授權應由 Agent 先核對官方說明；CC0 不代表所有生成內容均無第三方權利或個資問題。

以 Large 平均約 464 KB/張、萃取後每筆 300 bytes、60 Mbps 理想下載速率估算：

| 圖片數 | 下載量 | 萃取後資料 | 理想下載時間 |
|---:|---:|---:|---:|
| 1 萬 | 4.64 GB | 3 MB | 10.3 分鐘 |
| 10 萬 | 46.4 GB | 30 MB | 1.72 小時 |
| 100 萬 | 464 GB | 300 MB | 17.2 小時 |
| 1,400 萬 | 6.5 TB | 4.2 GB | 約 10 天 |

不要一次下載全庫。先讀 metadata，選取樣本，再逐包下載、萃取、驗證、刪除暫存。保留少量原始圖作 QA。注意下載限速、磁碟峰值、重試與解壓縮成本。2M 版本可能有較高的獨立提詞比例；選擇版本時須兼顧語意涵蓋、重複樣本及每張下載成本。

DiffusionDB 的限制：提詞偏長且常包含藝術家名稱、風格修飾、畫質詞；存在重複、敏感內容、模型偏誤及語意不一致。需清理並保留原始提詞以供追溯。不能把去掉的色彩關鍵詞或語意差異視為等價。

## 5. 本地合成資料

### 提詞策略

以結構化隨機抽樣取代任由 LLM 自由生成，維度包括物件、自然場景、情緒、季節、時間、文化、設計風格、產業、抽象概念、明暗、飽和度等。

例：forest、dreamy forest、quiet autumn morning in Kyoto、trustworthy healthcare brand、cyberpunk Tokyo、孤獨的冬夜。

- 包含單字、短詞、複合概念、明確顏色要求及抽象描述。
- 同一概念用不同 seed 產生多張圖，保留合理的色盤多樣性。
- 對同一提詞產生語意等價的改寫與翻譯，避免訓練測試洩漏；翻譯或改寫若改變色彩語意則不得沿用標籤。
- 比較寫實照片、扁平插畫、抽象 moodboard 三種生成風格，保留 style metadata。

### 生圖設定

比較 128、256、384 px 及模型支援的原生尺寸；使用最低有效步數、固定可追溯 seed。過低解析度可能不符合模型訓練分布。以語意及色彩品質而非圖像細節作取捨。

現有 Moss Image 兩步約 10 秒/張為先前測試基準；低解析度是否能達到 1–3 秒尚未驗證。9,000 張若每張 3 秒約 7.5 小時；10 秒則約 25 小時。先 benchmark 再大量生成。

## 6. 色盤萃取

基準：下採樣、sRGB 轉 OKLab、K-means 聚類 5 色，轉回 sRGB/HEX；測試 median cut 或其他 quantization 作對照。

改進版：

- 同時考慮像素比例、色彩飽和度、感知距離、空間顯著性。
- 先取較多候選群，再挑選主色、輔色、點綴色，保留面積小但語意重要的顏色（如綠色森林中的紅色小屋）。
- 避免近似色重複、過量陰影色與灰色，但不要強行排除刻意的單色／低飽和色盤。
- 處理透明度、背景、色域映射；固定演算法版本與隨機種子。
- 比較純面積加權與顯著性加權，不把美感規則硬套到每個場景。

### 建議資料格式（JSONL）

```json
{"id":"sample-001","text":"nostalgic summer in Italy","raw_prompt":"nostalgic summer in Italy","palette":["#E4B363","#D97553","#F4E6C8","#809B79","#527C96"],"weights":[0.30,0.25,0.20,0.15,0.10],"source":"local","seed":42,"style":"illustration","extractor_version":"v1","group_id":"concept-001"}
```

實際資料可另存 OKLab、原始圖片 ID、模型版本、授權來源及品質指標。大量資料可用 Parquet；JSONL 便於第一版開發。每筆 200–300 bytes 僅是粗估，完整 metadata 會增加容量。

## 7. 模型架構與規模

| 架構 | 目標規模（未實測） | 用途 |
|---|---:|---|
| 關鍵字字典＋配色演算法 | 100 KB–1 MB | 基準、已知詞彙 |
| Word/subword embedding＋MLP | 1–5 MB | 短詞、基本語意組合 |
| 微型 Transformer | 5–20 MB | 更複雜短句與修飾詞 |
| 小型預訓練 encoder＋色盤 head | 20–100 MB | 更廣泛語意，可能超過部署預算 |

第一版可採 20,000 詞 × 64 維 embedding，pooling 後接 MLP 64→128→128→15。總計 1,306,767 個參數，FP32 約 5.23 MB、FP16 約 2.61 MB、INT8 約 1.31 MB（不含詞彙表、tokenizer、量化 metadata 與 runtime）。這只是容量估算，並非品質保證。

關鍵問題：固定 MSE 對多種合理色盤容易產生平均化、灰濁的結果；色盤本身無固定排列順序。比較以下方案：

- 固定排序（如主色比例），先做最簡單可重現 baseline。
- Hungarian matching 或其他 permutation-invariant loss。
- Conditional latent variable / mixture density / conditional VAE 等可學習多模態分布的架構；單純增加隨機向量但使用單一 MSE 不保證多樣性。
- 語意檢索＋候選色盤取樣與傳統配色演算法，作為不訓練神經網路的對照。

AI 負責語意與候選配色，傳統演算法可選擇性負責色域、對比與協調。不要將通用美感評分當成唯一目標。

## 8. 延伸：微型專家模型庫（Micro Expert Models）

這與 MoE 的條件運算思想有關，但不等同於典型 token-level MoE。獨立模型按任務載入較接近 Model Routing；共用 encoder 加任務專用 heads 則較接近 Shared Backbone + Task-specific Heads / multi-task learning。

```mermaid
flowchart TD
  A[User Prompt] --> B[Shared Text Encoder]
  B --> C[Semantic Embedding]
  C --> D[Palette Head]
  C --> E[Gradient Head]
  C --> F[Animation Head]
  C --> G[Typography Head]
  C --> H[Other Task Heads]
```

假設 encoder 5 MB、每 head 0.5 MB：10/50/100/1000 個 head 分別約 10/30/55/505 MB，單一任務只需載入約 5.5 MB（不含 runtime）。能否共用 encoder 取決於其語意表達能力與任務需求。

候選模型：Text2Palette、Text2Gradient、Text2Animation、Text2Pattern、Text2Layout、Text2Typography、Text2Chart、Text2Easing、Text2Shadow、Text2Theme。優先輸出可驗證的結構化參數，如 CSS design tokens、Bézier 曲線、漸層 stop、圖表設定等。

長期可建立教師模型 → 自動生成樣本 → 程式化驗證 → 學生模型訓練 → 量化 → 前端部署的共用工廠。圖像模型可供色彩及空間構圖資料；LLM 可供 JSON、CSS、動畫等結構化資料。需各自定義品質評估，不假設所有任務都能用 0.5 MB head 解決。

## 9. Agent 實作順序與交付項目

以下為建議執行指令；先完成小型 POC，不要直接啟動 TB 級下載或數萬張生圖。不得擅自變更既有網站、部署公開服務或使用付費 API。

### Phase A — 調研與基準

- 核對所有相關專案、權重、授權、依賴與可商用性，尤其 PaletteLab、DiffusionDB 及本地教師模型的生成資料訓練權利。
- 盤點本機已有的模型、推論介面、磁碟可用空間；不假設安裝路徑。
- 測試 PaletteLab 是否可運行，記錄輸出品質與模型實際大小。
- 建立可重現 repo、環境與 README。可使用 Python 訓練／萃取，JS/TS 用於前端；依現有環境選擇。

### Phase B — 資料管線 POC

- 先取 1 個 DiffusionDB 分包或等量樣本，驗證 metadata 與圖片對應。
- 實作 resumable downloader、色盤萃取、JSONL/Parquet 儲存、checksum、去重、處理狀態與錯誤日誌。
- 生成約 100 組本地提詞，少量測試不同尺寸、步數、風格與 seed；記錄每張耗時、萃取結果及失敗率。
- 建立簡單 HTML QA gallery：原圖、提詞、色盤、來源及權重並列。
- 比較萃取演算法及 LLM 直接產生色盤 baseline。

### Phase C — 訓練與比較

- 先以 1 萬筆驗證 end-to-end；品質及成本合理後擴至 10 萬筆，再視情況至 100 萬筆。
- 本地合成可用 3,000 組 × 3 張（9,000 張）作第二階段探索，而非一開始的必要條件。
- 建立字典/檢索 baseline 與 embedding+MLP baseline，再測多模態生成及 pretrained encoder。
- 依原始 prompt／概念群組／近重複樣本切 train、validation、test，避免改寫或同 seed 家族跨集合造成洩漏。
- 固定一組人工 QA 測試提詞，涵蓋已知詞、未見組合、明確顏色、抽象情緒及不同語言。
- 量測語意符合度（人工或獨立評估器）、感知色差（如 matching 後 OKLab 距離）、色盤多樣性、重複色比例、色域有效率、人工偏好。避免僅以與單一標準色盤的距離判定好壞。

### Phase D — 部署驗證

- 匯出 ONNX 或其他合適格式，測試 FP32/FP16/INT8 的品質差異及 runtime 支援。
- 建立純前端 demo，可輸入文字、重抽色盤、複製 HEX。
- 記錄權重、tokenizer、runtime、總首次下載大小、冷啟動、暖機推論 p50/p95、峰值記憶體及行動端表現。
- 確認推論階段無網路 API 請求；按需載入與快取可獨立測試。

### 建議交付

- `README.md`：環境、指令、重現步驟及研究結論。
- `research.md`：參考專案、授權、資料來源與比較。
- `scripts/`：下載、提詞生成、萃取、資料整理、訓練、評估、匯出腳本。
- `configs/`：可重現的實驗設定。
- `data/`：小型範例、schema、manifest；大資料與暫存勿直接放 Git。
- `models/`：baseline 與量化模型（大型權重另行管理）。
- `demo/`：離線前端色盤生成及 QA gallery。
- `report.md`：各方案品質、模型大小、訓練/生成時間、失敗案例及下一步建議。

## 10. 尚待確認的決策

- 是否能透過 PaletteLab 直接精簡模型，比自訓更有效？
- 公開圖庫與本地合成資料哪一種更能滿足商業設計色盤需求？
- 模型大小限制是否包含 tokenizer/runtime？建議分別報告。
- 多語言是否有必要在第一版支援？建議英文先行，但資料 schema 保留語言欄位。
- 是否有權公開衍生資料集、權重或商用？逐一審查來源授權。
- 最終是否適合獨立開源發布，取決於品質、授權與相對現有方法的實際優勢。

本文件整理先前討論，另補充 POC 階段、資料切分、品質衡量及安全的執行邊界，作為本地 Agent 的建議工作規格。所有容量、速度與模型效果目標均非新實測結果。
