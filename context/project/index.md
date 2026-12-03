# txt2pal

可在瀏覽器離線執行的微型文字轉色盤模型 ( 輸入短文字 → 5 色 HEX ), 給 makecolor.cc / loading.io 使用。
訓練資料來自圖片色盤萃取 ( DiffusionDB + 本機生圖 ), 以 LLM 直接產生色盤作對照。


## 文件

 - `spec.md` — 目標規格與階段
 - `ref/20261203-tiny-text-to-palette.md` — 原始研究與實作計畫 ( 完整規劃, 規格以此為準 )
 - `logs/` — 工作記錄
 - 根目錄 `README.md` — 環境、指令與重現步驟
 - 根目錄 `research.md` — Phase A 調研: 參考專案、授權、資料來源
 - 根目錄 `report.md` — 各階段結果與下一步建議


## 本機依賴

 - 生圖: mssh image 閘道 `http://127.0.0.1:8913` ( `~/workspace/mssh/image`, 見其 README )。
   產生的圖也會出現在 imagelab 圖庫。閘道是共用的單一 GPU 佇列。
 - LLM: Ollama `127.0.0.1:11434`。
 - 網路不需限速 ( 見 network-throttle skill 的 local.md )。


## 開發慣例

 - Python ( 資料、訓練 ): `uv run src/<name>.py`。
 - 前端: `@zbryikt/template` + fedep, pug + stylus + 純 JS ( 不用 LiveScript )。`npm start` → http://localhost:3091
   ( 8080 已被本機 docker 服務佔用 )。
 - 大資料放 `data/raw`、`data/out`、`data/qa`, 均不進 git。
 - `data/raw/ddb` 是 symlink, 指向外接碟 `/Volumes/mac studio ext/llm/datasets/diffusiondb` ( DiffusionDB zip 與 metadata, 預設保留 )。
   外接碟沒掛載時下載與重新萃取會失敗; 已萃取的 `data/out/*.jsonl` 在內建碟, 不受影響。
