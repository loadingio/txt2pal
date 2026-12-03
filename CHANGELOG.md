## master

 - features:
   - 專案改名 txt2pal: 訓練程式放 src/, 推論程式與模型放 dist/, README 說明訓練方式與資料來源
   - GitHub Pages demo ( .github/workflows/pages.yml )
   - 模型對外名稱改為 ldio-txt2pal-v1 ( 實驗代號 mlp-v2-color5 ); README 分英文 ( README.md ) 與中文 ( README.zh.md ), 附 demo 截圖
   - demo 改版: 英文介面、置中、範例下拉選單、候選色盤卡片 ( 一排 3 個 )、複製與 makecolor 連結按鈕、背景依色盤最亮 / 最暗色漸層、預設色盤 ( ocean ) 先行顯示避免閃動、修正複製無效、骰子按鈕輪流載入 100 個範例提詞
   - Phase A 調研 ( research.md ): PaletteLab、DiffusionDB 等參考專案的權重、授權與資料
   - 色盤萃取: OKLab 轉換, kmeans-v1 / mediancut / salient-v2 三種萃取器
   - DiffusionDB 管線: 多 process 萃取、銳利度欄位、續傳下載、sha256 manifest、逐包萃取、狀態與錯誤日誌、提詞清理
   - 本地合成: 結構化提詞抽樣 ( 可選 LLM 改寫 )、呼叫本機生圖閘道、尺寸 / 模式 benchmark
   - LLM 直接產生色盤對照組
   - 資料集建置 ( 分組切分, 保留 NSFW, 模糊圖標 blurred ) 與 mlp-v1 訓練 ( fastText 式 + 多頭 winner-take-all )
   - mlp-v2: 10 萬筆 DiffusionDB + 明確顏色詞 LLM 資料 ( color_prompts.py ), 推論改以機率 × 彩度選組
   - DiffusionDB zip 預設保留, 新增 fetch 指令; 原始資料放外接碟 ( symlink )
   - 純 JS 推論 ( dist/index.js, 全域 txt2pal ) 與 demo 頁 ( web/src/pug/index.pug )
   - QA gallery ( web/src/pug/qa ): 縮圖、提詞、萃取器並列、色盤指標與跨來源配對距離
