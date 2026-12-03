# 規格

完整規劃見 `ref/20261203-tiny-text-to-palette.md`; 此處只記已確認的決策。


## 已確認 ( 2026-12-03 )

 - 輸入英文短文字, 輸出 5 色 HEX。資料 schema 保留 `lang` 欄位。
 - 推論以純 JS 實作 ( embedding + MLP 只需查表與數次矩陣乘法 ), 不引入 ONNX Runtime;
   改用 Transformer 時再評估。權重以自訂二進位格式 ( fp16 / int8 + header ) 載入。
 - 資料: DiffusionDB 2M ( 主要 ) + 本機生圖 ( 補主題 ) + LLM 直接產生色盤 ( 對照 )。
 - 本輪範圍做到 Phase B ( 資料管線 POC ), 不做 TB 級下載、不動既有網站、不用付費 API。


## 待決

 - 主要標籤用哪個萃取器 ( 目前 salient-v2, 明度範圍偏窄 )。
 - 本機生圖與 LLM 直接產生色盤的取捨 ( 成本差約 8 倍 )。
 - 衍生資料與權重的授權 ( 見 research.md )。
