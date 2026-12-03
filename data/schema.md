# 資料格式

所有輸出為 JSONL, 一行一筆, 放在 `data/out/` ( 不進 git )。顏色一律依 `weights` 由大到小排序。


## 共用欄位

 - `id` — 唯一 id, 前綴表示來源 ( `ddb-`、`local-`、`llm-` )
 - `source` — `diffusiondb-2m` / `local` / `llm`
 - `text` — 模型輸入文字 ( 清理或改寫後 )
 - `raw_prompt` — 原始提詞, 供追溯
 - `lang` — 語言, 目前皆為 `en`
 - `palette` — 5 個 HEX ( 主要萃取器 salient-v2 的結果 )
 - `weights` — 各色面積占比, 加總 1; LLM 來源為 null
 - `oklab` — 對應的 OKLab `[L, a, b]`
 - `extractor_version` — 萃取器版本, 如 `salient-v2.0`; LLM 來源為 null
 - `alt` — 其他萃取器結果 `{name: {palette, weights}}`, 供比較


## ddb.jsonl ( src/ddb.py )

另有 `part_id`、`image_name`、`seed`、`steps`、`cfg`、`sampler`、`width`、`height`、
`image_nsfw`、`prompt_nsfw`、`clean_version`、`qa_thumb`。

`text` 在建資料集時會以目前的 `prompt_clean.py` 重新計算, 存檔中的值以 `clean_version` 為準。
`image_nsfw == 2.0` 代表 SD 已將圖模糊化, 必須排除; 目前門檻為 `image_nsfw >= 0.5` 或 `prompt_nsfw >= 0.5` 皆排除。


## local.jsonl ( src/local_gen.py )

另有 `group_id` ( concept id, 切分資料集時以此分組 )、`pattern`、`style` ( photo / illustration / moodboard )、
`gen` ( model、mode、size、steps、seed、seconds、wall )、`image` ( 原圖路徑 )。


## llm.jsonl ( src/llm_palette.py )

另有 `group_id`、`gen` ( model、seed、seconds )。


## prompts.jsonl ( src/prompts_gen.py )

`concept_id`、`text`、`template_text`、`pattern`、`dims` ( 抽到的維度 )、`rewritten_by` ( LLM 模型或 null )。
