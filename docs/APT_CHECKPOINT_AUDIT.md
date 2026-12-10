# APT 57M／1B 檢查點診斷與學習率對照

## 先查什麼

先並排評估 **57M stage1 終點、1B stage1 終點、1B ft430 終點**。第一對控制訓練階段、固定輸入與評分方法，但不控制資料暴露歷史、架構或學習率。第二對控制模型尺寸，用來看後續階段有沒有放大問題，不是同一個 stage1 的時間序列。有 57M 微調終點可加為第四組。原始 1B 8k 權重若找不到，不能從兩個終點還原反彈起始的 logits。

§3.2 的 4.77 → 6.04 是 **1B stage1 固定探針**。共享嵌入的 588 → 630 是 **從 stage1 終點到 ft430 終點**，不能拿這兩個範數宣稱已解釋 stage1 的反轉。地形工具的現採資料和 §5 的生成評分又是不同母體。§3.2 記錄的回升約在 9k–11k，早於 11k 的 h0 輸出連線，因此不應先把那條連線當作起因。這些是訓練文件的觀察，不是本次實測。

原始碼有一個可直接檢驗的評估風險。APT 自生成注意力的門控呼叫 `query.mean(dim=1)`，會讀整段序列，再把門值用於每個位置。即使注意力有因果遮罩，前段 logits 仍可能受到後綴或 QuickCook 對齊填充影響。固定探針 CE 可能因此和只有前綴的生成結果不一致。這項觀察不等於它真的造成 1B 訓練失敗，必須看實際權重、後綴測試和干預差值。

## 1. 安裝與最小自測

依賴 PyTorch 2.2+、`tokenizers`、`matplotlib` 和 APT-Transformer checkout。無需下載訓練集，也不必安裝完整訓練依賴才可執行預設診斷。GPU 執行請使用可辨識 RTX 4070 的 CUDA 版 PyTorch。從任何目錄執行，指定 `--repo` 即可。

```bash
git clone https://github.com/chen0430tw/APT-Transformer.git
cd APT-Transformer
python -m pip install tokenizers matplotlib
python -m py_compile tools/diagnostics/apt_checkpoint_diagnose.py
python tools/diagnostics/apt_checkpoint_diagnose.py --repo . --self-test --out ./apt_smoke
```

最低驗證已在 **PyTorch 2.8.0+cpu**、主分支 commit `9160138fbfda11915e3010bd7835d1239208fa24` 通過。自測會造兩個小 APT 檢查點（舊權重配置＋MoE、decoder-only 權重配置），並驗證嚴格還原、混合包裝前綴、權重共享、原生探針 CE、分塊輸出投影、協變消融、後綴干預、非有限值計數、日誌匯入與繪圖。`--self-test` 不會讀真實檢查點或執行訓練。自測輸出的數值是合成資料，不能用來判斷 1B。

## 2. RTX 4070 的首輪比較

`eval.jsonl` 放未參與訓練的固定中英文段落和少量同義的問答／對話格式。下方只是格式範例。每行一筆，`id` 不重複，`group` 可用來分報。簡單的文本行用相鄰 token 算 next-token CE。若提供 `prompt` 和 `completion`，只評分答案，且空白或其他分隔符要一併處理。若 BPE 把兩邊合併到分詞不再是前綴，腳本會報錯，請調整分隔符或明確提供 token ID。

```jsonl
{"id":"en-01","group":"en","text":"The same field notes were copied into three separate notebooks. In the evening, the team compared their measurements."}
{"id":"zh-01","group":"zh","text":"午後山區開始下雨，觀測員將儀器收進工具箱，並在回程途中記下溪水上升的時間。"}
{"id":"qa-01","group":"qa","prompt":"问题: 中国的首都是哪里？ -> 答案:","completion":" 北京"}
{"id":"chat-01","group":"chat","prompt":"用户：中国的首都是哪里？\n助手：","completion":" 北京"}
```

`frequency.jsonl` 是獨立、夠大的 `{"text":"…"}` 語料樣本，建議從鎖定版本的 stage1 中英資料混合另取樣本。不要用 token ID 大小猜詞頻，也不要以生成結果反過來定義高頻。未提供時腳本會用固定評估目標的頻率並留下提示。另可用 `--prompts-jsonl` 傳入 `{"id":"題號","prompt":"提示"}`，測原始續寫、問答及對話的同一道題。

```bash
# 把以下值換成實際路徑，57M 用 §3.1 stage1 的權重
CK57=/path/to/57m_stage1_checkpoint.pt
CK1=.temp/checkpoints/run1b/stage1_step50000.pt
CKF=.temp/checkpoints/run1b/ft430_step3000.pt
LOGS=.temp/checkpoints/run1b/run1b_logs.tgz
TOK=/path/to/the_shared_tokenizer.json

python tools/diagnostics/apt_checkpoint_diagnose.py --repo . \
  --ckpt "57M_s1=$CK57" --ckpt "1B_s1=$CK1" --ckpt "1B_ft=$CKF" --baseline 57M_s1 \
  --tokenizer "$TOK" --eval-jsonl eval.jsonl --frequency-jsonl frequency.jsonl \
  --logs "$LOGS" --device cuda --amp bf16 --weights-dtype saved \
  --micro-batch 1 --max-seq 128 --max-samples 32 --logit-chunk 16 \
  --variants stock,output-off,auto-off --out audit_4070
```

若沒有獨立詞頻檔或日誌包，就省略對應參數。由同一份 tokenizer 對所有模型編碼。**詞表大小相同不是 ID 映射相同的證據**。先比對原始 57M 與 1B tokenizer 檔案的 SHA-256，如雜湊不同，應再逐項核對詞表、特殊 ID 和前後處理，確認可比再用這支腳本。可加 `--hash-checkpoints` 檢查兩個 1B 檔名對應的 SHA-256 前綴是否為 §3.2 記錄的 `56cd0df7` 與 `ba041c06`。

診斷只同時放一份模型，不建優化器、不反傳。CPU 建結構後以 `mmap`／`assign=True` 讀權重，再搬上 GPU。儲存權重若為 FP32，1B 約 **3.88 GiB 純參數**，不是顯存實測峰值。BF16 autocast 關閉權重快取，且用少量位置分塊做詞表投影，CE 統計使用 FP32。若顯存仍緊，先加 `--generate 0 --logit-chunk 4`，再視需要降低普通審計的 `--max-seq`。最後才改 `--weights-dtype bf16`，它會改變運算與執行用權重精度，應在輸出中視為另一條實驗。精簡 CPU 後備用 `--device cpu --amp off --generate 0`。本地沒裝 CUDA 的自測不能代替 RTX 4070 實測，實際峰值以 manifest 中的 allocated／reserved 為準，兩者都不含其他程序或驅動的開銷。CPU 建模暫需約一份模型大小的 RAM，再加記憶體映射與執行餘裕。`--no-mmap` 只用於不支援映射的舊式未壓縮檔，會增加 RAM。原生 `.pt.gz` 請先以本機工具解成 `.pt`。

## 3. 復算歷史四批探針

先判斷 `run1b_logs.tgz` 是否另存了原始探針張量。QuickCook **標準**檢查點沒有保存探針，協變控制器只在記憶體保留開頭四個已 collate 批次，日誌通常只有損失及反思證據。沒有當時的批次或能證明完全一致的資料流重播，就只做固定新審計，不能宣稱重現 4.77／6.04。8k 只有日誌時不能補做其模型評估。

若確有批次，依原順序把每條序列寫一行，保留原本的 padding、`-100`、下一 token 已對齊的 labels，並以 `batch_id` 保持四個原始批次邊界。**不要再次 shift**，不要把 pad 欄從歷史張量刪掉。格式如下，數字僅示意。

```jsonl
{"id":"b0-r0","batch_id":"b0","group":"stage1_probe","input_ids":[11,22,33,0],"labels":[22,33,44,-100]}
```

```bash
python tools/diagnostics/apt_checkpoint_diagnose.py --repo . \
  --ckpt "1B_s1=$CK1" --tokenizer "$TOK" --eval-jsonl original_stage1_probe.jsonl \
  --exact-probe --device cuda --amp bf16 --micro-batch 8 --max-seq 1024 \
  --native-head --variants stock --prefix-checks 0 --generate 0 --no-activations \
  --logs "$LOGS" --out audit_original_probe
```

`--exact-probe` 啟用倉庫的探針模式，檢查不截斷、不抽樣、使用明確 labels，但無法替你證明 JSONL 的來源正確。CE 是所有未忽略 token 的交叉熵總和除以 token 數，不加 MoE 輔助損失，不傳作為 collate 副產品的 attention mask，符合讀過的 QuickCook 探針流程。若原生整批投影超出 4070 餘裕，可去掉 `--native-head`，再把 `--micro-batch` 降到 1 或 2。不同顯卡、CUDA 後端、分塊和 micro-batch 可能造成尾數差，不做位元級保證。若原始探針長度大於 57M 模型的上下文上限，**不要**把 57M 加進這次復算。另用 §2 的共同短輸入比較。

## 4. 怎麼讀輸出

| 檔案 | 該看什麼 |
|---|---|
| `manifest.json` | 原始 commit、輸入雜湊、架構和結構、特殊 ID、保存的 LR／scheduler 證據及 CUDA 峰值。如 optimizer state 缺失，不以空欄推算實際峰值 LR |
| `summary.csv/.png`、`groups.csv`、`samples.csv`、`paired_deltas.csv` | 同樣本 CE、熵、中心化 logit 標準差、top-k 質量及高頻質量。成對差值是當前減參考，非有限位置會被明示並禁止不完整配對 |
| `reference_tokens.csv`、`argmax_tokens.csv`、`embedding_rows.csv` | 獨立詞頻前 N、模型 argmax 分布及高頻詞的嵌入向量範數。一起看預測集中度、真實標籤高頻占比與標點／特殊符號 |
| `activations.csv/.png` | 各層輸入輸出、注意力、前饋網路、Q/K/V 投影及歸一化前後 RMS。最終 norm 的輸入能定位輸出連線的影響。Q/K 是投影尺度，不是實際 attention score 或 post-RoPE 統計 |
| `weights.csv`、`weight_groups.csv`、`weights.png` | 保存精度的重量範數，以分塊 FP64 累加並去除 tied head 的重複計數。跨寬度優先比 RMS，同尺寸時間對照再比 L2 |
| `covariance_links.csv`、`covariance_events.csv`、`training_log.csv`、`archive_logs.png` | 活躍 mask、係數、輸出行與 pending 狀態。日誌按原成員路徑及階段內 step 比對，不拼成跨階段同源曲線。有些日誌可能只記平滑顯示 loss |
| `prefix_checks.csv`、`generation.csv` | 同前綴原生與分塊投影差異、截短／替換後綴差值，以及同提示詞的 raw argmax 和倉庫 Greedy。這不是 §5 的整套留出評分 |

- **先排除評估流程。** 若 `stock_vs_chunk` 差值已足以翻轉 argmax 或顯著改變同一 target 的 NLL，用 `--native-head` 重跑。若 `replace_suffix_same_length` 的差值遠大於該數值底噪，且 `auto-off` 後大幅縮小，支持有前綴不一致的自生成分支效應。若仍不縮小，要查其他跨時間聚合或執行後端。原始完整序列的 CE／perplexity 不能直接宣稱是嚴格因果。倉庫 Greedy 會遮 pad／unk，raw argmax 不會，兩者都不開採樣或重複懲罰。兩個 decode 都崩潰，才更支持不只是提示或特殊 token 設定。§5 評估腳本目前未入庫，要用本地評估原件重核 prompt、BOS/EOS、停止策略和評分器。
- **找高頻塌縮。** 若 1B 的中心化 logit 標準差、top-1 機率和預測高頻質量一起升高，位置熵、argmax 多樣性和生成多樣性降低，同時 CE 變差，才支持過度集中。用 `ce_half_logits` 看溫度 2 對 CE 的影響。這不會改變 argmax，也不能修復學錯的排序。若只是全局嵌入 L2 上升，不能據此斷言 logits 飽和。
- **查協變是放大器還是主因。** `output-off` 暫遮最終輸出行的非對角線，`all-offdiag-off` 暫遮所有跨層非對角線，兩者均保留**已訓練**的對角係數。消融不改檔、不重訓，也不把 MoE 恢復成 dense。可以比較同一權重上 final-norm 輸入、CE、熵和生成差值。如果 manifest 顯示該變體改動數為 0，這只是空操作對照。消融改善表示該連線可能影響當前退化，不能推回它必然造成 9k 的起始反彈。
- **合理解讀數值異常。** CSV 全列 nonfinite 行數與元素數，統計僅對完整有限的 logits 行。只要模型比較中有 nonfinite，不應把省略這些位置後的 CE 當作可比。沒有 NaN/Inf 也不排除有限值不穩、範數漂移、壓精度或學習率問題。

## 5. 後續 LR 實驗，不啟動長訓練

**主實驗從零開始**。1B 同一初始化、資料順序與 probe 配置，對比 `3e-4`（歷史對照）、`1.5e-4`、`1e-4`。保持 d2048、24 層、16 頭、1024 長度、有效 batch 32（每步名義 32768 token）、相同 tokenizer、相同資料快照與順序、同 seed、AdamW 和梯度裁剪。保留 §3.2 的協變設定 `--covariance --cov-no-upcycle --cov-probe-micro-batch 8`，先只改 LR。留專屬、定稿的外部驗證集，不用同一批反思資料選出最後勝者。先跑一個 matched seed，再用第二個 seed 重驗保留的臂。

**停止上限與排程長度分離。** 當前 QuickCook 讓 `--max-steps` 同時決定訓練長度和 cosine 排程，warmup 為總步數的 10%（至少 100 步）。設定 10k／12k 會把歷史 5k warmup 改成 1k／1.2k，不能當作復現。建議在**專用實驗 checkout** 保留 `--max-steps 50000`，另加 12k 停止上限。實作上僅把標準訓練迴圈的兩個 `self.max_steps` break 判斷改用獨立的 stop-step，維持 `total_steps` 交給原本 scheduler，並保留迴圈後最終保存。未做分離前，可在 12k 檢查點完成原子保存後由操作端停掉程序，不應讓訓練無人監看跑到 50k。5000 步只覆蓋到歷史 warmup 結束，不能排除 9k 後的反彈。先保留 5k、8k、10k、12k 點，邊界結果才延到 15k。QuickCook 預設只保留最新檢查點，要另行複製或在實驗 checkout 調整保留策略。

```bash
# 供大顯存訓練機。先接好獨立的 12k 停止上限，再逐臂執行。
# 用 run_1b.sh 核對資料快照、資料旗標、seed、編譯和硬體設定。
LR=1.5e-4  # 另兩臂分別設為 3e-4、1e-4
python -m apt.trainops.scripts.pretrain_quickcook \
  --stage 1 --model-arch apt --d-model 2048 --num-heads 16 --num-layers 24 \
  --max-seq-len 1024 --batch-size 32 --gradient-accumulation 1 --no-distributed \
  --tokenizer-path "$TOK" --max-steps 50000 --lr "$LR" --save-interval 1000 \
  --covariance --cov-no-upcycle --cov-probe-micro-batch 8 \
  --output-dir "lr_screen_$LR"
```

**判定方式。** 每 500–1000 步記實際 LR、梯度裁剪前後範數、裁剪率和固定探針 CE；同時對外部驗證集記完整序列 CE，以及小樣本的只見前綴 CE、logit 標準差、熵、高頻質量與綁定嵌入 RMS。標記每次協變 apply／review／accept／rollback。先看高 LR 臂能否復現反彈，再比較 8k 到 12k 的斜率與 12k 的留出 CE。只有低 LR 臂在至少兩個 seed 減輕反彈，而且留出指標不劣於對照，才升級為主配方。必要時把 57M 和 1B 的分析按累積 token 規模對齊，不直接拿不同 batch 的 step 作比較。

若同 LR 有無重組的差異需要定位，做 **歷史 LR × 最佳候選 LR** 與 **正常重組 × 只訓練對角結構** 的 2×2。後者仍開協變、維持 dense／同樣保留四批探針，`--cov-warmup 50001 --cov-no-upcycle` 可在本 horizon 抑制拓撲提案，保留可訓練對角係數。這不是全關協變。若要固定對角為 1 又不改資料流，需額外凍結係數並保持相同批次保留策略。若各 LR 都顯著有前綴不一致，另做原門控 × 因果門控實驗，要保持同 LR，不與降 LR 同時首改。從 stage1 50k 終點用低 LR 續訓，只回答「能否救回」，不是起因的對照。

RTX 4070 12GB 是上述**推論診斷**的目標，不把它當成這個 1B 歷史配方的訓練對照機。若只能本地先試，57M 或小寬度只能驗證量測流程，不能替代 1B 結論。

## 對照的原始碼

- [訓練紀錄 §3.2 及 §5](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/docs/APT_TRAINING_STAGES.md#32-1b-协变一条龙-2026-12-07--08-vastai-b200--失败)
- [Checkpoint 載入與分詞器](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/trainops/checkpoints/checkpoint.py#L331)
- [QuickCook 模型工廠](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/trainops/scripts/pretrain_quickcook.py#L425) · [學習率排程](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/trainops/scripts/pretrain_quickcook.py#L3168)
- [協變還原](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/model/layers/covariance.py#L272) · [固定探針](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/model/layers/covariance.py#L381)
- [自生成門控](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/model/architectures/apt_model.py#L917) · [APT 原生貪心生成](https://github.com/chen0430tw/APT-Transformer/blob/9160138fbfda11915e3010bd7835d1239208fa24/apt/model/architectures/apt_model.py#L2084)
