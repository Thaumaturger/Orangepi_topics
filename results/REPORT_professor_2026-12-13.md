# 進度報告：停用 NPU driver 之後的結果（11/21 – 12/14）

這份從停用 NPU driver（11/21）開始；在那之前的硬體、單板測試、i8mm batch 規則、跨板 pipeline 基本結果等，請見上次的報告。

數字皆為兩板實測；標「推算」的是由 model 或其他實測換算、尚未直接驗證。PP = pipeline parallelism，DP = data parallelism（每板各跑一份完整模型）。

---

## 1. 摘要

1. **停用 NPU driver 後每板多出 6 GB 可用記憶體**（25 → 31 GB）。DP 受益較大，PP / DP 的 capacity 倍數從 2.6–3.5 降為約 1.7；throughput 不變。
2. **PP 的價值是 KV cache capacity，不是 throughput。**
   - 換用新模型檔、split point 改為 31 之後：capacity 是 DP 的 **1.63–1.83 倍**。
   - Throughput PP 略低：short context 0.974 倍，long context 0.97–1.01 倍。
3. **Multi-turn 時，capacity 差變成「能不能讓所有對話同時進行」的差異。**
   - Slot 不夠時，沒有 admission control 的 DP 幾乎每輪都要 re-prefill 整段歷史，throughput 只剩約 1/3。PP 限制成同樣的 slot 數也一樣崩潰，所以原因是 slot 數，不是軟體實作。
   - DP 加上 admission control（超出 slot 的對話排隊）就不會崩潰，throughput 是 PP 的 0.87–0.91 倍（DP 用到記憶體上限每板 22 slots 時 0.90–0.91 倍）。代價是 8–38% 的對話要排隊 42–75 分鐘才開始；PP 讓所有對話同時進行。
4. **我們的 PP 比 llama.cpp 原生 RPC 快 4.3 倍**（32 users，28.29 vs 6.52 t/s）。
5. **Speculative decoding**（Gemma 4 官方 MTP draft model）放進 PP 後，1 / 2 / 4 users 快 1.73 / 1.55 / 1.21 倍，8 users 打平。DP 也能用，所以不改變 PP 與 DP 的關係。
6. **Per-layer profiling model** 用一次量測就能預測其他 split point：throughput 誤差 < 1%，capacity 與實測完全相同。
7. 我們請外部審閱（以 Gemini 模擬系統會議審稿）檢查方法，**更正了兩個舊結論**（第 10 節）。
8. **PP 的 prefill 排程改為剩餘 prompt 最短優先**（`-srpt`）：multi-turn 之後各輪 TTFT p99 縮短 11–48 倍，throughput 少 1–2%（第 11 節）。
9. **Grouped-query CPU attention kernel**：quantized KV 的 attention 每列 KV 只讀一次，輸出逐位元相同。4K long context decode throughput PP / DP 都 +23%（16.70 / 17.08 t/s），PP / DP 比不變（第 12 節）。

## 2. 停用 NPU driver（11/21 – 11/23）

### 2.1 做法

- 開機後約有 6.4 GB 記憶體不屬於任何 `/proc/meminfo` 類別：
  - NPU driver `aipu` 佔 6,176 MiB，卸載即釋放。
  - Camera ISP（`isp-daemon` 與 driver）另佔約 0.3 GB。
- 用 blacklist 擋 `aipu` 在重開機後無效：廠商的開機 service 用 `insmod` 直接載入，不經過 `modprobe`。改用自己寫的開機 service 卸載。
- 結果：每板可用記憶體從約 25 GB 增為 31 GB。

### 2.2 Capacity 變化

當時的模型檔與 split point 33；KV q8_0，保留 1 GB。箭頭左邊是停用前。

| 每人 context | DP（兩板合計） | PP | PP / DP |
| --- | --- | --- | --- |
| 1K | 20 → **46** | 51 → **75** | 2.6 → **1.63** |
| 4K | 16 → **36** | 41 → **60** | 2.6 → **1.67** |
| 8K | 12 → **28** | 32 → **47** | 2.7 → **1.68** |
| 32K | 4 → **12** | 14 → **21** | 3.5 → **1.75** |

- DP 受益比 PP 大：完整模型載入後原本只剩約 5–6 GB 給 KV cache，多出 6 GB 就超過一倍。PP 仍然較多，但優勢從 2.6–3.5 倍降為約 1.7 倍。KV f16 時倍數是 1.67–1.83。
- **Throughput 不變**：short context 32 users 25.17 / 25.16 t/s，停用前 25.10。
- **之後的比較都用停用 NPU 後的數字**，而且兩邊必須用同樣的設定。

### 2.3 Long context throughput（每人各自 4K prompt，KV q8_0）

| Users | PP | DP | PP / DP |
| --- | --- | --- | --- |
| 32 | 12.95 t/s | **13.37** t/s | 0.97 |
| 36（DP 上限） | 11.53 | **11.83** | 0.97 |
| 48 | 12.53 | 裝不下 | — |
| 60（PP 上限） | 11.69 | 裝不下 | — |

- **更正上次報告**：「long context 時 PP throughput 較高」只在 DP 因 NPU 佔用記憶體、只裝得下 16 users 時成立。停用 NPU 後，同人數時 DP 略快，PP 剩下的優勢是能裝更多人。
- 36 / 60 users 偏慢是 batch 大小的問題（每板 18 人、每批 30 人都不是 16 的倍數），兩種配置都一樣；之後依此選 micro-batch 分法（第 4 節）。

## 3. 模型與預設設定的變更

- **Token embedding 改為 Q4_0**（11/27）：原模型檔的 `token_embd`（同時是 output layer）是 Q8_0，其他權重是 Q4_0。改成 Q4_0 後：
  - 完整模型省 1.3 GB。
  - Short context 兩邊都快約 9%：PP 25.17 → 27.49 t/s，DP 每板 12.51 → 13.58 t/s。
  - 準確度：61 個位置中 60 個 top-1 相同、最大誤差 1.79，生成 32 / 32 token 相同。
- **Split point 改為 31**（12/03）：後段多了 output layer（vocabulary 26 萬），約等於 3.3 層的計算，所以後段少放層。31 在 long context、capacity、short context 三者綜合最好。
- **新的 capacity**（KV q8_0，每人 context 1K / 4K / 8K / 32K token，保留 1 GB）：

| 配置 | 1K | 4K | 8K | 32K |
| --- | --- | --- | --- | --- |
| DP（兩板合計） | 52 | 40 | 30 | 12 |
| PP（split point 31） | 85 | 67 | 52 | 22 |
| 倍數 | 1.63 | 1.68 | 1.73 | 1.83 |

  - 倍數取決於權重佔可用記憶體的比例。若換 64 GB 的板子，推算只剩約 1.2 倍。32K 的 1.83 倍有一部分來自兩板各自捨去小數。
  - `llama-server` 實際載入測試：DP 每板最多約 22 個 2304-token slot（第 8 節的 E4 用 20）。

## 4. Throughput

| 情境 | DP | PP | PP / DP |
| --- | --- | --- | --- |
| Short context，32 users（同工具、同 prompt，9 次平均） | 29.12 t/s | 28.37 t/s | **0.974** |
| Long context（每人各自 4K prompt），同為 32 users | 13.96 | 13.58 | 0.97 |
| Long context 坐滿：DP 40 users vs PP 64 users | 13.58 | 13.72 | 1.01，人數 1.6 倍 |
| 1 user、4K prompt 的 TTFT（空系統） | 單板 435.7 s | 257.8 s | PP 快 1.69 倍 |

- 每板在 batch 16 時已經 compute-bound，兩種方式都讓兩板同時工作，所以 throughput 相近。PP 略慢，是因為兩個 stage 無法完全平衡、加上 pipeline bubble，這是架構本身的成本。
- Long context 時，micro-batch 大小要是 16 的倍數：48 users 分 3 × 16 為 13.10 t/s，2 × 24 為 12.61，4 × 12 為 11.29。

## 5. 與 llama.cpp 原生 RPC 比較

node1 前 32 層 + node2 `ggml-rpc-server`，short context：

| Users | 1 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| RPC throughput（t/s） | 2.14 | 5.44 | 5.83 | 6.50 | 6.52 |

- RPC 32 users 只有單板（13.59 t/s）的 0.48 倍；我們的 PP 是 RPC 的 4.3 倍。
- 原因有兩個：
  - RPC 兩板依序執行，不重疊。
  - RPC backend 沒有 repack buffer，遠端權重用不到 i8mm 的 repacked GEMM。單板關掉 repack 也只剩約 4.2 t/s。
- 用「一半 repack + 一半不 repack、依序相加」推算，與實測差 ≤ 1.4%。

## 6. Continuous batching + chunked prefill

參考 Orca（OSDI'22）與 Sarathi-Serve（OSDI'24），在 `llama-pp-stage --serve` 實作。`mix48` 表示有人在 decode 時，每個 batch 最多夾帶 48 個 prompt token。

| 實驗 | 結果 |
| --- | --- |
| 48 users decode 中，來 1 個 4K prompt 的新 user | 不混合（先做完 prefill）：新 user TTFT 259.5 s，其他人全部停約 260 s。`mix48`：TTFT 334.0 s（+29%），其他人最長 token 間隔 13.7 s |
| Poisson 到達，每人 4K prompt + 生成 256 token | 每小時 17.7 人時超載：不混合時 decode 最長停 2,388 s，`mix48` 只停 9.1 s |

- Chunked prefill 不省計算量，只重新分配等待：mixed batch 只比分開做快 3–8%，因為板子在 batch 16 時已經 compute-bound。
- 推算可持續的負載約每小時 12–13 人（4K prompt）。

## 7. 參考論文的優化

| 項目 | 參考 | 結果 |
| --- | --- | --- |
| O1：PP + speculative decoding | PipeInfer（SC'24）、SpecPipe、PPSD；Gemma 4 MTP draft model | Draft model 只能放後段，同步執行，draft 長度 3 最好（驗證 1 + 3 = 4 token，剛好一組 i8mm GEMM）。1 / 2 / 4 / 8 users：2.20 → 3.80、4.02 → 6.25、6.26 → 7.58、10.99 → 10.97 t/s。同 prompt 的單板 `llama-server` acceptance rate 0.327，PP 0.326，實作等價。DP 也開 draft 時，PP 是 DP 的 0.81–0.87 倍 |
| O4：dynamic micro-batching | Sarathi-Serve | 依人數選 micro-batch 分法，讓每批是 16 或 4 的倍數。小測試快 1.18 倍；E4 只快 1.02–1.05 倍，因為 E4 有 51–63% 時間在 prefill，這個方法只加快 decode 時段 |
| O2：DP + KV cache 存檔換 slot | CachedAttention（USENIX ATC'24） | DP 48 個對話 throughput 1.69 → 4.36 t/s，不再崩潰。系統碟是 USB 2.0（寫 12.4 MB/s），每次存讀約 0.5 GB 會卡住 server。效果與較簡單的 admission control 相近 |
| O6：per-layer profiling 與 split point 預測 | EdgeShard、Jupiter（INFOCOM'25） | 一次量測預測其他 split point，throughput 誤差 < 1%，capacity 完全相同；預測單板 14.585 t/s，實測 14.581。每人 4K 時，10 層 full attention layer 約佔每步 40% 計算。4 stages 建議切在 [16, 31, 47]（推算） |

## 8. Multi-turn 實驗 E4

**負載**：每個對話 6 輪，第一輪 1000 token prompt，之後每輪 64 token 訊息 + 128 token 回覆，對話之間有思考時間。每個 slot 2304 token。PP 64 個 slot；DP 用 llama.cpp 官方 `llama-server`，每板 20 個 slot（記憶體上限），合計 40。

**48 個對話**（比 DP 的 slot 多 8 個）：

| 方式 | 之後各輪需 re-prefill | Makespan | Decode throughput | 第一輪 TTFT p90 | 每輪 latency 中位數 |
| --- | --- | --- | --- | --- | --- |
| PP，64 slots | 0% | **7,184 s** | **5.13 t/s** | **546 s** | 510 s |
| PP 限制 40 slots（ablation） | 99% | 23,844 s | 1.55 t/s | 577 s | 3,726 s |
| DP，無 admission control | 92% | 21,674 s | 1.69 t/s | 589 s | 3,612 s |
| DP + admission control（每板 20 slots） | 0% | 8,296 s | 4.44 t/s | 2,741 s（8 個對話排隊 42–51 分鐘） | **301 s** |
| DP + admission control（每板 22 slots，記憶體上限） | 0% | 7,911 s | 4.66 t/s | 521 s（4 個對話排隊 47–49 分鐘） | 353 s |
| DP + KV 存檔換 slot（O2） | 0% | 8,464 s | 4.36 t/s | 635 s | 712 s |

**64 個對話**（= PP 的 slot 數）：

| 方式 | 之後各輪需 re-prefill | Makespan | Decode throughput | 第一輪 TTFT p90 | 每輪 latency 中位數 |
| --- | --- | --- | --- | --- | --- |
| PP，64 slots | 0% | **8,966 s** | **5.48 t/s** | **1,292 s** | 729 s |
| DP，無 admission control | 99.6% | 6 小時只完成 330 / 384 輪 | 1.75 t/s | 1,213 s | 4,499 s |
| DP + admission control（每板 20 slots） | 0% | 9,803 s | 5.01 t/s | 4,148 s（24 個對話排隊 48–74 分鐘） | **311 s** |
| DP + admission control（每板 22 slots） | 0% | 9,977 s | 4.93 t/s | 4,141 s（20 個對話排隊 53–75 分鐘） | 366 s |

重複量測（48 個對話）：PP 7,184 → 7,177 s，DP + admission control 20 slots 8,296 → 8,281 s，差 0.1–0.2%。

**40 個對話**（DP 剛好坐得下）：DP 全面較好，每輪 latency 中位數 274 s vs PP 393–442 s，throughput 5.20 vs 4.53–4.77 t/s。

**解讀**：
- Slot 不夠時的崩潰是 slot 數造成的：PP 限制成 40 slots，一樣崩潰。
- DP 加 admission control 換到的是「已開始的對話比較快」，代價是「一部分對話要等將近一小時才能開始」。PP 則是「所有對話同時進行，但每個都稍慢」。
- 哪個比較好取決於應用：
  - 背景 agent、batch 式 multi-turn 處理，或需要同時開著很多對話：PP 較適合。
  - 對話少、要求單一對話速度：DP 較好。
- 每輪回覆要數分鐘，這個負載屬於背景 agent 或 batch 處理，不是即時聊天。
- `llama-server` 要能在這個模型上沿用 slot 的 KV cache，需要 `--ctx-checkpoints 0`（否則記憶體不足）加一行修正（sliding window 模型在歷史短於 1024 token 時會誤判要重算）。

## 9. 補充延遲指標

另外從現有 event log 算出 p95 / p99、每 token 時間（TPOT）與 makespan（`results/raw/serve/e4_latency_full_stats.txt`）。例如 40 個對話時：

- DP TPOT 中位數 2.15 s，PP 3.1–3.7 s。
- 之後各輪 TTFT p99：DP 25 s，PP 175–206 s。

## 10. 外部審閱與更正

把一份自足的報告交給 Gemini，請它以系統會議審稿標準檢查。重點意見與處理：

| 審閱意見 | 判斷 | 結果 |
| --- | --- | --- |
| 「Short context PP 比 DP 快 4.2%」與 per-layer profiling 推算矛盾 | **成立** | 重量 9 次（3 次重新載入）：原因是兩邊 prompt 長度不同（DP 128、PP 29 token），不是工具差異。同條件 PP 是 DP 的 **0.974 倍**，標準差 < 0.04 t/s |
| E4 的 DP 沒有 admission control，懸崖可能是 scheduling 造成 | **成立** | 補做 DP + admission control 與 PP 限制 40 slots。懸崖確實來自 slot 數，但 admission control 能避免崩潰，結論已修正（第 8 節） |
| E4 的 DP 用 4K slot 跑 2.1K 的對話 | 不成立 | 兩邊每個 slot 都是 2304 token |
| 不是即時聊天的負載 | 成立 | 目標場景改述為背景 agent、batch 式 multi-turn |
| 容量倍數取決於權重佔記憶體比例 | 成立 | 加上適用範圍 |
| KV 存檔換 slot 只在 USB 2.0 上測，對 DP 不利 | 成立 | Admission control 已達到相近效果；NVMe 實測待硬體 |
| PP 任一板失效就整體停擺 | 成立 | 列入限制 |
| 多數組態只量 1 次 | 部分成立 | Short context 已補 9 次；E4 每組約 2–7 小時，尚未重複 |
| 補 quantization 品質測試（perplexity） | 成立 | 需下載資料集，待做 |

## 11. PP prefill 排程改為「剩餘 prompt 最短優先」（`-srpt`，`6.36`）

PP 原本依到達順序分配 prefill。之後各輪的新訊息只有約 65 token，卻要排在其他對話 1000 token 的第一輪後面，所以之後各輪 TTFT 的長尾很長。改成依剩餘 prompt token 數由少到多分配（約 15 行，只改 first stage 的排程）：

| E4 | PP `dmix48`（兩次） | PP `dmix48-srpt` | DP + admission（每板 22） |
| --- | --- | --- | --- |
| 40 個對話：throughput | 4.77 t/s（1 次） | 4.74 t/s | 5.20 t/s（每板 20 slots，不用排隊） |
| 40 個對話：之後各輪 TTFT p95 / p99 | 17.9 / 206 s | **17.5 / 18.4 s** | 18.8 / 24.7 s |
| 48 個對話：throughput | 5.13 / 5.14 t/s | 5.08 t/s | 4.66 t/s |
| 48 個對話：之後各輪 TTFT p95 / p99 | 199–204 / 504–509 s | **18.7 / 21.6 s** | 29.8 / 106 s |
| 48 個對話：第一輪 TTFT p90 / p99 | 543–546 / 655–658 s | 570 / 720 s | 521 / 3,044 s |
| 64 個對話：throughput | 5.48 / 5.51 t/s | 5.39 t/s | 4.93 t/s |
| 64 個對話：之後各輪 TTFT p95 / p99 | 966 / 1,243–1,244 s | **22.3 / 26.0 s** | 93.8 / 120 s |
| 64 個對話：第一輪 TTFT p90 / p99 | 1,292–1,294 / 1,429–1,431 s | 1,497 / 1,687 s | 4,141 / 4,541 s |

- 之後各輪 TTFT p99 縮短 11–48 倍（對話越多效果越大），比 DP 還短。
- 40 個對話（DP 全部坐得下）時 DP 仍較快：throughput 1.10 倍，每輪回覆中位數 274 vs 397 s。`-srpt` 只修正 TTFT，不改變 TPOT。
- 代價：throughput 少 1.2–2.2%，第一輪 TTFT p90 / p99 長 5–18%。
- 同設定重跑兩次 `dmix48`，makespan 差 0.1–0.5%，所以這些差異不是量測變異。
- 輸出 hash 不同的比例與兩次 `dmix48` 之間相同（batch 組合不同造成的浮點差異）。
- 加上這項後，PP 對 DP + admission control 的取捨：
  - PP：throughput 高約 9%，所有對話同時開始，之後各輪 TTFT p99 22–26 s。
  - DP：已開始的對話每輪回覆較快（中位數約 355 vs 507–711 s），但 8–31% 的對話要排隊 47–75 分鐘。

## 12. Long context：grouped-query CPU attention kernel（`6.37`、`6.38`）

**問題**：
- KV cache 是 q8_0 時，llama.cpp 的 CPU flash attention 一律走逐 (query, head) 的路徑。
- Full attention layer 是 GQA 8（32 個 query head 共用 4 個 KV head），同一段 KV 被讀、反量化 8 次。
- 4K context 時，attention 約佔 decode 時間一半（`--prof` 每層計時：full attention layer 每步 92 ms，短 context 時只有 19 ms）。

**改法**：
- 同一個 KV head 的 query head 一起算，每列 K/V 只讀、反量化一次，再分給 G 個 query head。
- 每個 head 的運算順序與原本相同，**輸出逐位元相同**：
  - `test-backend-ops` 5499/5499；
  - 端到端 E4 smoke test 的 conversation hash 相同。
- 只改 `ggml-cpu/ops.cpp`（約 290 行），不改記憶體用量。

| Long context（q8_0、每人各自 4K、32 users） | 舊 kernel | 新 kernel | 變化 |
| --- | --- | --- | --- |
| PP 32x2（split 31）decode throughput | 13.58 t/s | **16.70 t/s** | +23.0% |
| DP 2 × 16 decode throughput（同 binary A/B） | 13.87 t/s | **17.08 t/s** | +23.1% |
| PP / DP | 0.98 | 0.978 | 不變 |
| 4K prefill（32 users）PP / DP | 7,648 / 7,039 s | 6,590 / 6,153 s | −14% / −13% |
| Full attention layer 每步（PP） | 92 ms | 57 ms | 1.61× |
| PP E4 64 個對話（`dmix48-srpt`）makespan / throughput | 9,116 s / 5.39 t/s | 8,168 s / 6.02 t/s | +12% |
| PP q4_0 KV decode throughput（q8_0 為 16.70） | — | 16.20 t/s | 0.97× |

- **Kernel 的改進 PP 和 DP 同樣受益，不改變 PP vs DP 的結論**（throughput 0.98×，優勢仍在 capacity）。
- q4_0 KV 的速度代價從約 5% 降到 3%。同 64 users × 4K 時，first stage 可用記憶體從 1.7 GB 增為 10.9 GB。q4_0 的 capacity（每人 1K / 4K / 8K / 32K）：PP 159 / 126 / 99 / 43、DP 98 / 76 / 60 / 26 users（q8_0 的 1.9–2.2×，PP / DP 1.62–1.66×）；perplexity 尚未實測。
- 每人 context 越長收益越大（microbenchmark：8K / 16K 時 full attention layer 快 3.1–3.4×）。
- Sliding-window layer（GQA 2）只快約 1.26×，所以整體收益比預估（+30–35%）小。
- 尚未確認 upstream llama.cpp 新版是否已有同樣的 CPU 路徑。

## 13. 結論（修正後的主張範圍）

1. 在**權重佔可用記憶體一半以上**的 edge 板上（32 GB 跑 31B Q4），兩板 PP 的 KV cache capacity 是 DP 的 1.6–1.8 倍，throughput 低 0–3%。
2. 這個 capacity 在「同時開著很多對話」的 multi-turn 工作中，讓所有對話能同時進行。DP 沒有 admission control 會崩潰；有 admission control 時 throughput 低 9–13%，且部分對話要排隊近一小時。PP 加上 `-srpt` 後，之後各輪 TTFT p99 也比 DP 短（22–26 vs 106–120 s）。
3. Speculative decoding 與 PP 的適用區間互斥：前者幫低 concurrency，後者幫高 capacity。

## 14. 限制與下一步

**限制**：
- 只有兩板實測，3–4 stages 都是推算。4 stages 時 10 層 full attention layer 會分成 2 / 3 / 2 / 3，long context 時會不平衡。
- PP 任一板失效就整體停擺。node1 已三次在滿載時突然斷線或重開機（12/03、12/05、12/13），原因待查。
- 系統碟為 USB 2.0，對 KV 存檔類方法不利。
- 本報告第 12 節之前的 throughput 數字都是舊 kernel 的；新 kernel 只重測了 long context（PP、DP）與 PP E4 64 個對話。
- Quantization 品質只檢查了 61 個位置的 top-1 與 32 個生成 token，只能說「切分不改變數值」，不能說 quantization 無損。
- E4 只有一種負載形狀（prompt 長、回覆短）。PP `dmix48` 的 48 / 64 個對話與 DP + admission 20 slots 的 48 個對話各重複 1 次，差 0.1–0.5%；其他組態只跑 1 次。

**下一步**：
1. 第三、四板就位後實測 3–4 stages，驗證 split point 預測。
2. Perplexity 測試。
3. Prefill token budget 依待處理量與 KV 使用量調整（gLLM 的 token throttling），與 `-srpt` 互補。
4. 視需要：讓排隊對話提早進入的 admission 策略、NVMe 實測 KV 存檔。

## 參考文獻

- Orca（OSDI 2022）：continuous batching。
- Sarathi-Serve（OSDI 2024，arXiv 2403.02310）：chunked prefill、pipeline bubble。
- CachedAttention（USENIX ATC 2024，arXiv 2403.19708）：multi-turn 的 KV cache 存取。
- PipeInfer（SC 2024，arXiv 2407.11798）、SpecPipe（arXiv 2504.04104）、PPSD（arXiv 2509.19368）：PP + speculative decoding。
- EdgeShard（arXiv 2405.14371）、Jupiter（INFOCOM 2025，arXiv 2504.08242）：edge 裝置上依每層成本切分模型。
- Google，*Accelerating Gemma 4 with multi-token prediction drafters*；llama.cpp PR #23398。
