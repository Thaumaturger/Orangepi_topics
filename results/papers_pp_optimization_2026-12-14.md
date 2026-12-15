# 論文調查（第二輪）：PP 的優化方向（2026-12-14）

第一輪（`papers_optimization_2026-12-08.md`）提出的方向中，已完成 O1 speculative decoding、O2 KV 存檔、O4 balanced micro-batch、O6 split point 預測。這一輪針對**最近實驗量到的 PP 弱點**找論文。收益都是**推測**；論文數字是各自的硬體（多為 GPU），不能直接套用。

## 我們量到的 PP 弱點

| 編號 | 弱點 | 實測依據 |
| --- | --- | --- |
| W1 | Multi-turn 時 TTFT 長尾很長 | E4 48 個對話：之後各輪 TTFT p95 199 s、p99 504 s；64 個對話 p95 966 s、p99 1,243 s（DP + admission control 只有 26–80 / 99–117 s）。原因：第一輪 1000-token prompt 集中到達時，後續各輪的短訊息排在長 prefill 後面；E4 有 51–63% 時間在 prefill |
| W2 | 同負載時每輪 latency 比 DP 慢 | 40 個對話：每輪中位數 393–442 vs 274 s，TPOT 3.1–3.7 vs 2.15 s |
| W3 | Stage 不平衡 + pipeline bubble | Short context 0.974 倍 DP（理想 28.88，實測 28.37 t/s） |
| W4 | 低 concurrency 時 stage 閒置 | 1 user 時每個 stage 約一半時間在等；O1 是同步的 speculative decoding |
| W5 | Long context 時 full attention 層佔約 40% 計算 | 4 stages 時 10 個 full attention 層分成 2 / 3 / 2 / 3，長 context 下不平衡 |
| W6 | 任一板失效就全部停擺 | node1 已三次在滿載時斷線 |
| W7 | Capacity 優勢會被 DP 的手段侵蝕 | DP + admission control 已達 PP throughput 的 0.87–0.91 倍 |

## 方向（依「收益 / 工作量」排序）

| 優先 | 方向 | 論文 | 對應弱點 | 對我們的意義（推測） | 怎麼驗證 / 工作量 |
| --- | --- | --- | --- | --- | --- |
| **1** | **後續輪次優先的 prefill 排程**（program-level scheduling） | Continuum（ICLR'26）：以「整個 agent 程式」為單位做 FCFS，指出因 KV 被清掉造成的等待可佔總延遲 58%；Autellix（Continuum 引用的對照）；TD-Pipe（ICPP'25）也指出 prefill 與 decode 混在一起會產生 bubble | W1、W2 | 現在 `mix48` 依到達順序處理 prompt，後續輪次 64 token 的短訊息會排在別人 1000 token 的第一輪後面。改成「已在進行中的對話優先」或「剩餘 prompt 最短者優先」（SRPT），後續輪次的 TTFT p95 / p99 應可從數百秒降到數十秒；代價是新對話的第一輪 TTFT 變長。**這是 PP 目前最大、最容易改的弱點** | 改 `llama-pp-stage --serve` 的 prefill 佇列（約半天），用 E4 48 / 64 個對話重跑（各約 2–2.5 小時），比較 TTFT 分布與 makespan |
| **2** | **4 板時選擇 replica 配置**：4-stage PP vs 2 組 2-stage PP vs 4 × DP | Seesaw（MLSys'25）與 Flying Serving（ICS'26）：不同 phase / 負載適合不同的平行方式；TP / PP / DP 組合的研究（arXiv 2603.05692）：配置是 latency 與 throughput 的旋鈕 | W3、W5、W6 | 用 O6 預測：<br>- 4-stage PP：capacity 約 160 人（每人 4K），但至少 64 人才填得滿，長 context 時 2 / 3 / 2 / 3 不平衡，任一板壞就全停。<br>- 2 × 2-stage PP：約 134 人（67 × 2），沒有這些問題，一板壞還有一半能用，每人 latency 也較短。<br>- 4 × DP：約 80 人。<br>**2 × 2-stage 可能是較好的折衷，而且已經實測過** | 現在就能用 `split_predict.py` 算；node3 / node4 到了以後實測。Seesaw 的「依 phase 切換 PP / TP」需要每板放完整權重，我們記憶體放不下，不採用 |
| 3 | **非同步 pipelined speculative decoding** | PipeInfer（SC'24）；FlowSpec（2025，edge 實機，比單純 pipeline 快 1.35–1.73 倍）；DiP-SD（2026，edge，batch 化的 pipelined 驗證） | W4 | 現在的 O1 是同步的：後段驗證完才送下一步，1 user 時前段一半時間在等。改成「驗證結果回來前就先送下一段草稿」，閒置的 stage 可以先算。1–2 users 時可能比現在的 3.80 / 6.25 t/s 再快（倍數未知）；4 users 以上本來就 compute-bound，沒有收益 | 工作量大（3–5 天）：要處理草稿被拒時兩段 KV 的回滾。適合「單人互動」這個賣點 |
| 4 | **依 KV 使用量與待處理 prefill 調整 token budget**（token throttling） | gLLM（SC'25）：decode token 平均分給各 micro-batch，prefill token 依待處理量與 KV 使用率決定，報告比其他 PP / TP 系統 throughput 高 11–398% | W1、W3 | 我們的 O4 `dmix` 只平衡 decode；prefill 每批固定 48 token。gLLM 的做法是 prefill 多時加大 budget、KV 快滿時減少新進 prefill。與第 1 項互補 | 改排程器約 1 天，用 E4 驗證；與第 1 項一起做較省 |
| 5 | **KV 依預期思考時間保留（TTL）** | Continuum（ICLR'26）：依預測的 tool-call 時間設 KV 的 TTL，到期才清，throughput 1.10–3.22 倍 | W7（也影響 DP） | 對話數超過座位時，改成「優先清掉預計很久才回來的對話」，而不是 LRU。PP 超過 64 個對話時一樣會遇到；DP 也能用，可能讓 DP 少排隊。對公平比較很重要 | 排程器兩邊都改，約 1 天；用 E4 搭配不同思考時間分布 |
| 6 | **Arm KleidiAI 矩陣運算 kernel** | llama.cpp 的 KleidiAI 整合（Arm 官方；Q4_0 有 i8mm micro-kernel） | 全部（PP、DP 都受益） | 我們兩個 build 都是 `GGML_CPU_KLEIDIAI=OFF`。若比目前的 repack kernel 快，PP 與 DP 都會變快，不改變兩者的比較，但提高絕對數字。第三方數據顯示 prefill 收益較大，decode 不一定 | 要下載 KleidiAI 原始碼並重新編譯（**需你同意下載**），之後用 `llama-bench` 比較，約半天 |
| 7 | **跨板借用 KV 記憶體 / attention 計算** | Infinite-LLM（DistAttention：把 attention 拆成小塊分到其他節點，只傳 query 與兩個數值）；Lamina（attention offloading 到記憶體多的裝置） | W5、W7 | 對 PP：4 stages 時把多出來的那一層 full attention 的 KV 放到鄰居，解決 2 / 3 / 2 / 3 不平衡。對 DP：**這是讓 DP 也能「借」對方記憶體的方法，會縮小 PP 的 capacity 優勢**，寫論文時要在 related work 討論 | 工程量很大（要改 attention kernel），不建議實作；作為威脅討論 |
| 8 | 不建議 | KV-Pipe（NeurIPS'26，用 cross-layer KV sharing 平衡 pipeline：需要重新訓練模型）；SiPipe（GPU 上 CPU 端開銷造成的 bubble：我們兩段都在 CPU，忙碌率已 98%）；Seesaw re-sharding（記憶體不夠） | — | — | — |

## Related work 定位（最接近的系統）

| 系統 | 相同處 | 不同處 |
| --- | --- | --- |
| Intel AI PC fleet pipeline shards（arXiv 2608.19147，2026）與後續的 Cascadia | 消費級機器、依層切分、TCP 傳 activation、micro-batching 服務多人、speculative decoding | 目標是放下單機放不下的 70B；我們是單機放得下但 KV 不夠，比較的是 capacity |
| MDI-LLM（arXiv 2505.18164，IEEE LANMAN'25 best paper） | Edge、「recurrent pipeline parallelism」讓多個序列輪流、減少閒置 | 沒有 DP 對照、沒有 multi-turn |
| Jupiter（INFOCOM'25）、EdgeShard | Edge PP、依每層成本切分；Jupiter 的 intra-sequence pipelined prefill 與我們 TTFT 快 1.69 倍是同一原理 | 主要優化單一請求 |
| prima.cpp、LIME（arXiv 2512.21835） | 修改 llama.cpp 在 edge 上跑大模型 | 用 mmap / offloading 處理權重放不下的情況 |
| TPI-LLM | Edge 多裝置 | 主張 TP 優於 PP（單人延遲）；我們是多人 throughput / capacity |

## 建議

1. **先做第 1 項**（後續輪次優先的 prefill 排程）：針對 PP 目前最明顯的弱點（TTFT 長尾），改動小，現有 E4 負載就能驗證。可與第 4 項一起做。
   - **已完成（2026-12-15，`6.36`）**：`dmix48-srpt` 讓 E4 之後各輪 TTFT p99 從 509 / 1,243 s 降到 21.6 / 26.0 s（48 / 64 個對話），throughput 少 1.2–2.2%，第一輪 TTFT p90 長 5–16%。W1 已解決。
2. **第 2 項現在就做分析**：用 O6 預測模型比較 4 板的三種配置，寫進企劃書的 4 板計畫；等 node3 / node4 實測。
3. 第 6 項（KleidiAI）若你同意下載，可以在空檔測，半天。
4. 第 3 項（非同步 speculative decoding）工作量大，等前面做完再決定。

## 來源

- [TD-Pipe（arXiv 2506.10470，ICPP'25）](https://arxiv.org/html/2506.10470v1)
- [gLLM（arXiv 2504.14775，SC'25）](https://arxiv.org/abs/2504.14775)
- [FlowSpec（arXiv 2507.02620）](https://arxiv.org/html/2507.02620v3)
- [DiP-SD（arXiv 2604.20919）](https://arxiv.org/pdf/2604.20919)
- [Continuum（arXiv 2511.02230，ICLR'26）](https://arxiv.org/abs/2511.02230)
- [Pensieve（arXiv 2312.05516，EuroSys'25）](https://arxiv.org/abs/2312.05516)
- [Lamina（arXiv 2405.01814）](https://arxiv.org/abs/2405.01814v1)
- [Infinite-LLM（arXiv 2401.02669）](https://arxiv.org/abs/2401.02669)
- [Seesaw（arXiv 2503.06433，MLSys'25）](https://arxiv.org/abs/2503.06433v1)
- [Flying Serving（arXiv 2602.22593，ICS'26）](https://arxiv.org/abs/2602.22593)
- [TP / PP 組合研究（arXiv 2603.05692）](https://arxiv.org/pdf/2603.05692)
- [SiPipe（arXiv 2506.22033）](https://arxiv.org/html/2506.22033v1)
- [KV-Pipe（arXiv 2608.15943）](https://arxiv.org/pdf/2608.15943)
- [PipeMax（arXiv 2605.02189）](https://arxiv.org/pdf/2605.02189)
- [Intel AI PC fleet pipeline shards（arXiv 2608.19147）](https://arxiv.org/pdf/2608.19147)
- [MDI-LLM（arXiv 2505.18164）](https://arxiv.org/abs/2505.18164)
- [LIME（arXiv 2512.21835）](https://arxiv.org/html/2512.21835v1)
- [Arm：KleidiAI 在 llama.cpp 的整合](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)

論文內容取自搜尋結果的摘要與論文頁面，沒有逐篇讀完實驗章節；倍數要寫進企劃書前請再對一次原文。
