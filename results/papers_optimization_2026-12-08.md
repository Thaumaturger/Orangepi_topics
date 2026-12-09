# 論文調查：可能的優化方向（2026-12-08）

依「對我們的預期收益」排序。每項都對到我們已經量過的數字；**收益都是推測**，最後一欄寫怎麼驗證。論文數字是各自的硬體與模型（多為 GPU），不能直接套用。

| 優先 | 方向 | 論文 / 來源 | 對我們的意義（推測） | 怎麼驗證 / 工作量 |
| --- | --- | --- | --- | --- |
| 1 | **推測解碼（Gemma 4 官方 MTP 草稿模型）**，管線版 | Google MTP drafters（官方稱最多 3 倍）；llama.cpp PR #23398（`--spec-type draft-mtp`，社群回報接受率 0.46–0.72，也有全部被拒、反而變慢的案例）；PipeInfer（SC'24）、SpecPipe（8 段管線 TBT 4.19–5.53 倍）、PPSD（early-exit 自我推測 + 管線，2.01–3.81 倍） | **低負載時最有用**。`6.23`：i8mm gemm 每 4 個 token 一組，1–3 個 token 要逐一讀權重。所以 1 個真 token + 3 個草稿 token 一起驗證，成本約等於 1 個 token。目前 1 人 2.1 t/s（`6.7`），接受率 0.5–0.7 時推測可到約 3.5–4.5 t/s；E3 的 0.53 s / token 也會縮短。**多人（每批 ≥ 16）時板子已是計算瓶頸，驗證草稿要多算，可能沒收益或變慢**（SpecPipe-DB 是批次版） | **已確認 330f0189c 有 `draft-mtp`**（`common/speculative.cpp`、server 都有），不用更新 llama.cpp；但要下載 MTP 草稿模型（需你同意）。單板 `llama-speculative` 或 server 量 B=1、4；再接到 `llama-pp-stage`（前段多送幾列）。約 1–3 天 |
| 2 | **被擠掉的對話存 KV，而不是重算**（多輪對話） | CachedAttention / AttentionStore（ATC'24：多輪 TTFT 最多降 87%）；llama.cpp server 的 host-RAM prompt cache（PR #16391，`--cache-ram`，預設 8192 MiB） | 每個對話 2K token 的 KV（q8_0）約 0.5 GB（全注意力層 42.5 KiB × 2K + 滑動視窗層 425 KiB × 1024，推算）。重算要 100–200 s；從 USB 2.0 系統碟讀約 15 s（35 MB/s），經 2.5GbE 從另一板或 PC 讀約 2 s。**E4 的資料平行如果重算很多，這是兩邊都能用的優化**（資料平行就是開 `--cache-ram`，但它會吃掉 slot 的記憶體） | 等 E4 結果。`llama_state_seq_get_data / set_data` 可直接用，前段與後段各存自己那半。換 SSD 後更有意義。約 1–2 天 |
| 3 | **Prefill 與 decode 分開（P/D 分離）**，4 板時 | DistServe（OSDI'24，goodput 最多 7.4 倍）；Splitwise（ISCA'24，KV 經網路轉送，額外開銷約 0.8%） | E1 / E2 的問題就是 prefill 與生成互相干擾：`stw` 停 260 s，混合只能重新分配。4 板時例如 2 板管線專做 prefill、2 板管線專做生成：生成的人不再被擋，首字由 prefill 管線決定（約 258 s / 4K）。KV 轉送 4K 約 0.6 GB → 2.35 Gbit/s 約 2 s（推算）。代價是 prefill 那兩板在沒人進來時閒置 | 等 node3 / node4。先用 E2 的負載做模擬（排隊模型），再決定要不要實作。實作約 3–5 天 |
| 4 | **每批計算量一致**（減少管線氣泡） | Sarathi-Serve（OSDI'24）：分段 prefill + 不停頓排程；指出各 micro-batch 計算量不同會在管線裡浪費週期 | 我們的 `mixC` 把 prompt 片段放進「輪到的那一組」，各組批次大小不同，兩段會互等。E1 的忙碌 99% / 97% 看起來影響不大，但 E2 時只有 84–90% | 改成把 prompt 片段平均分給各組，或依組的大小補齊。小改動，半天；用 E1 / E2 負載比較 |
| 5 | **共用開頭自動比對**（prefix cache） | SGLang RadixAttention：保留已完成請求的 KV，新請求自動比對最長共用開頭，LRU 淘汰 | 系統提示、同一份文件問多個問題時，prefill 可以省掉。我們已有 `seq_cp`（E1 共用開頭快約 2%）。但 Gemma 有 50 層滑動視窗，每個序列各自一份，容量省不多 | 有「共用系統提示」的負載時再做。約 1–2 天 |
| 6 | **自動決定切點**（4 段、異質板子） | EdgeShard（IoT-J 2025，動態規劃選切點與裝置）；Jupiter（INFOCOM'25，各段延遲平衡、prefill 序列內管線）；prima.cpp（ICLR'26，異質家用叢集排程） | 我們目前是逐一試切點（31 / 32 / 33 / 34 / 35）。4 段時組合變多，用每層時間的量測 + 動態規劃算切點較省時間。prima.cpp 的 mmap 預取只在模型比記憶體大時有用（例如 70B） | 量每層 prefill / decode 時間（`llama-stage-test` 可改），寫一支 DP 腳本。約 1 天 |
| 7 | 張量平行（TP） | TPI-LLM（star allreduce、滑動視窗載入權重） | 只對 1 人延遲可能有幫助：每 token 60 層 × 2 次 allreduce，RTT 0.51 ms → 至少約 60 ms 額外。多人吞吐不會比管線好。工程量大 | 不建議，除非企劃書要比較 TP |

## 建議順序

1. 先看 E4 結果：如果資料平行重算很多 → 做第 2 項（兩邊都存 KV，再比一次）。
2. 第 1 項（推測解碼）對「低負載首字後的生成速度」最有感，也最容易寫進企劃書（管線 + 推測解碼）。先查 llama.cpp 版本支援。
3. node3 / node4 到了以後：第 6 項決定切點，第 3 項評估 P/D 分離。

## 來源

- [Google：Accelerating Gemma 4 with multi-token prediction drafters](https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/)
- [llama.cpp PR #23398（Gemma 4 MTP draft）](https://github.com/ggml-org/llama.cpp/pull/23398)
- [PipeInfer（arXiv 2407.11798）](https://arxiv.org/abs/2407.11798)
- [SpecPipe（arXiv 2504.04104）](https://arxiv.org/abs/2504.04104v2)
- [PPSD（arXiv 2509.19368）](https://arxiv.org/abs/2509.19368v1)
- [CachedAttention / AttentionStore（arXiv 2403.19708，USENIX ATC'24）](https://arxiv.org/abs/2403.19708v3)
- [llama.cpp PR #16391（server host-memory prompt caching）](https://github.com/ggml-org/llama.cpp/pull/16391)
- [DistServe（arXiv 2401.09670，OSDI'24）](https://arxiv.org/abs/2401.09670v3)
- [Splitwise（arXiv 2311.18677，ISCA'24）](https://arxiv.org/html/2311.18677v2)
- [Sarathi-Serve（arXiv 2403.02310，OSDI'24）](https://arxiv.org/abs/2403.02310)
- [SGLang / RadixAttention（arXiv 2312.07104）](https://arxiv.org/pdf/2312.07104)
- [EdgeShard（arXiv 2405.14371）](https://arxiv.org/abs/2405.14371v1)
- [Jupiter（arXiv 2504.08242，INFOCOM'25）](https://arxiv.org/html/2504.08242v1)
- [prima.cpp（arXiv 2504.08791，ICLR'26）](https://arxiv.org/html/2504.08791v2)
- [TPI-LLM（arXiv 2410.00531）](https://arxiv.org/abs/2410.00531)

論文內容取自搜尋結果的摘要與論文頁面，沒有逐篇讀完實驗章節；引用的倍數要寫進企劃書前，請再對一次原文。
