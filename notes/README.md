# 學習筆記索引

依專題需要的技術分成 9 個單元，建議順序：1 → 2 → 3 → 4 → 6 → 5 → 7 → 8 → 9。

平板版網頁由 `notes/web/build.sh` 從 markdown 產生（例：`bash notes/web/build.sh notes/unit01_linux_remote_ops.md notes/web/unit01.html "單元 1 Linux 與遠端操作" "單元 1" "u01:"`），修改 markdown 後重新產生並重新發布即可。

| 單元 | 主題 | 筆記 |
| --- | --- | --- |
| 1 | Linux、Shell 與遠端操作 | [unit01_linux_remote_ops.md](unit01_linux_remote_ops.md)；平板版 https://claude.ai/artifact/LXSEqw91ZaPKctYJemz8uk |
| 2 | 硬體與效能（SIMD、dotprod / i8mm、記憶體頻寬） | [unit02_hardware_performance.md](unit02_hardware_performance.md)；平板版 https://claude.ai/artifact/SAPvs93TC5DRiShfq6CMXA |
| 3 | Transformer 推論原理（KV cache、prefill / decode、Gemma 4） | 待寫 |
| 4 | 量化（Q4_0、q8_0 KV、4 列運算單位） | 待寫 |
| 5 | llama.cpp / ggml 原始碼與切層 patch | 待寫 |
| 6 | 平行化理論（資料 / 張量 / 管線平行、流水、瓶頸段） | 待寫 |
| 7 | 分散式推論的網路（TCP、隱藏狀態傳輸） | 待寫 |
| 8 | 實驗方法與報告 | 待寫 |
| 9 | 擴充到四板 | 待寫 |
