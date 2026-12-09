# 專題：4 × Orange Pi 6 Plus 邊緣 LLM 管線平行推論叢集

本檔案給 Claude Code 讀取。你在使用者的本機電腦上執行，透過 SSH 操作 4 張 Orange Pi 6 Plus。
專題目標：以管線平行（Pipeline Parallelism）在 4 張板子上執行 Gemma 31B Dense，並證明其並發容量與總吞吐量優於「單板」與「4 板各跑一份模型（資料平行）」。
企劃書與數據分析在另一個 Claude 對話中維護；你負責在板子上動手做實驗、改程式、回報結果。

---

## 1. 連線方式

- 以 `ssh node1 '指令'` 操作板子（設定在本機 `~/.ssh/config`）。不需要密碼；若跳出密碼提示，停下來請使用者處理。
- **每次 `ssh` 都是新的 shell**：變數、`cd` 不會保留。每個指令都要寫完整，例如：
  `ssh node1 'cd ~/llama.cpp && ./build-cpu-opt/bin/llama-bench -m models/gemma-4-31B-it-Q4_0.gguf ...'`
- 本機若是 Windows（Git Bash / PowerShell），注意引號：外層用單引號包住遠端指令。

| 節點 | IP | 角色 | 已知模型 | llama.cpp commit |
| --- | --- | --- | --- | --- |
| node1 | 192.168.137.30（`enp97s0`，100Mb/s） | Master + Stage 0 | gemma-4-31B-it-Q4_0、gemma-4-31B-it-Q4_0-embq4（2026-11-27，詞嵌入改 Q4_0，`6.25`；系統碟剩約 6.5 GB）（26B-A4B 已於 2026-11-21 經使用者同意刪除，系統碟 88% → 57%） | 330f0189c（已確認，2026-11-08） |
| node2 | 192.168.137.31（`enp97s0`，100Mb/s）；hostname 已改為 `node2` | Stage 1 | gemma-4-31B-it-Q4_0（2026-11-10 從 node1 複製，SHA-256 相同）、gemma-4-31B-it-Q4_0-embq4（2026-11-27 自行量化，與 node1 SHA-256 相同） | 330f0189c（已確認，2026-11-10） |
| node3 | 192.168.137.32（`enp97s0`，2500Mb/s，固定 IP）；hostname `node3`（2026-12-08 改） | Stage 2 | gemma-4-31B-it-Q4_0-embq4（2026-12-08 從 node2 以 nc 複製，SHA-256 與 `6.25` 相同）、MTP 草稿模型 `mtp-gemma-4-31B-it-Q8_0.gguf`（12-08 使用者同意下載）；另有前使用者的 dLlama 檔約 9 GB（未動） | 330f0189c（已確認，2026-12-08） |
| node4 | TODO | Stage 3 | TODO | TODO |

node3（2026-12-08 加入）：Ubuntu 24.04.4、kernel `6.6.89-cix`、GCC 13.3；系統碟同為 USB 2.0 隨身碟（`05e3:0761`，58 GB，剩 35 GB），無 swap；A720 最高頻與 node1 相同（cpu0–1 2.6、10–11 2.5、6–7 2.3、8–9 2.2 GHz）；node1 → node3 RTT 0.36 ms。板子沒有外網，llama.cpp 是在 PC 上 `git fetch --depth 1` 330f0189c 後傳過去（shallow repo）；`~/llama.cpp-pp` 的 14 個改動檔與 node2 MD5 相同，`llama-pp-stage` 執行檔 MD5 也與 node2 相同。已執行 `free_npu_mem.sh`、`install_unload_npu.sh`、`board_setup.sh node3`（`~/node3_sudo.sh`）：`aipu` 已卸載（可用 30.3 GB）、`performance`、swappiness 10、向 node1 對時。**2026-12-08 重開機後確認**：`aipu` 未載入、可用 30.3 GB、`performance`、swappiness 10、固定 IP 生效、向 node1 對時。

node2 即先前記錄的「IP 曾為 192.168.137.31、放有 Qwen2.5-7B 與 Llama-3.3-70B」的那張板子。Qwen2.5-7B 已於 2026-11-10、Llama-3.3-70B 與舊的 `build`、`build-cpu`、dLlama 舊檔已於 2026-11-19 經使用者同意刪除（系統碟 94% → 48%）。系統碟同為 USB 隨身碟（54 GB），無 swap，時鐘無法 NTP 同步（已手動校正）。

切層版本：三張板子都有 `~/llama.cpp-pp`（git worktree，branch `pp-layer-range`，尚未 commit）與 `build-pp`（同第 4 節參數）。內含 `llama-stage-test`（同程序兩段驗證）與 `llama-pp-stage`（跨程序 / 跨板 TCP 兩段）。改動也存在本機 `results/patches/`。
第一次連線時，請先在每張板子執行 `hostname; ip -br addr; git -C ~/llama.cpp rev-parse --short HEAD; ls -lh ~/llama.cpp/models/*.gguf | grep -v vocab; df -h /`，把上表補完並回報。

---

## 2. 硬體事實（已實測）

- SoC：CIX P1（CD8160）。CPU：8 × Cortex-A720（2.2–2.6 GHz，編號 0、1、6–11）+ 4 × Cortex-A520（1.8 GHz，編號 2–5）。
- 記憶體：系統可見 30 GiB，開機後可用約 24 GiB。
- GPU：Mali-G720-Immortalis（10 核），**實測比 CPU 慢，不使用**。31B 全放 GPU：prompt 0.86–0.88 t/s（CPU 15.58）、生成 0.91 t/s，有整數點積時 1.63 t/s（CPU 2.13）。驅動其實支援整數點積；Ubuntu 的 glslc 2023.8 太舊才被 llama.cpp 停用，新版 glslc 在 `~/opt/shaderc/bin/glslc`（`results/6.20_gpu_vulkan_recheck.md`）。
- NPU（周易，`aipu`）：llama.cpp 不支援，沒有評估。驅動一載入就佔用 6 GB。`isp-daemon` 已停用（`free_npu_mem.sh`，重開機有效）。**`aipu` 的 blacklist 重開機後無效**（兩板實測）：廠商的 `load-gpu-modules.service`（`/usr/bin/load-gpu-modules.sh`）用 `insmod` 直接載入，不經過 modprobe。已改用開機服務 `unload-npu.service`（`results/scripts/board/install_unload_npu.sh`）：**2026-11-21 兩板已安裝，重開機後確認 `aipu` 未載入、可用 31.0 GB**（原本約 24.8 GB）。量測前用 `grep -c "^aipu " /proc/modules` 確認是 0。
- 網路：雙 5GbE（`enp49s0`、`enp97s0`，Realtek RTL8126，驅動 `r8126`）。`enp97s0` 接交換器（只支援 100Mb/s，待換），用於管理與上網。
- **2026-11-13 起改用 2.5GbE 交換器**：兩板 `enp97s0` 協商到 2500Mb/s，iperf3 雙向 2.35 Gbit/s、0 重傳，小封包 RTT 0.51 ms。**板子之間的資料傳輸走交換器的 192.168.137.x**。剛開機的前 1–2 分鐘頻寬不穩，量測前先等開機完成。
- 直連線（`enp49s0`）目前已拔除。設定仍保留在 NetworkManager「Wired connection 1」（node1 `10.0.0.1`、node2 `10.0.0.2`），插回就能用。曾測到 5000Mb/s、4.71 Gbit/s。
- 板子沒有 RTC 電池，**每次開機時鐘都會停在上次關機的時間**。2026-11-19 起 node2 向 node1 對時（chrony，`/etc/chrony/conf.d/cluster.conf`），兩板時間一致；node1 有外網時才會對到正確時間，否則絕對時間要以 PC 為準。
- 系統：Ubuntu 24.04、GCC 13.3，kernel `6.6.89-cix`。
- **2026-11-21 檢查（`results/6.19_hw_inspect.md`）**：
  - 系統碟是 USB 2.0 裝置（`05e3:0761`，480 Mb/s），direct I/O 讀取 34–36 MB/s，換插孔無效。板子有 10 Gb/s USB 孔；PCIe 上沒有 NVMe。
  - 8 顆 A720 的最高頻分別為：cpu0–1 2.6 GHz、cpu10–11 2.5 GHz、cpu6–7 2.3 GHz、cpu8–9 2.2 GHz。DDR 時脈不能從 Linux 調整。
  - **剛開機就有約 6.4 GB 記憶體不屬於任何 meminfo 類別：其中 6,176 MiB 是 NPU 驅動 `aipu` 佔的**（卸載即釋放），相機 ISP（`isp-daemon` 與驅動）另佔約 0.3 GB（`mem_probe.sh`，node1 實測）。停用後每板可用記憶體約從 25 GB 增為 31 GB。管線與資料平行都會受益，容量比較兩邊必須用同樣的設定。

---

## 3. 必守規則（這些都是踩過的坑）

1. **只用 `build-cpu-opt`。** 含 Vulkan 的 `build` 會讓 CPU 運算慢約 35 倍；舊的 `build-cpu` 沒有開加速指令。
2. **量測前確認 CPU 調頻模式**：`cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor` 必須全部是 `performance`。2026-11-19 起開機會由 `cpu-performance.service` 自動設定；若不是，請使用者在板子上執行 `~/set_perf.sh`（需要 sudo 密碼，你無法代為輸入）。
3. **標準量測參數**：`taskset -c 0,1,6-11`、`-t 8`、`-r 5`、`-o json`（看每次的個別數值）。`llama-bench` 加 `-lm none`（此版本用 `-lm`，不是 `-mmp`）。MoE 的 prompt 處理一律用 `-p 512`（短 prompt 會因專家負載不均而大幅波動）。
4. **長時間實驗在板子背景執行**，不依賴 SSH 連線：
   `ssh node1 'cd ~/llama.cpp && mkdir -p results && nohup <指令> > results/<名稱>_$(date +%m%d_%H%M).log 2>&1 &'`
   之後用 `ssh node1 'tail -5 ~/llama.cpp/results/<檔名>'` 或 `pgrep -a llama` 檢查進度。
5. **永遠先存完整輸出，再從檔案 grep。** 不要直接 `指令 | grep`，錯誤訊息會被過濾掉（已發生兩次）。每次都檢查結束代碼：`127` 找不到指令、`130` 被中斷、`137` 記憶體不足。
6. **同一張板子一次只跑一個量測。** 開始前先 `pgrep -a llama` 確認沒有其他測試在跑。
7. **31B 的上下文不要設到 65536 以上。** 接近記憶體上限時，模型權重會反覆從硬碟讀回，單次載入要 10–21 分鐘；131072 會直接記憶體不足。
8. **每筆結果都記錄**：節點名稱、llama.cpp commit、指令全文、時間。
9. **安全**：不要刪除 `models/` 下的任何檔案；`git checkout` 前先 `git status`，有本地修改就停下來問使用者；不要修改系統設定；任何刪除或不可逆的動作先詢問。RPC server 沒有驗證機制，只能在叢集獨立網段使用。

---

## 4. 編譯參數（四張板子相同）

GCC 13.3 不認得 Cortex-A720，`-mcpu=native` 會退回基本 ARMv8，所以必須手動指定：

```bash
cd ~/llama.cpp
cmake -B build-cpu-opt -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF -DGGML_RPC=ON \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+i8mm
cmake --build build-cpu-opt --config Release -j 8
grep -r "armv8.6-a" build-cpu-opt --include=flags.make | head -1   # 有輸出才算成功
```

RPC worker 啟動：`taskset -c 0,1,6-11 ./build-cpu-opt/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -c`（commit 330f0189c 的執行檔名稱是 `ggml-rpc-server`，不是 `rpc-server`）

---

## 5. 目前的實測結果（摘要）

| 項目 | 結果 |
| --- | --- |
| 加速指令修正（Gemma 26B-A4B） | pp128 16.2 → 約 48–66 t/s；tg64 10.09 → 13.67 t/s |
| 31B 單板批次（llama-batched-bench，每人 pp128 / tg32） | 總生成吞吐：B=1 2.07、B=2 2.50、B=4 7.44、B=8 8.51、B=16 11.15、B=32 10.51 t/s |
| 31B prompt 處理 | 約 13–15.7 t/s，不隨並發數變化 |
| 31B KV Cache | 10 層完整注意力（第 5、11…59 層）每 token 80 KiB；50 層滑動視窗（1024）每 token 800 KiB，每人封頂約 800 MiB |
| 31B 單板 KV 上限 | 約 6–7 GB；c=65536 成功，c=131072 記憶體不足 |
| 31B 模型參數 | 60 層、hidden size 5376、Q4_0 約 17 GB |
| 31B 跨板兩段（node1 0–30 層 → 5G 直連 → node2 30–60 層） | 與單板逐位元相同；每 token 前段 0.227 s + 後段 0.271 s + 網路 0.001 s = 2.00 t/s（B=1，未流水）；每板 RSS 約 9.4 GB，剩約 15 GB（`results/6.7_cross_board_pp.md`） |
| 31B 跨板流水（`performance`） | 1x1 2.10 t/s → 2 個請求流水 2x2 **3.83 t/s**（1.82 倍）（`results/6.8_pipeline_sweep.md`） |
| 31B 跨板批次 + 流水（`kv_unified` 修正後，切在第 30 層） | 4x1 8.08、8x2 14.79、16x1 13.08、16x2 17.08、32x2 22.99 t/s；後段 99% 忙碌是瓶頸（`results/6.9_pipeline_sweep_fixed.md`、`results/6.10_power_fix_and_asym_split.md`） |
| 31B 非對稱切層（切在第 33 層） | 兩段忙碌 98% / 98%；2x2 4.16、16x2 18.48、**32x2 24.88 t/s（單板最佳值的 2.02 倍）**，比切在第 30 層快約 8%（`results/6.10_power_fix_and_asym_split.md`） |
| 資料平行對照組（兩板同時各跑完整 31B） | 2/4/8/16/32 人合計 4.21 / 5.22 / 15.78 / 18.13 / 24.66 t/s，與管線相差 ±6% 內，僅 4 人時管線快 55%（`results/6.11_data_parallel_and_capacity.md`） |
| 容量（保留 1 GB，`swa_full=false`） | 每人 1K / 4K / 8K / 32K token：資料平行 10 / 8 / 6 / 2 人，兩板管線 27 / 21 / 17 / 7 人（**2.6–3.5 倍**）；管線容量受前段限制（`llama-cap-test`，`results/6.11_data_parallel_and_capacity.md`） |
| 長對話（每人 4K）吞吐 | 共用 KV 時 8 人：資料平行 10.40、管線 9.84 t/s（持平）；管線 16 人 11.33 t/s。資料平行各自 KV 每板 4 人只有 3.34 t/s 且記憶體到極限；管線各自 KV 尚未實測（`results/6.12_long_context_throughput.md`） |
| 長對話、每人各自 4K 開頭（`--distinct`） | f16：管線 1/4/8/16 人 1.83 / 4.22 / 8.90 / 7.44 t/s（16 人反而變慢）。q8_0、兩邊都 unified KV：8 人資料平行 10.00 vs 管線 9.75，16 人 10.98 vs 10.73 t/s（**持平**；資料平行 16 人時每板只剩 0.8 GB，管線還有 9–11 GB）。先前「管線快 33%」是 KV 配置不同造成的，已更正（`results/6.13_distinct_kv_and_q8_kv.md`） |
| KV 改 q8_0（`--kv-type q8_0`） | 容量約加倍：每人 1K/4K/8K/32K 管線 51 / 41 / 32 / 14 人，資料平行 20 / 16 / 12 / 4 人；各自 4K 開頭吞吐 8 人 9.75、**16 人 10.73 t/s（f16 的 1.44 倍）**；61 列中 60 列 top-1 與 f16 相同；prefill 慢約 18%。前段 mmap 會觸發 node1 swap，不可用（`6.13`） |
| 短對話 32/48/64 人（切 33 層） | f16 24.76 / 23.44 / 24.94、q8_0 24.63 / 23.34 / 24.94 t/s：約 25 t/s 封頂，後段 99% 忙碌是瓶頸；短對話時 q8_0 不影響速度（`results/6.14_short_q8_and_three_stage.md`） |
| 三段管線（`--role mid`） | node1 [0,20) → node2 [20,40) → node2 [40,60)：與單板逐位元相同，生成 token 32/32 一致；4 板串成 first → mid → mid → last（`6.14`） |
| 長對話 q8_0、每人各自 4K，24 / 32 人 | 管線 11.10 / **12.98 t/s**（資料平行最多 16 人 10.98），32 人時前段剩 3.7 GB、後段 6.9 GB（`6.13`） |
| 重複量測 | 同一次載入內 3 次標準差 ≤ 0.006 t/s；跨天 32x2 為 24.88 / 24.76 / 24.79（0.25%）。短對話 16 / 32 人：管線 18.49 / 24.79，資料平行 18.15 / 24.64 t/s（`results/6.15_repeatability.md`） |
| 切點 34 / 35（短對話 f16） | 32x2 **25.43** / 25.56、64x2 **25.66** / 25.74 t/s（比切點 33 快 2.5–3.2%）；忙碌 34 層 95% / 98%、35 層 98% / 96%（瓶頸換到前段）。切點 34 的容量（前段限制）q8_0 49 / 39 / 31 / 14 人、f16 26 / 20 / 16 / 7 人（比 33 少 0–2 人）。長對話（q8_0、各自 4K）切點 34 反而慢約 2%（8 人 9.54、16 人 10.51 t/s；前段 99% 忙碌），32 人因學校斷電未量。**預設切點維持 33**（`results/6.16_split_point_34_35.md`） |
| 長時間滿載（2026-11-19） | 兩板用 100 W 電源連續滿載約 78 分鐘（長對話測試），最高 72 / 75°C、記憶體正常；之後學校斷電讓 node2 停止（node1 與交換器沒斷電），不是板子問題。可視為 1 小時以上滿載穩定的初步證據（`6.16`） |
| 系統設定與調校（2026-11-19） | 開機自動 `performance`、swappiness 100 → 10、node2 向 node1 對時、標準答案移到 node1 `~/stage_ref_31b.bin`（`board_setup.sh`）。`OMP_WAIT_POLICY=ACTIVE`：管線短對話 32 / 64 人 24.75 / 25.07 → 25.10 / 25.24 t/s（+0.7–1.4%），再加 `GOMP_CPU_AFFINITY=0,1,6-11` 為 25.16 / 25.29（+0.9–1.7%）。ubatch 256 / 512 / 1024 對 prompt 處理無影響（13.9 t/s）。權重重排已全部啟用（`results/6.17_board_setup_and_tuning.md`） |
| KV q4_0 與前段 mmap（2026-11-19） | q4_0 容量：管線每人 1K/4K/8K/32K **97 / 77 / 61 / 27 人**（q8_0 的 1.9 倍），資料平行 40 / 30 / 22 / 10 人；但長對話 8 / 16 / 32 人 9.28 / 10.15 / 12.36 t/s（比 q8_0 慢約 5%）；**48 人（q8_0 裝不下）11.96 t/s**，比 32 人還慢，總吞吐已到頂，連續滿載 3 小時 40 分穩定，top-1 57/61、最大差 5.85。前段 mmap（swappiness 10）容量 +10–14%（q4_0 4K 85 人），省下的是詞嵌入表 1.4 GB；swap 只增加 27–48 MB；載入 +76%。預設維持 q8_0 + dio（`results/6.18_mmap_and_q4_kv.md`） |
| **停用 NPU 後的容量（2026-11-21，可用 31 GB）** | q8_0 每人 1K/4K/8K/32K：兩板管線 **75 / 60 / 47 / 21 人**，資料平行 **46 / 36 / 28 / 12 人**（**1.63–1.75 倍**，原本 2.6–3.5 倍）；f16 管線 40 / 31 / 25 / 11、資料平行 24 / 18 / 14 / 6 人（1.67–1.83 倍）。**之後的容量比較一律用這組數字**。**速度不變**：短對話 32x2 25.17 / 25.16 t/s（`6.17` 為 25.10）。第一次量時 node1 中途斷電（使用者不小心關掉，不是當機），重跑正常（`results/6.21_capacity_without_npu.md`） |
| **停用 NPU 後的長對話（2026-11-23，q8_0、各自 4K）** | 同人數資料平行略快：32 人資料平行 **13.37** vs 管線 12.95、36 人 11.83 vs 11.53 t/s（0.97 倍）。管線 48 / 60 人 12.53 / 11.69 t/s（資料平行裝不下）。**`6.13` 的「長對話管線吞吐較高」已不成立，管線的優勢只剩容量（1.67 倍）**；總吞吐 12–13 t/s 封頂。每批 16 / 24 人快、18 / 30 人慢約 10%（兩種配置都一樣，原因見 `6.23`）（`results/6.22_long_context_without_npu.md`） |
| **批次大小與核心數（2026-11-26，單板）** | 生成吞吐 B=16 **12.57**、17 11.12、18 **10.18**、20 12.03、24 11.78、30 **10.34**、32 **12.64** t/s（18 人每步比 20 人慢、30 人比 32 人慢）。**原因（原始碼佐證）**：Q4_0 i8mm 的 gemm 每 16 個 token 一組讀一遍權重，剩下每 4 個一組，再剩下的 1–3 個逐一 gemv 各讀一遍；每步 ≈ 1.27 s × 16 組 + 0.39 s × 4 組 + 0.25 s × 單個。**批次取 16 的倍數，至少 4 的倍數**；也解釋了 6.2 的 B=2 偏低。12 核（含 4 小核）prefill 比 8 大核慢 31–35%（pp512 10.15 vs 14.78、pp2048 8.13 vs 12.52），維持 8 大核（`results/6.23_batch_size_and_cores.md`） |
| **管線長對話改用好的 micro-batch（2026-11-27，q8_0、各自 4K）** | 48 人 3 × 16 **13.10 / 13.11** vs 2 × 24 12.61 vs 4 × 12 11.29 t/s；60 人 3 × 20 **12.83** vs 2 × 30 11.71；56x2 12.49。**坐滿時管線 60 人 12.83 vs 資料平行 36 人 11.83 t/s：人數 1.67 倍、吞吐 1.08 倍**（資料平行每板 18 人是慢的批次）。「12–13 t/s 封頂、人越多越慢」要修正。32x2 一次 12.48（後段忙碌 94%，單次異常，另一次 13.02）（`results/6.24_pipeline_microbatch_16.md`） |
| **詞嵌入 / 輸出層改 Q4_0（2026-11-27）** | `token_embd`（同時是輸出層）Q8_0 → Q4_0，其餘張量不變（`models/gemma-4-31B-it-Q4_0-embq4.gguf`）。短對話兩邊都快約 9%：管線切點 33 32x2 25.17 → 27.49，資料平行每板 16 人 12.51 → 13.58 t/s。後段不再是瓶頸，**切點改 32 最快：32x2 28.29、64x2 28.33 t/s**（忙碌 98% / 97%），比資料平行 32 人 27.15 快 4.2%（原模型 0.6%）。完整模型省 1,345 MiB（載入兩份），管線每段省 672 MiB：q8_0 容量管線切點 32 **81 / 64 / 50 / 22**、資料平行 **52 / 40 / 30 / 12 人**（1.56–1.83 倍）。準確度 61 列 60 列 top-1 相同、最大誤差 1.79，生成 32/32 相同（`results/6.25_token_embd_q4_0.md`） |
| **長對話坐滿、新模型（2026-11-28，q8_0、各自 4K，切點 32）** | 管線 64 人（64x4）**13.46** vs 資料平行 40 人（每板 20）**13.58 t/s**：**吞吐持平（0.99 倍），人數 1.60 倍**；`6.24` 的「1.08 倍」是資料平行每板 18 人（慢批次）造成的，已更正。管線 32x2 / 48x3 / 60x3 / 64x2 為 13.36 / 13.45 / 13.10 / 13.40（比原模型快 2–3%）。每人生成資料平行 0.34、管線 0.21 t/s；開頭處理 18.2 vs 16.5 t/s。前段 99% 忙碌，64 人時剩 801 MiB；無 swap，最高 76°C。top-1 59/61（`results/6.26_long_context_full_embq4.md`） |
| **切點 31 與資料平行 32 人（2026-12-02 – 12-03，新模型、q8_0、各自 4K）** | 切點 31 長對話 32x2 / 48x3 / 64x4 **13.58 / 13.71 / 13.72 t/s**（切點 32 +1.6–1.9%），忙碌 98–99% / 98–99%（兩段平衡）。資料平行 32 人（每板 16）**13.96 t/s**（每板 20 人 13.58）：同 32 人管線 0.97 倍，坐滿 64 vs 40 人 1.01 倍。切點 31 容量 q8_0 **85 / 67 / 52 / 22 人**（切點 32：81 / 64 / 50 / 22；資料平行 1.63–1.83 倍），f16 45 / 35 / 27 / 12。短對話切點 31 慢 1.1–1.8%（`6.25`）。最高 79°C，無 swap。12-02 網路斷約 10 小時，腳本改為 SSH 連續失敗 10 分鐘就停止（`results/6.27_split31_and_dp32.md`） |
| **llama.cpp 原生 RPC 對照組（2026-12-03，兩板、短對話）** | node1 前 32 層 + node2 `ggml-rpc-server`（`-ngl 28`）：生成 1 / 4 / 8 / 16 / 32 人 2.14 / 5.44 / 5.83 / 6.50 / **6.52 t/s**，prefill 7.6–10.0 t/s。**32 人只有單板（13.59）的 0.48 倍，管線（28.29）是 RPC 的 4.3 倍**。原因：依序執行 + `ggml-rpc.cpp` 沒有 repack 緩衝區，遠端權重走不到 i8mm 重排 gemm；單板 `--no-repack` 生成 4 人以上只剩約 4.2 t/s、prefill 4.66 t/s（重排 15.7）。「一半重排 + 一半不重排依序相加」推算與實測差 ≤1.4%。node2 單板重排測試最高 80°C（`results/6.28_rpc_baseline.md`） |
| **連續批次 + 分段 prefill（2026-12-05，`llama-pp-stage --serve`，q8_0、切點 31）** | E1（48 人生成中來 1 個 4K 新人）：`stw` 新人首字 259.5 s、其他人停約 260 s；`mix48` 首字 334.0 s（+29%）、其他人最長間隔 13.7 s；`mix16` / `mix112` / `mix240` 首字 529 / 281 / 267 s、最長間隔 7.0 / 27 / 52 s。混合批次比直接相加只快 3–8%：**只是重新分配等待，不省計算量**。E3（空系統 1 人 4K）：管線首字 **257.8 s** vs 單板 **435.7 s（1.69 倍）**。E2（Poisson，每人 4K + 256）：每小時 6.7 / 11.5 人兩政策首字相近（約 269 / 320 s）；17.7 人時超載（系統人數增到 11），`stw` 生成最長停 2388 s、`mix48` 9.1 s，首字平均 530 vs 546 s。推測可持續約每小時 12–13 人。建議預設 `mix48`（`results/6.29_continuous_batching.md`） |
| **推測解碼（Gemma 4 MTP 草稿），node3 單板（2026-12-08）** | 草稿長度 3：1 人 2.15 → **4.03 t/s（1.88 倍）**，輸出 48/48 與不用草稿逐字相同；草稿 2 / 4 只有 0.95 / 1.32 倍。原因同 `6.23`：驗證 1 + 3 = 4 個 token 剛好一組 gemm，每步成本只有單 token 的 1.21 倍（推算）。2 人時草稿 3 仍快 1.71 倍（2.70 → 4.62 t/s），**4 人同時時都變慢**（7.42 → 5.48 / 6.40 / 5.21 t/s）。接受率 0.34–0.51。node3 不用草稿時 1 人 2.20、4 人 7.42 t/s，與其他兩板相同（`results/6.30_speculative_mtp_node3.md`） |
| **多輪對話 E4（2026-12-08 – 12-09，64 個對話 × 6 輪，1000 token 開頭 + 每輪 64 / 生成 128）** | 管線（64 座位，`mix48`）384 輪 9,185 s 做完，生成 **5.35 t/s**，之後各輪首字中位數 **13 s**、0 次重算；`llama-server` 資料平行（每板 20 座位，記憶體上限）坐不下，266 輪中 265 輪整段重算（397K token），首字中位數 **1,788 s**、生成 **1.75 t/s**，6 小時只做完 330 輪。容量差（`6.27`）在實際使用時變成約 3 倍吞吐、百倍首字。`llama-server` 需 `--ctx-checkpoints 0`（否則每板 20 座位記憶體不足）+ 一行修正才能沿用座位 KV（`results/patches/llama-server-swa-pos0.patch`）。**40 個對話（資料平行剛好坐得下）時反過來**：兩邊 0 次重算、首字中位數都約 10 s，但每輪回覆資料平行 274 s、管線 442 s（管線慢 1.54 倍）。**48 個對話**資料平行就 92% 重算、首字中位數 599 s（管線 10.3 s），每輪回覆 3,612 vs 541 s：交叉點就在資料平行的座位數（懸崖），管線 40 → 64 個對話只是逐漸變慢（`results/6.31_multiturn_e4.md`） |

**進度總報告**：`results/REPORT_2026-11-13.md`。

**供電**：node2 原本的 60 W 電源線在長時間 8 核滿載時會讓整台當機；2026-11-18 換上新線後，32x2 與 pp5 都完整跑完（最高 73°C）。2026-11-19 兩板連續滿載約 78 分鐘正常（最高 75°C），之後因學校斷電中斷。每張板子都要用 PD 20V⎓5A（100 W）的電源。前段程序要加 `timeout`，後段當機時才不會無限等待。**2026-12-03、12-05 node1 兩次在 E1 滿載 11–20 分鐘後突然斷線**（最後記錄可用 5 GB、78°C、無 swap）；使用者對調兩板電源後連續約 6.5 小時正常，推測是 node1 原本那組電源或線（`6.29`）。若之後 node2 在滿載時當機，就確定是那組電源。

**網路共用**：電腦用 Wi-Fi 上網，共用設定為「Wi-Fi → 乙太網路」，乙太網路為 192.168.137.1。**交換器不可接到學校網路**（ICS 會在學校網路上發 DHCP，導致電腦斷網）。板子因此能上網（2026-11-19 時兩板都連不上外網）；node2 向 node1 對時。

**注意**：`llama_context_default_params()` 的 `swa_full` 預設為 `true`（滑動視窗層的 KV 開到整個上下文），llama-server 等工具預設為 `false`。自寫工具量容量時要設 `swa_full = false`。

**預設（2026-11-28 使用者確認）**：管線與資料平行一律用 `models/gemma-4-31B-it-Q4_0-embq4.gguf`，管線切點 32；`pp_run.sh`、`cap_run.sh`、`dp_run.sh` 的預設已改（原模型用 `PP_MODEL` / `CAP_MODEL` / `DP_MODEL` 指定）。之後的比較以 `6.25`、`6.26` 為基準。**2026-12-03 使用者確認預設切點改為 31**（`6.27`：長對話 +1.6–1.9%、容量 +0–4 人；短對話 32x2 27.79、64x2 28.03 t/s，比切點 32 慢 1.1–1.8%，仍比資料平行 27.15 快 2.4%）；`pp_run.sh`、`cap_run.sh` 預設已改，切點 32 用第 4 個參數指定。

**最新交接：`HANDOFF_2026-12-05.md`（先讀，第 0 節是 12/08 更新）。** 項目 5（連續批次 + 分段 prefill）E0–E3 已完成（`6.29`）：分段 prefill 只重新分配等待、不省計算量；低負載首字管線比單板快 1.69 倍；超載時 `mix48` 讓生成最長間隔從 2388 s 降到 9 s。剩下的（E4 多輪 + `llama-server` 資料平行基準、各自開頭確認）要問使用者。

**下一步**：長對話坐滿比較已完成（`6.26`、`6.27`：吞吐持平、人數 1.6–1.7 倍）。預設切點已改 31（2026-12-03 使用者確認，`6.27`）。兩板 RPC 對照組已完成（`6.28`：管線是 RPC 的 4.3 倍）。`pp_run.sh` 用 `PP_MODEL=models/...gguf` 指定模型。管線 micro-batch 數要依人數選，讓每批是 16 的倍數，至少要是 4 的倍數（48 人 3 批、60 人 3 批，`6.24`）；（可選）資料平行 36 人改兩板 20 + 16 人確認上限；`--no-kvu`（需 `results/patches/llama-context-embd-all.patch`，兩板已套用，預期收益 ≤5%）。量測變異約 0.05%（同次載入）/ 0.25%（跨天），每個組態量 1 次即可。`llama-batched-bench` 不加 `-kvu` 時，`-c` 除以人數就是每區上下文，`-c` 加大會讓滑動視窗層 KV 跟著變大（`-c 8192`、每板 16 人會記憶體不足）。`llama-pp-stage` 新增 `--role mid`（`-s A -e B --stage-id k`）、`--distinct`、`--kv-type`、`--no-kvu`、`--mmap`；`llama-cap-test` 新增 `--kv-type`、`--no-kvu`、`--mmap`。協調腳本在 `results/scripts/`。交接文件：`HANDOFF_2026-11-19.md` + `HANDOFF_2026-11-21.md` + `HANDOFF_2026-12-05.md`（最新，衝突時以它為準）。node1 有 4 GB swap（swappiness 已從 100 降到 10），記憶體接近極限的實驗仍可能被監控程式停止。標準答案在 node1 `~/stage_ref_31b.bin`（重開機不會消失）；若要重新產生，用 `llama-stage-test --mode ref`（約 10 分鐘）。管線前加 `PP_ENV="OMP_WAIT_POLICY=ACTIVE"`（`pp_run.sh`）可快約 1%。

開機後調頻會自動是 `performance`（`cpu-performance.service`），不用再跑 `~/set_perf.sh`。監控腳本 `~/wd_mem.sh` 會記錄最高溫度，並每筆立即寫入磁碟。

---

## 6. 本週待辦（依優先順序）

完成每一項後，在 `~/llama.cpp/results/` 留下原始記錄，並在本機產生一份簡短的 markdown 摘要（表格 + 原始檔路徑 + 你的解讀），方便使用者帶回規劃對話。

### 6.1 補齊節點資訊
執行第 1 節的檢查指令，補完節點表。

### 6.2 並發 2 異常偏低的原因
B=2 只比 B=1 快 20%，B=4 卻快 3.6 倍，兩次量測皆重現。假設：`i8mm` 加速路徑以 4 列為單位，批次未達 4 時退回慢路徑。

```bash
taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m models/gemma-4-31B-it-Q4_0.gguf \
  -c 4096 -npp 128 -ntg 32 -npl 1,1,2,3,4,5,6,8 -t 8
```

第一列為暖機，不採用。回報 S_TG 是否在 4 的倍數時明顯較高。若成立，可再到 ggml CPU 後端原始碼中找出對應的批次門檻作為佐證。

**已解決（2026-11-26，`results/6.23_batch_size_and_cores.md`）**：假設成立。`repack.cpp` 的 `forward_mul_mat_one_chunk` 把 `nrows % 4` 個剩下的 token 逐一交給 `gemv`；NEON i8mm 的 gemm 每 16 個一組，再 4 個一組。B=2、3 是逐 token 讀權重。B=1–6 沒有另外量，B=8–32 的結果與這個模型一致。

### 6.3 四板統一 llama.cpp 版本
目標 commit：`330f0189c`。每張板子：`git status`（有修改就停下來問）→ `git fetch origin` → `git checkout 330f0189c` → 刪除並重建 `build-cpu-opt`（第 4 節）→ 驗證。若出現 `reference is not a tree`，先 `git fetch --unshallow`。需要板子能連外網。

### 6.4 修正後版本的單板數據重測（在 node1）
- 31B 執行緒掃描：`llama-bench -t 2,4,6,8 -p 64 -n 32 -r 3 -lm none`（綁 8 大核）
- MoE 8 核 vs 12 核：`taskset -c 0,1,6-11 ... -t 8` 與 `taskset -c 0-11 ... -t 12`，各 `-p 512 -n 64 -r 5 -lm none`
- 分開量測 `performance` 與 `-lm none` 各自的效果（請使用者切換調頻模式）

### 6.5 節點間網路延遲
在兩張板子之間量 `ping -c 50` 與 `iperf3`（若未安裝，先確認能否連外網再請使用者安裝）。記錄 `ethtool enp49s0 | grep Speed`。

### 6.6 切層可行性驗證（風險最高，上限 2–3 天）
目標：讓一個程序只執行模型的第 a 到 b 層，輸入隱藏狀態、輸出隱藏狀態，串接兩段後的最終 logits 與單板完整模型一致（容許數值誤差）。
候選路線：`llama_batch` 的 `embd` 欄位可直接輸入向量；修改 Gemma 的模型建構程式碼，使其支援指定層範圍並跳過首尾的 Embedding / LM Head。注意 Gemma 的滑動視窗注意力、各層 KV head 數不同、embedding 縮放等細節。
先閱讀原始碼並提出實作方案與工作量估計，經使用者同意後再開始修改。改動放在獨立的 git branch，不要動 `master`。
若 3 天內無法讓兩段輸出與完整模型一致，回報卡住的地方，專題將改走 llama.cpp 原生 RPC 的備案。

---

## 7. 回報方式

- 數字要附單位、重複次數、標準差或 5 次個別數值。
- 明確區分「實測」與「推測」。推測要說明如何驗證。
- 出現異常結果時，先檢查第 3 節的規則是否都有遵守（版本、調頻、綁核、是否有其他程式在跑），再下結論。
