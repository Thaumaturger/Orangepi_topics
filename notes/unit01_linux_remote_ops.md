# 單元 1：Linux、Shell 與遠端操作（完整入門筆記）

> 目標：讀完之後，你能自己 SSH 進板子、看懂並修改專案裡所有的 `.sh` 腳本、在背景跑實驗、判斷實驗為什麼失敗。
> 每一節最後的「**專案中**」說明這個技術在專題裡用在哪裡。
> 標示「（板子實測）」的數字，是 2026-11-19 從 node1 / node2 直接讀到的。

目錄
1. Linux 系統基本觀念
2. Shell（bash）語法
3. 文字處理工具
4. 程序、訊號與背景執行
5. SSH 與遠端操作
6. CPU：拓樸、調頻、綁核
7. 記憶體：快取、swap、OOM、PSI
8. 儲存裝置
9. 網路基礎
10. 時間與時鐘
11. Git
12. 編譯 C/C++：GCC 與 CMake
13. 專案腳本逐行解析
14. 出問題時的排查流程
15. 速查表
16. 練習題與解答

---

## 1. Linux 系統基本觀念

### 1.1 一切從「檔案樹」開始
Linux 沒有 C:、D: 這種磁碟代號，所有東西都掛在同一棵樹 `/` 底下。

| 路徑 | 內容 | 專案中的例子 |
| --- | --- | --- |
| `/home/orangepi`（`~`） | 使用者的家目錄 | `~/llama.cpp`、`~/run_bench.sh` |
| `/tmp` | 暫存，**重開機就清空** | 標準答案原本放在 `/tmp/stage_ref_31b.bin`，每次開機都要花 10 分鐘重產；2026-11-19 起移到 `~/stage_ref_31b.bin` 就不會消失 |
| `/proc` | 核心即時產生的「虛擬檔案」，讀它就是在問核心 | `/proc/meminfo`、`/proc/pressure/memory` |
| `/sys` | 硬體與驅動的設定介面，也是虛擬檔案 | `/sys/devices/system/cpu/cpufreq/...` |
| `/dev` | 裝置檔 | `/dev/null`（丟棄所有寫入的黑洞） |
| `/etc` | 系統設定檔 | `/etc/hostname`、`/etc/ssh/` |
| `/usr/bin`、`/bin` | 系統指令 | `taskset`、`awk` |

重點觀念：**「讀檔案」就能查硬體狀態，「寫檔案」就能改設定**。例如
`cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor` 是查調頻模式，
`echo performance > 同一個檔案` 就是改調頻模式（要 root）。

### 1.2 路徑
- 絕對路徑：從 `/` 開始，例如 `/home/orangepi/llama.cpp`。
- 相對路徑：從「目前目錄」開始，例如 `models/xxx.gguf`。所以腳本裡常先 `cd ~/llama.cpp`。
- `~` = 家目錄，`.` = 目前目錄，`..` = 上一層。
- `pwd` 印出目前目錄；`cd -` 回到上一個目錄。

### 1.3 使用者、權限與 sudo
- 一般使用者 `orangepi` 不能改系統設定；`root` 可以。
- `sudo 指令`：用 root 身分執行一次，需要輸入**自己的**密碼。
- 權限欄位：`ls -l` 看到 `-rwxr-xr-x`，三組分別是擁有者 / 群組 / 其他人的 讀(r) 寫(w) 執行(x)。
- `chmod +x script.sh` 讓腳本可以直接用 `./script.sh` 執行；不給執行權限也能用 `bash script.sh` 執行。
- `sudo echo x > /root/file` **不會成功**：`>` 是目前 shell（一般使用者）處理的，不是 sudo。正確寫法是 `echo x | sudo tee /root/file`。

**專案中**：`set_perf.sh` 正是用 `echo performance | sudo tee ...` 這個寫法。Claude 無法輸入 sudo 密碼，所以這一步一定是你自己做。

### 1.4 套件管理（Ubuntu）
```bash
sudo apt update              # 更新套件清單（需要網路）
sudo apt install iperf3      # 安裝
apt list --installed | grep iperf
which iperf3                 # 指令在哪裡；找不到就沒有輸出
```

### 1.5 查說明
- `man 指令`（按 `q` 離開，`/關鍵字` 搜尋）
- `指令 --help`
- llama.cpp 的工具：`./build-cpu-opt/bin/llama-bench --help`

---

## 2. Shell（bash）語法

Shell 是「把你打的字解析成程式呼叫」的程式。板子上用 bash；本機 Git Bash 也是 bash；PowerShell 語法完全不同（見 5.7）。

### 2.1 指令的組成
```
taskset -c 0,1,6-11 ./llama-bench -m model.gguf -t 8
└指令┘ └──────────── 參數（以空白分隔）────────────┘
```
Shell 先做完「展開」（變數、萬用字元、引號處理），才把結果交給程式。程式看不到引號，只看到切好的參數。

### 2.2 變數
```bash
NAME=test            # 等號兩邊不能有空白！ NAME = test 會被當成執行 NAME 指令
echo $NAME           # test
echo "${NAME}_01"    # test_01；變數後面緊接文字時要用 {} 標出邊界
export MODEL=x.gguf  # export 後，子程序（被呼叫的程式）也看得到
```

**特殊變數**（專案腳本大量使用）：

| 變數 | 意義 | 專案中 |
| --- | --- | --- |
| `$0` | 腳本名稱 | |
| `$1`, `$2` … | 第 1、2 個參數 | `run_bench.sh` 的 `NAME=$1` |
| `$@` / `$*` | 全部參數 | `CMD="$*"` |
| `$#` | 參數個數 | |
| `$?` | **上一個指令的結束代碼** | `rc=$?` |
| `$!` | 最後一個放到背景的程序 PID | `P=$!` |
| `$$` | 目前 shell 自己的 PID | |

`shift`：把參數左移一格（`$2` 變 `$1`）。`run_bench.sh` 先取走名稱，再 `shift`，剩下的全部就是要執行的指令。

### 2.3 字串處理（參數展開）
```bash
f=results/pp4k_first_1118_1553.log
echo ${f%.log}     # results/pp4k_first_1118_1553   刪掉結尾最短符合
echo ${f%%_*}      # results/pp4k                  刪掉結尾最長符合
echo ${f#*/}       # pp4k_first_1118_1553.log       刪掉開頭最短符合
echo ${f##*/}      # 同上（只有一個 /）；常用來取檔名
echo ${VAR:-預設}  # VAR 沒設定時用預設值
x=12.34; echo ${x%.*}   # 12   取整數部分
```
**專案中**：`wd_mem.sh` 用 `${PF%.*}` 把 PSI 的 `12.34` 變成整數 `12`（bash 只能比較整數）；協調腳本用 `${f%.log}.out` 從 `.log` 檔名推出 `.out` 檔名。

### 2.4 引號（最重要）
| 寫法 | 變數會展開嗎 | 用途 |
| --- | --- | --- |
| `'單引號'` | 不會，完全照字面 | 要把內容原封不動交出去（例如交給 ssh） |
| `"雙引號"` | 會展開 `$變數`、`$(指令)` | 要展開，但不要被空白切開 |
| 沒有引號 | 會展開，**而且會依空白切開、展開萬用字元** | 盡量避免用在變數上 |
| `\字元` | 跳脫單一字元 | `\$` 表示字面的 `$` |

```bash
F="my file.txt"
ls $F       # 變成 ls my file.txt → 兩個參數，找不到檔案
ls "$F"     # 一個參數，正確
```
規則：**用到變數時，預設都加雙引號**。

### 2.5 指令替換與算術
```bash
NOW=$(date +%m%d_%H%M)        # 執行指令，把輸出當字串
echo "results/x_$NOW.log"
echo $((3 + 4 * 2))           # 11；只能做整數運算
SW=$((SW - S0))
echo "scale=2; 17/8" | bc     # 小數運算要用 bc 或 awk
```

### 2.6 輸入輸出重導（I/O redirection）
每個程式一開始有三條管道：

| 編號 | 名稱 | 預設 |
| --- | --- | --- |
| 0 | stdin（標準輸入） | 鍵盤 |
| 1 | stdout（標準輸出） | 螢幕 |
| 2 | stderr（標準錯誤） | 螢幕 |

```bash
cmd > out.txt        # stdout 寫入檔案（覆蓋）
cmd >> out.txt       # stdout 附加到檔案結尾
cmd 2> err.txt       # stderr 寫入檔案
cmd 2>> err.txt      # stderr 附加
cmd > all.txt 2>&1   # stdout 寫入檔案，stderr 也導到「stdout 現在指向的地方」
cmd 2>&1 > all.txt   # ⚠ 順序錯：stderr 指向的是「原本的」stdout（螢幕）
cmd > /dev/null      # 丟棄輸出
cmd < /dev/null      # 不給任何輸入（讀到就是檔案結尾）
cmd | tee file       # 同時印在螢幕並寫入檔案
```

**專案中**：llama.cpp 把**結果**印到 stdout，把**載入過程、警告、錯誤**印到 stderr。`run_bench.sh` 刻意分開：stdout → `.out`，stderr → `.log`。

### 2.7 管線（pipe）與它的陷阱
`A | B`：A 的 stdout 接到 B 的 stdin。**只有 stdout 會進管線，stderr 照樣印到螢幕（或消失在背景裡）。**

陷阱 1：`$?` 只拿到**最後一個**指令的結束代碼。
```bash
./llama-bench ... | grep "t/s"
echo $?      # 這是 grep 的結果，不是 llama-bench 的！
echo "${PIPESTATUS[@]}"   # 每一段各自的結束代碼，例如 "137 1"
set -o pipefail           # 任一段失敗，整條管線就算失敗
```
陷阱 2：`grep` 會把錯誤訊息過濾掉，你只看到「沒有結果」，不知道其實程式崩潰了。
這就是 `CLAUDE.md` 規則 5「**先存完整輸出，再從檔案 grep**」的原因。

### 2.8 串接指令
```bash
A ; B      # 不管 A 成功與否，都執行 B
A && B     # A 成功（結束代碼 0）才執行 B
A || B     # A 失敗才執行 B
cd ~/llama.cpp || exit 1   # 進不去就整個腳本結束（run_bench.sh 第 5 行）
```

### 2.9 條件判斷
```bash
if [ "$RC" -eq 0 ]; then echo ok; elif [ "$RC" -eq 137 ]; then echo OOM; else echo fail; fi
```
| 數字比較 | 字串比較 | 檔案測試 |
| --- | --- | --- |
| `-eq` 等於、`-ne` 不等於 | `=` 相等、`!=` 不等 | `-e` 存在 |
| `-gt` 大於、`-ge` 大於等於 | `-z` 空字串 | `-f` 是一般檔案 |
| `-lt` 小於、`-le` 小於等於 | `-n` 非空字串 | `-s` 存在且不是空檔 |

- `[ ]` 內部前後一定要有空白：`[ "$a" -gt 3 ]`。
- `[[ ]]` 是 bash 加強版，支援 `&&`、`=~` 正規表示式，變數不加引號也比較安全。
- `if` 其實是在判斷「指令的結束代碼」，所以可以直接寫 `if pgrep -x llama-bench >/dev/null; then ...`。

**專案中**：協調腳本的 `$SSH node1 "test -s $REF" || { echo missing; exit 3; }` 就是「檔案存在且非空」的檢查。

### 2.10 迴圈
```bash
for n in node1 node2; do ssh $n hostname; done
for i in $(seq 1 90); do ...; sleep 20; done     # 最多重試 90 次
while kill -0 "$P" 2>/dev/null; do ...; done      # 程序還活著就繼續
for f in results/*.log; do echo "$f"; done
```
`break` 跳出迴圈、`continue` 跳到下一圈。
**專案中**：協調腳本用「`for i in $(seq 1 N)` + `sleep` + `break`」實作「最多等多久」的輪詢。

### 2.11 函式
```bash
busy() {                 # 定義
  $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"
  local rc=$?            # local：只在函式內有效
  [ $rc -eq 0 ] || [ $rc -eq 255 ]   # 函式的回傳值 = 最後一個指令的結束代碼
}
busy node1 pp4kq8b_first && echo still running
```

### 2.12 腳本檔案
```bash
#!/bin/bash              # 第一行 shebang：用哪個程式執行這個檔案
set -euo pipefail        # 建議：-e 出錯就停、-u 用到未定義變數就停、pipefail
```
- `set -e` 有例外（`if` 條件、`||` 左邊的指令失敗不會停），不能完全依賴。
- `bash -x script.sh`：逐行印出實際執行的指令，**除錯神器**。
- `bash -n script.sh`：只檢查語法，不執行。

### 2.13 Here-document（多行輸入）
```bash
cat > config.txt <<'EOF'
這裡的 $變數 不會展開（因為 'EOF' 有引號）
EOF
ssh node1 'bash -s' < local_script.sh     # 把本機腳本送到板子上執行
```

### 2.14 萬用字元（glob）
`*` 任意字串、`?` 任一字元、`[0-9]` 範圍。`policy*` 會展開成所有 `policy0 policy2 ...`。
**專案中**：`cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor` 一次讀全部 5 個調頻群組。

---

## 3. 文字處理工具

專案大量用這些工具從 log 抽出數字。

| 工具 | 用途 | 範例 |
| --- | --- | --- |
| `cat` | 印出整個檔案 | `cat x.out` |
| `head -n 5` / `tail -n 5` | 前 / 後 5 行 | `tail -5 results/x.log` |
| `tail -f` | 持續追蹤新增的行（Ctrl-C 離開） | `tail -f results/x.mem` |
| `less` | 分頁看大檔案（`q` 離開、`/` 搜尋） | `less x.log` |
| `grep` | 找出符合的行 | `grep -E "^# (start\|exit)" x.log` |
| `wc -l` | 計算行數 | |
| `sort` / `sort -n` | 排序（`-n` 依數字） | `sort -n` 找最高溫 |
| `uniq -c` | 合併相鄰重複行並計數（要先 sort） | `sort \| uniq -c` |
| `cut` | 依分隔符號取欄位，或取前幾個字元 | `cut -c1-160` |
| `tr` | 字元替換 | `tr '\n' ' '` 把多行變一行 |
| `awk` | 依欄位處理、計算 | 見下 |
| `sed` | 搜尋取代 | `sed 's/old/new/g'` |
| `xargs` | 把輸入變成參數 | `pgrep llama \| xargs ps -o pid,rss,cmd -p` |
| `find` | 找檔案 | `find ~/llama.cpp/results -name "*.log" -mmin -60` |
| `diff` | 比較兩個檔案 | |

**grep 常用選項**：`-E` 擴充正規表示式、`-i` 不分大小寫、`-v` 反向（不符合的行）、`-c` 計數、`-n` 顯示行號、`-r` 遞迴搜尋目錄、`-q` 安靜（只看結束代碼）、`-x` 整行完全符合、`-A 3` / `-B 3` 顯示前後 3 行。

**正規表示式最小集合**：`^` 行首、`$` 行尾、`.` 任一字元、`*` 前一項 0 次以上、`+` 1 次以上、`[0-9]` 字元範圍、`(a|b)` 或。

**awk 入門**：awk 把每一行依空白切成 `$1 $2 ...`，`NR` 是行號。
```bash
free -m | awk 'NR==2{print "avail="$7"M"}'          # 第 2 行的第 7 欄
awk '/MemAvailable/{print $2}' /proc/meminfo         # 找到含 MemAvailable 的行，印第 2 欄
awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{print t-f}' /proc/meminfo   # 算 swap 已用量
awk '{s+=$1} END{print s/NR}' nums.txt               # 平均
```
**專案中**：`run_bench.sh` 第 15、18 行、`wd_mem.sh` 第 7–9 行全部是 awk。

---

## 4. 程序、訊號與背景執行

### 4.1 程序（process）
- 每個執行中的程式都是一個程序，有唯一的 **PID**，也有一個父程序（**PPID**）。
- `bash -c "llama-bench ..."` 會產生兩層：`bash`（父）→ `llama-bench`（子）。

```bash
ps aux                         # 所有程序
ps -o pid,ppid,rss,etime,cmd -p 11616   # 指定欄位：RSS 記憶體(KB)、已執行時間
pgrep -a llama                 # 名稱含 llama 的程序，連同完整指令
pgrep -x llama-bench           # 名稱完全等於（⚠ 名稱最多 15 字元）
pgrep -f 'run_bench.sh pp4k'   # 比對完整指令列（可超過 15 字元）
pgrep -P 1234                  # PID 1234 的子程序
top / htop                     # 即時監看（q 離開；htop 可能需要安裝）
```
**15 字元限制**：核心只存程序名稱的前 15 個字元。`llama-batched-bench` 存成 `llama-batched-b`，`llama-stage-test` 存成 `llama-stage-tes`。所以腳本裡寫 `pgrep -x llama-batched-b`，或改用 `pgrep -f`。

### 4.2 訊號（signal）
訊號是送給程序的「通知」。

| 編號 | 名稱 | 誰會送 | 能被程式攔截嗎 | 被它結束時的結束代碼 |
| --- | --- | --- | --- | --- |
| 1 | SIGHUP | 終端機 / SSH 斷線 | 可 | 129 |
| 2 | SIGINT | 按 Ctrl-C | 可 | 130 |
| 9 | SIGKILL | `kill -9`、**OOM killer** | **不可**，立即死亡 | 137 |
| 13 | SIGPIPE | 管線另一端關閉 | 可 | 141 |
| 15 | SIGTERM | `kill`（預設）、`timeout` | 可（程式可以先收尾） | 143 |
| 0 | （不是訊號） | `kill -0` | — | 只檢查程序是否存在 |

```bash
kill 1234        # 送 SIGTERM，請它結束
kill -9 1234     # 送 SIGKILL，強制結束（最後手段）
kill -0 1234     # 存在就回傳 0
```

### 4.3 結束代碼（exit code）
程式結束時回傳 0–255 的數字：**0 = 成功，非 0 = 失敗**。

| 代碼 | 意義 | 在專案裡通常代表 |
| --- | --- | --- |
| 0 | 成功 | |
| 1 | 一般錯誤 | 參數錯、檔案找不到 |
| 2 | 用法錯誤 | |
| 124 | `timeout` 時間到 | 前段等不到後段（後段可能當機） |
| 126 | 有這個檔案但不能執行 | 少了 `chmod +x` |
| 127 | 找不到指令 | 路徑打錯、build 目錄錯 |
| 128+N | 被訊號 N 結束 | |
| 130 | Ctrl-C | 你手動中斷 |
| 137 | SIGKILL | **記憶體不足（OOM）** |
| 143 | SIGTERM | 被 `wd_mem.sh` 停掉 |
| 255 | ssh 本身連線失敗 | 板子沒開、網路斷 |

### 4.4 前景、背景、工作控制
```bash
cmd &          # 放到背景，馬上回到提示符號
jobs           # 列出這個 shell 的背景工作
fg %1          # 拉回前景
Ctrl-Z         # 暫停前景程式；bg 讓它在背景繼續
wait $P        # 等 PID $P 結束，並取得它的結束代碼
```

### 4.5 讓程式在 SSH 斷線後繼續跑
**問題**：SSH 斷線時，核心會對這個登入工作階段（session）送 SIGHUP，裡面的程式通常就會結束。

| 工具 | 作用 |
| --- | --- |
| `nohup cmd` | 讓 cmd 忽略 SIGHUP |
| `setsid cmd` | 讓 cmd 進入一個全新的 session，和 SSH 的 session 完全無關 |
| `disown` | 把背景工作從 shell 的清單移除，shell 結束時不會通知它 |
| `< /dev/null` | 不連到 SSH 的輸入（否則 ssh 可能卡著不結束） |
| `> /dev/null 2>&1` | 輸出不連到 SSH（否則 ssh 會等輸出關閉才結束） |

專案的標準寫法：
```bash
ssh node1 'cd ~/llama.cpp; setsid nohup bash ~/run_bench.sh 名稱 "指令" > /dev/null 2>&1 < /dev/null & disown'
```
看起來重複保險，是因為「ssh 指令結束後立刻返回」和「程式不被殺」兩件事都要成立。

**替代方案**：`tmux` / `screen`（終端機多工器）。開一個可以「離開再回來」的視窗，適合要互動操作的長任務。
```bash
tmux new -s exp      # 開新工作階段
# 執行東西…，按 Ctrl-b 再按 d 離開（程式繼續跑）
tmux attach -t exp   # 回來
```
專案選擇 `nohup + 檔案輸出`，是因為由 Claude 自動化操作時，檔案比互動視窗容易檢查。

### 4.6 `timeout`
```bash
timeout 3600 cmd       # 3600 秒後送 SIGTERM；結束代碼 124
timeout -s KILL 60 cmd # 改送 SIGKILL
```
**專案中**：前段一定加 `timeout`，後段當機時前段才不會永遠等在網路上。

### 4.7 systemd 與系統日誌（入門）
- Ubuntu 用 systemd 管理系統服務：`systemctl status ssh`、`systemctl status systemd-timesyncd`。
- `journalctl -b`：這次開機的系統日誌；`journalctl -b -1`：上次開機（看當機前發生什麼事，需要有保存日誌）。
- `dmesg` 或 `journalctl -k`：核心訊息。**被 OOM 殺掉時，這裡會有 `Out of memory: Killed process ...`**。
- `sudo dmesg -T`：時間顯示成人看得懂的格式（某些系統一般使用者不能讀 dmesg）。

---

## 5. SSH 與遠端操作

### 5.1 SSH 是什麼
SSH（Secure Shell）讓你加密地在遠端電腦上執行指令。兩種用法：
```bash
ssh node1                 # 互動登入，得到遠端的 shell
ssh node1 'uptime'        # 執行一個指令後結束（專案主要用這種）
```

### 5.2 金鑰登入（不用密碼的原理）
1. 本機產生一對金鑰：`ssh-keygen -t ed25519`
   - 私鑰 `~/.ssh/id_ed25519`：**絕不外流**。
   - 公鑰 `~/.ssh/id_ed25519.pub`：可以給別人。
2. 把公鑰加到板子的 `~/.ssh/authorized_keys`（Linux 上可用 `ssh-copy-id node1`；Windows 沒有這個指令，可手動附加）。
3. 之後登入時，板子用公鑰出題，本機用私鑰作答，不需要密碼。

**專案中**：已經設定好了，所以 `ssh node1` 不會問密碼。如果突然問密碼，表示金鑰或設定出了問題，要停下來處理。

### 5.3 `~/.ssh/config`
Windows 上的位置是 `C:\Users\<你>\.ssh\config`。範例：
```
Host node1
    HostName 192.168.137.30
    User orangepi
    IdentityFile ~/.ssh/id_ed25519
Host node2
    HostName 192.168.137.31
    User orangepi
```
設定之後，`ssh node1` 就等於 `ssh -i ~/.ssh/id_ed25519 orangepi@192.168.137.30`。

**`known_hosts`**：第一次連線時會記錄板子的「指紋」。重灌板子或 IP 換人用時會出現 `REMOTE HOST IDENTIFICATION HAS CHANGED`。確定是自己的板子後，用 `ssh-keygen -R 192.168.137.30` 刪掉舊紀錄。

### 5.4 常用選項
| 選項 | 作用 |
| --- | --- |
| `-t` | 配置一個終端機：遠端要問密碼（sudo）或互動時需要 |
| `-o BatchMode=yes` | 不允許任何互動（要密碼就直接失敗）——自動化必備 |
| `-o ConnectTimeout=15` | 15 秒連不上就放棄 |
| `-o ServerAliveInterval=30` | 每 30 秒確認連線還活著，避免長時間等待時被當成閒置斷線 |
| `-v` | 印出連線過程，除錯用 |
| `-L 8080:localhost:8080` | 本機埠轉發：在本機開 8080，就連到板子的 8080（例如看板子上的 llama-server 網頁） |

### 5.5 遠端指令的引號（第二次強調，因為最常錯）
```bash
ssh node1 'echo $HOME'     # 板子上展開 → /home/orangepi
ssh node1 "echo $HOME"     # 本機先展開 → 送過去的是 echo /c/Users/User
ssh node1 "echo \$HOME"    # 跳脫 $ → 板子上展開
```
一個指令有「兩層 shell」：本機 shell 先處理一次，ssh 把結果字串送到遠端，遠端 shell 再處理一次。
- 想讓**本機變數**進去：外層雙引號。
- 想讓**遠端變數**在遠端展開：外層單引號，或用 `\$` 跳脫。

### 5.6 複製檔案
```bash
scp results/patches/x.patch node1:~/              # 本機 → 板子
scp node1:~/llama.cpp/results/x.log results/raw/  # 板子 → 本機
scp -r node1:~/dir ./                              # 整個目錄
rsync -av node1:~/llama.cpp/results/ results/raw/  # 只複製有變動的（Windows Git Bash 預設沒有 rsync）
ssh node1 'cat ~/x.log' > x.log                    # 小檔案的簡便做法
```

### 5.7 Windows 本機的注意事項
- **兩種 shell 語法不同**：Git Bash 是 bash；PowerShell 的變數是 `$env:X`、沒有 `&&`（5.1 版）、引號規則也不同。專案的 `.sh` 都要在 Git Bash 執行。
- **換行字元 CRLF**：Windows 文字檔每行結尾是 `\r\n`，Linux 是 `\n`。在 Windows 編輯的腳本送到板子執行，會出現 `$'\r': command not found` 或 `bad interpreter`。
  - 檢查：`file script.sh` 會顯示 `with CRLF line terminators`。
  - 修正：`sed -i 's/\r$//' script.sh`，或在編輯器把換行設為 LF。
- 路徑：Git Bash 裡 `D:\NYCU` 寫成 `/d/NYCU`。

---

## 6. CPU：拓樸、調頻、綁核

### 6.1 查詢 CPU 資訊
```bash
nproc                       # 可用核心數：12
lscpu                       # 架構、核心型號、快取
cat /proc/cpuinfo           # 每顆核心的細節（CPU part 可以分辨 A720 / A520）
ls /sys/devices/system/cpu/cpufreq/        # 調頻群組
cat /sys/devices/system/cpu/cpufreq/policy0/related_cpus   # 這個群組包含哪些核心
```

### 6.2 這顆 SoC 的拓樸（板子實測）
| 調頻群組 | 核心編號 | 最高頻率 | 類型 |
| --- | --- | --- | --- |
| policy0 | 0, 1 | 2.6 GHz | Cortex-A720（大核） |
| policy10 | 10, 11 | 2.5 GHz | Cortex-A720 |
| policy6 | 6, 7 | 2.3 GHz | Cortex-A720 |
| policy8 | 8, 9 | 2.2 GHz | Cortex-A720 |
| policy2 | 2, 3, 4, 5 | 1.8 GHz | Cortex-A520（小核） |

這種大小核混合的設計叫 **big.LITTLE**（ARM 的術語，新一代叫 DynamIQ）：大核快但耗電，小核慢但省電。
注意：**核心編號不是連續的**，小核夾在中間（2–5），所以綁大核要寫 `0,1,6-11`。

### 6.3 調頻（cpufreq governor）
CPU 頻率會依負載動態調整，由 governor 決定策略：

| governor | 行為 |
| --- | --- |
| `performance` | 一律跑最高頻 |
| `powersave` | 一律跑最低頻 |
| `schedutil` | 依排程器回報的負載調整（新系統常見預設） |
| `ondemand` / `conservative` | 舊式的負載調整 |

```bash
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c   # 現況：5 performance
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq                     # 目前頻率（kHz）
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_available_governors         # 可選項
```
**為什麼量測一定要用 performance**：動態調頻時，程式剛開始跑頻率還沒升上來，而且不同時間頻率不同，數據會不穩、偏低。`performance` 讓每次量測的條件一樣。
這個設定**重開機就會恢復預設**。原本每次開機都要手動跑 `~/set_perf.sh`；2026-11-19 起改由開機服務 `cpu-performance.service`（systemd）自動設定。`set_perf.sh` 保留作為備用。

這是「把手動步驟變成開機服務」的典型例子：
```bash
systemctl status cpu-performance.service   # 看這個服務有沒有成功執行
systemctl is-enabled cpu-performance.service   # enabled = 開機會自動執行
```

### 6.4 綁核：`taskset`
```bash
taskset -c 0,1,6-11 cmd       # cmd 只能在這 8 顆核心上執行
taskset -cp 11616             # 查詢某個執行中程序被綁在哪些核心
```
**為什麼綁大核、用 `-t 8`**：llama.cpp 把每一層的矩陣運算平均切給所有執行緒，**每層結束都要等全部執行緒做完**（稱為 barrier 同步）。只要有一個執行緒跑在 1.8 GHz 的小核上，其他 7 個都要等它。所以 8 顆大核 + 8 個執行緒，通常比 12 核 + 12 執行緒快或差不多（單元 2 會看實測數字）。

### 6.5 負載與溫度
```bash
uptime        # load average: 8.40, 8.50, 7.81 = 過去 1 / 5 / 15 分鐘平均有幾個程序在跑或等待
```
- 板子實測：兩板 load 約 8，正好對應 8 個執行緒在跑實驗。
- Linux 的 load 也包含等待磁碟 I/O 的程序，所以 load 很高但 CPU 不忙時，常常是在等硬碟（例如 swap）。

```bash
cat /sys/class/thermal/thermal_zone*/temp   # 單位是千分之一 °C：71000 = 71°C
```
板子實測：node1 71°C、node2 72°C（實驗執行中）。溫度太高時 CPU 會自動降頻（thermal throttling），速度就會掉。

### 6.6 優先權（補充）
`nice -n 10 cmd`：降低優先權；`renice`：改執行中程序的優先權。專案沒有用，因為原則是「一張板子一次只跑一個量測」。

---

## 7. 記憶體：快取、swap、OOM、PSI

這是專題最核心的限制：模型 17 GB，KV cache 決定能服務幾個人。

### 7.1 `free` 怎麼讀（板子實測，單位 MB）
```
               total   used   free  shared  buff/cache  available
Mem:  (node1)  31681  22709   8790      66         569       8972
Swap: (node1)   4095      0   4095
```
| 欄位 | 意義 |
| --- | --- |
| total | 系統可見總量（約 31 GB） |
| used | 程式正在用的 |
| free | 完全沒用到的 |
| buff/cache | 檔案快取，**需要時可以回收** |
| available | **估計還能給新程式用多少**（≈ free + 可回收的快取） |

**判斷「還能放多少」要看 available，不是 free。**

### 7.2 `/proc/meminfo`
`free` 的原始資料來源，單位 KB：`MemTotal`、`MemAvailable`、`Cached`、`SwapTotal`、`SwapFree`、`AnonPages`（程式自己配置的記憶體）等。

### 7.3 page cache（檔案快取）
- 讀過的檔案內容會留在記憶體，下次讀就不用碰硬碟。
- 17 GB 的模型讀過一次，快取就可能佔 17 GB。快取理論上可以回收，但回收需要時間，記憶體緊張時會干擾量測。
- 清掉單一檔案的快取（不需要 root）：
  ```bash
  dd if=models/gemma-4-31B-it-Q4_0.gguf iflag=nocache count=0
  ```
  `count=0` 表示不讀任何資料；`iflag=nocache` 讓 dd 通知核心「這個檔案的快取可以丟掉」。
- 清掉全部快取（需要 root）：`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`。

### 7.4 mmap（記憶體映射）
- 程式可以把檔案「映射」到記憶體位址，用到哪段才從硬碟讀哪段，並和 page cache 共用。llama.cpp 預設用 mmap 載入模型，所以啟動很快。
- 缺點：記憶體不夠時，核心會把模型的某些頁丟掉，需要時再從硬碟讀回來，速度就會崩潰。這就是 `CLAUDE.md` 說「31B 上下文超過 65536 時，權重會反覆從硬碟讀回，單次載入要 10–21 分鐘」的原因。
- 專案的量測用 `-lm none`（不使用 mmap 的載入方式），把權重完整讀進一般記憶體，結果比較穩定。

### 7.5 RSS 與 VSZ
- **RSS**（Resident Set Size）：程序實際佔用的實體記憶體。看程式吃多少記憶體就看這個。
- **VSZ**：程序「申請」的虛擬位址空間，通常遠大於實際使用量，參考價值低。
```bash
ps -o pid,rss,vsz,cmd -p 11616          # RSS 單位 KB
grep -E "VmRSS|VmHWM" /proc/11616/status # VmHWM = 執行期間的最高 RSS
/usr/bin/time -v cmd                     # 執行結束後印出 Maximum resident set size
```

### 7.6 swap
- 記憶體不夠時，核心把不常用的資料搬到硬碟上的 swap 區，騰出空間。
- 硬碟（這裡是 USB 隨身碟）比記憶體慢上千倍，所以一旦開始大量 swap，程式會慢到幾乎停住。
- **swappiness**（0–200，預設 60）：越高，核心越傾向把資料搬到 swap。
  ```bash
  cat /proc/sys/vm/swappiness     # node1 原本 100，2026-11-19 降到 10
  swapon --show                   # 有哪些 swap 區
  ```
- 本專題的兩張板子不一樣：
  - node1：4 GB swap → 記憶體不夠時**變得極慢**。swappiness 原本是 100，很容易提早把資料搬去 swap，已降到 10（盡量用滿實體記憶體才動 swap）。
  - node2：沒有 swap → 記憶體不夠時**直接被殺**。

### 7.7 OOM killer
- 記憶體和 swap 都用完時，核心的 OOM killer 會挑一個程序（通常是用最多記憶體的）送 **SIGKILL** → 結束代碼 **137**。
- 確認方法：`dmesg | grep -i "out of memory"` 或 `journalctl -k | grep -i oom`。
- SIGKILL 不能攔截，所以程式來不及寫任何錯誤訊息——log 會突然中斷。這也是為什麼看結束代碼這麼重要。

### 7.8 PSI（Pressure Stall Information）
```bash
cat /proc/pressure/memory
some avg10=0.00 avg60=0.00 avg300=0.00 total=0
full avg10=0.00 avg60=0.00 avg300=0.00 total=0
```
- `some`：至少一個程序因為等記憶體而卡住的時間比例（%）。
- `full`：**所有**程序都卡住的時間比例（%）——代表整台機器實際上停擺。
- `avg10 / avg60 / avg300`：過去 10 / 60 / 300 秒的平均。
- 也有 `/proc/pressure/cpu` 和 `/proc/pressure/io`。
- 板子實測：兩板都是 0，表示目前的實驗沒有記憶體壓力。

**專案中**：`wd_mem.sh` 用 swap 增量和 PSI full 判斷「快要卡死」，在整台板子失去回應前主動停止實驗。

---

## 8. 儲存裝置

```bash
df -h /                   # 根目錄所在磁碟的容量與剩餘空間（系統碟是 54 GB USB 隨身碟）
du -sh ~/llama.cpp/models # 某個目錄佔多少空間
lsblk                     # 所有磁碟與分割區
ls -lh models/*.gguf      # -h 用 K/M/G 顯示大小
sha256sum file            # 計算雜湊；兩邊相同就表示檔案完全一樣
```
- 板子的系統碟是 USB 隨身碟，讀寫速度慢，這也是載入 17 GB 模型很花時間、swap 很慢的原因。
- 讀取速度可以這樣粗略量（先清快取）：`dd if=模型 of=/dev/null bs=16M status=progress`。

**專案中**：node2 的 31B 模型是從 node1 複製過去的，就是用 `sha256sum` 確認兩邊完全一樣。

---

## 9. 網路基礎

（單元 7 會深入談分散式推論的網路；這裡是操作必備的部分。）

### 9.1 IP 位址與子網路
- `192.168.137.30/24`：`/24` 表示前 24 位元（`192.168.137`）是網段，同一網段的機器可以直接互通。
- `192.168.x.x`、`10.x.x.x` 是私有位址，只能在區域網路內使用。
- **閘道（gateway）**：要連到其他網段（例如網際網路）時，封包要先送到它。

### 9.2 本專題的網路架構
```
網際網路 ← Wi-Fi ← [你的 Windows 電腦] 乙太網路 192.168.137.1
                                       │（Windows 網際網路連線共用 ICS：分配 IP、當閘道）
                                   [2.5GbE 交換器]
                                    │          │
                         node1 .30（enp97s0）  node2 .31（enp97s0）
```
- **ICS**（Internet Connection Sharing）：Windows 把 Wi-Fi 的網路分享給乙太網路，並在乙太網路上自動配發 `192.168.137.x` 的 IP（DHCP）。
- **交換器不能接學校網路**：否則 ICS 會在學校網路上發 DHCP，干擾別人，也導致你的電腦斷網。
- **DHCP**：自動分配 IP 的協定。

### 9.3 常用指令
```bash
ip -br addr                    # 簡要列出每張網卡的 IP（-br = brief）
ip route                       # 路由表，default 那行是閘道
ethtool enp97s0 | grep Speed   # 網卡協商到的速度（2500Mb/s）
ping -c 50 192.168.137.31      # 往返延遲（RTT），看 min/avg/max/mdev
iperf3 -s                      # 在一張板子開頻寬測試伺服器
iperf3 -c 192.168.137.31       # 在另一張板子量頻寬
iperf3 -c 192.168.137.31 -R    # 反方向
ss -tlnp                       # 有哪些程式在監聽哪個 TCP 埠（例如 llama-pp-stage 的 9000）
nc -zv 192.168.137.31 9000     # 測試能不能連到某個埠
nmcli connection show          # NetworkManager 的連線設定
```

### 9.4 單位：bit 和 byte
- 網路用 **bit/s**（b 小寫），檔案大小用 **Byte**（B 大寫），1 Byte = 8 bit。
- 2.35 Gbit/s ÷ 8 ≈ 294 MB/s。
- 實測：兩板 iperf3 雙向 2.35 Gbit/s、0 重傳、RTT 0.51 ms。

### 9.5 網卡名稱
`enp97s0`、`enp49s0` 是依 PCIe 位置命名的（en = Ethernet，p97 = PCI bus 97，s0 = slot 0）。這張板子有兩張 5GbE 網卡：
- `enp97s0` 接交換器。
- `enp49s0` 原本用來直連兩板，目前已拔除。

---

## 10. 時間與時鐘

```bash
date                        # 目前時間
date -Is                    # ISO 8601 格式，例如 2026-11-19T18:47:17+08:00（run_bench.sh 用這個）
date +%m%d_%H%M             # 1119_1847（結果檔名用這個）
timedatectl                 # 時區、NTP 是否同步
sudo date -s "2026-11-19 18:50:00"   # 手動設定（需要 root）
```
- **RTC**（Real-Time Clock）：主機板上靠小電池維持時間的晶片。這兩張板子**沒有 RTC 電池**，關機後時間就停住，下次開機從上次關機的時間繼續走。
- **NTP**：開機後透過網路向時間伺服器校時。Ubuntu 可以用 `systemd-timesyncd` 或 `chrony` 來做。
- 板子實測（2026-11-19 修正前）：同一時刻 node1 顯示 18:47，node2 顯示 05:05，因為 node2 的 NTP 被關閉了。那段期間 node2 的 log 時間不可信。
- **現在的做法**：node2 用 chrony 向 node1 對時（設定檔 `/etc/chrony/conf.d/cluster.conf`），所以兩板時間一定一致。
  - node1 能連外網時，會對到正確的時間。
  - 連不上外網時，兩板「彼此一致但可能都是錯的」，絕對時間要以電腦為準。
  ```bash
  chronyc tracking      # 目前跟誰對時、誤差多少
  chronyc sources -v    # 時間來源清單
  ```
- 為什麼「兩板一致」比「絕對正確」重要：分析管線時要對照前段和後段的 log，兩邊時間差太多就無法對齊。
- `date +%s` 印出 Unix 時間（從 1970 年起的秒數），適合在腳本裡計算經過時間。

---

## 11. Git

### 11.1 基本觀念
- **repository（倉庫）**：整個專案加上完整歷史。
- **commit**：一次快照，用雜湊值識別，例如 `330f0189c`（取前幾碼即可）。
- **branch（分支）**：指向某個 commit 的可移動標籤。
- **工作目錄 / 暫存區（staging）/ 倉庫**：修改 → `git add` → `git commit`。

### 11.2 常用指令
```bash
git status                     # 目前有哪些修改（⚠ 切換版本前一定要先看）
git log --oneline -10          # 最近 10 個 commit
git diff                       # 尚未暫存的修改內容
git rev-parse --short HEAD     # 目前的 commit（run_bench.sh 記錄在 log 裡）
git fetch origin               # 從遠端下載新資料（不改動工作目錄）
git checkout 330f0189c         # 切換到某個 commit（⚠ 有未提交的修改時可能衝突或遺失）
git switch -c new-branch       # 建立並切到新分支
git add file; git commit -m "訊息"
git push
```

### 11.3 本專題用到的進階功能
- **git worktree**：同一個倉庫，同時在另一個目錄 checkout 另一個分支。
  ```bash
  cd ~/llama.cpp
  git worktree add ../llama.cpp-pp -b pp-layer-range   # 建立 ~/llama.cpp-pp，分支 pp-layer-range
  git worktree list
  ```
  好處：原版 `~/llama.cpp`（用於單板、資料平行量測）和切層版 `~/llama.cpp-pp` 同時存在，互不干擾，模型檔也不用複製兩份。
- **patch**：把修改存成文字檔，在別處重新套用。
  ```bash
  git diff > my.patch            # 匯出目前的修改
  git apply --check my.patch     # 先檢查能不能套用
  git apply my.patch             # 套用
  ```
  `results/patches/*.patch` 就是這樣保存的，板子壞掉也能從乾淨的 llama.cpp 重建。
- **shallow clone**：`git clone --depth 1` 只下載最新版、沒有歷史，所以 checkout 舊 commit 會出現 `reference is not a tree`，要用 `git fetch --unshallow` 補回歷史。
- **detached HEAD**：checkout 一個 commit（而不是分支）時的狀態。可以正常編譯使用，但在這裡 commit 的東西不屬於任何分支，容易遺失。

---

## 12. 編譯 C/C++：GCC 與 CMake

### 12.1 編譯在做什麼
`.cpp` 原始碼 →（編譯器 GCC）→ `.o` 目的檔 →（連結器）→ 執行檔 / 函式庫。
llama.cpp 有幾百個檔案，所以用 **CMake** 產生建置規則，再交給 make 或 ninja 平行編譯。

### 12.2 CMake 兩步驟
```bash
# 1. 設定（configure）：檢查環境、決定選項，產生到 build-cpu-opt 目錄
cmake -B build-cpu-opt -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF -DGGML_RPC=ON \
      -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+i8mm
# 2. 建置（build）：真正編譯，-j 8 表示 8 個檔案同時編譯
cmake --build build-cpu-opt --config Release -j 8
```
| 選項 | 意義 |
| --- | --- |
| `-B 目錄` | 建置輸出放在哪（out-of-source build：原始碼目錄保持乾淨，可以同時有多個 build 目錄） |
| `-D名稱=值` | 設定選項，會記在 `目錄/CMakeCache.txt`，**下次 configure 會沿用** |
| `CMAKE_BUILD_TYPE=Release` | 開啟最佳化（`-O3`）；Debug 版可能慢 10 倍以上 |
| `GGML_VULKAN=OFF` | 不編 GPU 後端（Mali GPU 比 CPU 慢，還會拖慢 CPU） |
| `GGML_RPC=ON` | 編進 RPC 後端（備案用） |
| `GGML_NATIVE=OFF` + `GGML_CPU_ARM_ARCH=...` | 手動指定 CPU 指令集 |

### 12.3 為什麼要手動指定指令集
- `-mcpu=native` 的意思是「偵測這顆 CPU，用它支援的所有指令」。
- GCC 13.3 不認得 Cortex-A720，偵測失敗時會退回最基本的 ARMv8，結果 `dotprod`、`i8mm` 這些加速矩陣運算的指令都沒開，速度慢好幾倍。
- 所以直接告訴編譯器：`armv8.6-a+dotprod+fp16+i8mm`。這些指令的意義留到單元 2。
- 驗證旗標有沒有生效：
  ```bash
  grep -r "armv8.6-a" build-cpu-opt --include=flags.make | head -1   # 有輸出才算成功
  ```

### 12.4 常見狀況
- 改了 CMake 選項卻沒生效 → 舊的 `CMakeCache.txt` 還在。最乾淨的做法是刪掉整個 build 目錄重來。
- 只改了 `.cpp` → 直接 `cmake --build` 即可，只會重編有變動的檔案。
- 新增一個工具（例如 `tools/pp-stage/`）→ 要在 `tools/CMakeLists.txt` 加 `add_subdirectory(pp-stage)`，CMake 才知道要編它。
- 執行檔在 `build-xxx/bin/`。

---

## 13. 專案腳本逐行解析

### 13.1 `run_bench.sh`（板子上，`~/run_bench.sh`；本機備份 [results/scripts/board/run_bench.sh](../results/scripts/board/run_bench.sh)）
```bash
cd ~/llama.cpp || exit 1                 # 進不去就結束
mkdir -p results                         # -p：已存在不會報錯
NAME=$1; shift                           # 第一個參數是名稱，其餘是指令
CMD="$*"
BASE=results/${NAME}_$(date +%m%d_%H%M)  # 例如 results/pp4kq8b_first_1119_1700
{                                        # { } 把多個指令的輸出合併寫進同一個檔案
  echo "# node: $(hostname)"
  echo "# commit: $(git rev-parse --short HEAD)"
  echo "# start: $(date -Is)"
  echo "# governor: ..."                 # 記錄調頻：事後能確認量測條件
  echo "# mem: ..."                      # 記錄開始前的記憶體
  echo "# cmd: $CMD > $BASE.out"
} > "$BASE.log"
S0=$(awk ... /proc/meminfo)              # 開始前的 swap 用量（基準值）
bash -c "$CMD" > "$BASE.out" 2>> "$BASE.log" < /dev/null &   # 背景執行：stdout→.out，stderr→.log
P=$!                                     # bash -c 這層的 PID
sleep 1
C=$(pgrep -P "$P" | head -1); [ -n "$C" ] && T=$C || T=$P   # 找真正的子程序（例如 taskset→llama）
bash ~/wd_mem.sh "$T" "$S0" "$BASE.log" > "$BASE.mem" 2>&1 & # 啟動監控
wait "$P"; RC=$?                         # 等它結束，取結束代碼
echo "# exit=$RC end: $(date -Is)" >> "$BASE.log"
echo "$BASE"
```
設計重點：
1. 一次執行產生三個檔案：`.log`（條件 + 錯誤 + 結束代碼）、`.out`（結果）、`.mem`（監控）。
2. 實驗條件自動記錄，符合 `CLAUDE.md` 規則 8。
3. 為什麼要找子程序：`bash -c` 只是外殼，記憶體是 llama 程式在用，監控和停止的對象要是它。
   - 補充：`taskset ... llama-xxx` 的 taskset 會直接「變身」（exec）成 llama 程式，所以 PID 不變。

### 13.2 `wd_mem.sh`（監控程式，[results/scripts/board/wd_mem.sh](../results/scripts/board/wd_mem.sh)）
```bash
P=$1; S0=$2; LOG=$3
HI=0
while kill -0 "$P" 2>/dev/null; do                 # 被監控的程序還在就繼續
  SW=...  # 目前 swap 用量（KB）
  AV=...  # MemAvailable（KB）
  PF=...  # PSI full avg10
  CT=$(ps -o time= -p "$P")                         # 累計 CPU 時間
  if [ "${PF%.*}" -gt 30 ]; then HI=$((HI + 1)); else HI=0; fi   # 連續超標次數
  TM=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)  # 最高溫
  echo "$(date +%T) swap_kb=$SW ... tmax=$TM"; sync # sync：立刻寫入磁碟
  if [ $((SW - S0)) -gt 1048576 ] || [ "$HI" -ge 4 ]; then  # swap 多 1 GB，或 PSI 連 4 次 > 30
    echo "WATCHDOG KILL"; kill "$P"                 # 送 SIGTERM → 結束代碼 143
    echo "# killed by watchdog ..." >> "$LOG"
  fi
  sleep 15
done
```
設計重點：
- 每 15 秒取樣一次。
- `HI` 計數器要求「**連續** 4 次」才停止，避免一瞬間的尖峰造成誤判。
- 每行都 `sync`：node2 曾因供電不足整台當機，必須讓當機前的最後紀錄留在磁碟上。
- ⚠ 文件不一致：門檻 `1048576` KB = **1 GB**，但 `run_bench.sh` 第 4 行的註解和 HANDOFF 第 61 行寫 512 MB。**以程式碼為準。**

### 13.3 協調腳本（本機執行，例如 [results/scripts/long_ctx_q8b.sh](../results/scripts/long_ctx_q8b.sh)）
流程：
1. **等前置工作**：標準答案的產生程式跑完。
2. **檢查條件**：兩板都是 `performance`（沒有就等你去設定，最多 30 分鐘）。
3. **檢查沒有其他實驗**，有就中止（規則 6）。
4. **檢查標準答案檔存在**。
5. **清快取**：`dd ... iflag=nocache count=0`。
6. **先啟動後段（node2，listen）**，`sleep 2`，**再啟動前段（node1，connect）**。
7. **輪詢**：每 20 秒問一次「前段還在跑嗎」，最多 200 分鐘。
8. **收尾**：停掉後段，印出兩邊的 log 摘要。

值得學的寫法：
- `busy()` 把 ssh 失敗（255）也當成「還在忙」：網路暫時斷掉時寧可多等，不要誤以為實驗結束而去停掉後段。
- 每個檢查失敗都用**不同的結束代碼**（1、2、3），看代碼就知道卡在哪一步。
- 前段加 `timeout 10800`（3 小時）。

### 13.4 `set_perf.sh`
```bash
echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor > /dev/null
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c   # 確認：應顯示 5 performance
```
`tee` 可以一次寫入多個檔案，所以一行就能設定全部 5 個群組。

---

## 14. 出問題時的排查流程

實驗結果異常或失敗時，依序檢查：

1. **結束代碼**：`grep "^# exit" results/xxx.log`
   - 124 → 看後段是否當機。
   - 137 → OOM：`dmesg | grep -i oom`，並看 `.mem` 最後幾行的 avail。
   - 143 → 被 wd 停掉：`grep killed xxx.log`，看是 swap 還是 PSI。
   - 127 → 路徑錯。
2. **stderr**：`tail -30 results/xxx.log`（錯誤訊息在這裡，不在 `.out`）。
3. **量測條件**（`CLAUDE.md` 第 7 節）：
   - log 開頭的 commit 對不對？
   - governor 是否全部是 performance？
   - 指令有沒有 `taskset -c 0,1,6-11`、`-t 8`？
   - 執行檔是 `build-cpu-opt` / `build-pp` 嗎？
4. **有沒有其他程式在搶資源**：`pgrep -a llama`、`uptime`（load 是否異常）、`top`。
5. **記憶體與溫度**：`.mem` 中的 swap 是否增加、avail 是否接近 0、tmax 是否過高。
6. **板子整台沒回應**：先 `ping`；ping 不到 → 可能當機（供電）或網路問題。重開後看 `journalctl -b -1`（若有保存）。
7. **網路**：`ip -br addr` 確認 IP、`ethtool` 確認速度、交換器燈號。

---

## 15. 速查表

```bash
# 開機例行
ssh node1 hostname; ssh node2 hostname
ssh node1 'cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c'   # 應為 5 performance（開機服務自動設定）
ssh -t node1 ~/set_perf.sh    # 只有上面不是 performance 時才需要

# 狀態總覽（唯讀，可隨時執行）
ssh node1 'uptime; cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c; free -m; cat /proc/pressure/memory; pgrep -a llama; cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1'

# 背景跑實驗
ssh node1 'cd ~/llama.cpp; setsid nohup bash ~/run_bench.sh 名稱 "taskset -c 0,1,6-11 指令 -t 8" > /dev/null 2>&1 < /dev/null & disown'

# 看進度
ssh node1 'ls -t ~/llama.cpp/results/ | head -5'
ssh node1 'tail -5 ~/llama.cpp/results/名稱_*.log; tail -3 ~/llama.cpp/results/名稱_*.mem'

# 取回結果
scp 'node1:~/llama.cpp/results/名稱_*' results/raw/

# 關機
ssh -t node1 sudo poweroff
```

---

## 16. 練習題

### 觀念題
1. 在本機執行 `ssh node1 "ls $MODEL"`，但本機沒有設定 `MODEL` 變數。板子實際收到的指令是什麼？
2. 某個實驗的 `.log` 最後一行是 `# exit=143`。發生了什麼事？下一步要看哪個檔案的哪個欄位？
3. 為什麼 `指令 | grep xxx` 之後的 `$?` 無法告訴你「指令」有沒有成功？要怎麼改？
4. 同樣是記憶體不夠，為什麼 node1 是「變得很慢」，node2 卻是「exit=137」？哪一種對實驗比較危險？
5. 如果用 `taskset -c 0-7 -t 8`，會發生什麼事？
6. `free` 顯示 free = 500 MB、available = 9 GB。還能再載入一個需要 5 GB 的程式嗎？為什麼？
7. 為什麼 `sudo echo performance > /sys/.../scaling_governor` 會失敗？
8. `wd_mem.sh` 為什麼要「連續 4 次」PSI > 30 才停止，而不是 1 次就停？

### 實作題（只用唯讀指令，不會影響實驗）
9. 用一行 ssh 指令，列出 node1 每個調頻群組包含哪些核心、目前頻率是多少。
10. 找出 node1 上最新的一個 `.log` 檔，只印出它的 `# start`、`# exit` 兩行。
11. 用 awk 從 `/proc/meminfo` 算出「已用 swap（MB）」。
12. 讀 [results/scripts/dp_run.sh](../results/scripts/dp_run.sh)，用自己的話寫出它的執行流程，並指出它和 `long_ctx_q8b.sh` 有哪些相同的防禦式寫法。

---

### 解答

<details>
<summary>點開看解答</summary>

1. 本機 shell 先把 `$MODEL` 展開成空字串，送出去的是 `ls `，所以會列出板子家目錄的內容。這種錯誤**不會報錯**，所以特別危險。要讓遠端展開就用單引號；要用本機變數就先確認它有設定（腳本加 `set -u` 可以抓到）。

2. 程式被 SIGTERM 結束（128 + 15）。在本專題通常是 `wd_mem.sh` 停掉的。
   - 先看 `.log` 有沒有 `# killed by watchdog` 那行，裡面記錄當下的 `swap_kb`、`psi_full10`、`hi`。
   - 再看 `.mem` 最後幾行，判斷是 swap 暴增，還是 PSI 持續偏高。
   - 如果是前段加了 `timeout`，代碼會是 124，不是 143。

3. 管線的 `$?` 是**最後一段**（grep）的結束代碼。前面的程式就算 OOM（137），只要 grep 有找到字就是 0；沒找到就是 1，你也分不出是「沒結果」還是「程式掛了」。
   - 改法：先存檔 `cmd > out.txt 2> err.txt; echo $?`，再 `grep xxx out.txt`。
   - 或用 `set -o pipefail` / `${PIPESTATUS[0]}`。

4. node1 有 4 GB swap，記憶體不夠時會先把資料搬到 USB 隨身碟，速度暴跌但不會死；node2 沒有 swap，用完就被 OOM killer 送 SIGKILL。
   - **node1 的情況比較危險**：程式沒有失敗，所以會產出一筆「看起來正常但非常慢」的錯誤數據，可能被誤用；而且整台板子可能失去回應。這就是要有 `wd_mem.sh` 的原因。
   - node2 雖然直接失敗，但至少結果是明確的 137。

5. `0-7` 是核心 0、1（大核）、2–5（小核）、6、7（大核），也就是 4 大 + 4 小，而且沒用到 8–11 這 4 顆大核。8 個執行緒中有 4 個跑在 1.8 GHz 小核上，每一層都要等它們，整體速度會明顯變慢。

6. 很可能可以。available 包含可回收的 page cache，核心會丟掉快取騰出空間。free 很低只表示大部分記憶體被拿去當快取，這在 Linux 是正常、健康的狀態。但回收需要時間，量測前最好先用 `dd ... iflag=nocache` 主動清掉模型的快取。

7. `>` 重導是由目前的 shell（一般使用者 orangepi）處理的。sudo 只讓 `echo` 這個程式以 root 執行，而開檔寫入的動作仍是一般使用者做的，所以沒有權限。改用 `echo performance | sudo tee 檔案`，讓 root 身分的 tee 去寫入。

8. PSI 是 10 秒平均，載入模型、配置 KV cache 等短暫事件會造成一瞬間的高值。只要一次超標就停，會誤殺正常的實驗。要求連續 4 次（約 60 秒）才停，代表壓力是持續的、真的快卡死了。

9. 參考寫法：
   ```bash
   ssh node1 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo "$(basename $p): cpus=$(cat $p/related_cpus) cur=$(cat $p/scaling_cur_freq)kHz"; done'
   ```
   注意外層單引號：`$p` 和 `$(...)` 都要在板子上展開。

10. 參考寫法：
    ```bash
    ssh node1 'f=$(ls -t ~/llama.cpp/results/*.log | head -1); echo "$f"; grep -E "^# (start|exit)" "$f"'
    ```
    如果實驗還在跑，就只會有 `# start`，沒有 `# exit`。

11. 參考寫法：
    ```bash
    awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{printf "%.1f MB\n", (t-f)/1024}' /proc/meminfo
    ```

12. 自行閱讀後，可以拿你的答案來對照討論。

</details>

---

下一單元：**單元 2 — 硬體與效能（SIMD、dotprod / i8mm、記憶體頻寬、為什麼批次能提高吞吐）**
