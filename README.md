# Sky Radar Nowcasting｜UNO Q 異構雙核局部劇烈天氣臨近預報雷達站

本專案實作於 **Arduino UNO Q**（Linux MPU + STM32U585 MCU），結合**天空光學影像特徵**與**大氣物理參數**，在邊緣端執行輕量 MLP 神經網路推論（實測約 `0.66～0.82 ms`），並透過 Web 戰情室與板載 **8×13 藍光 LED 矩陣**同步呈現風險等級、動態天氣圖案與局部降雨機率。

---

## 系統架構

```text
┌───────────────────────────┐        USB-C (adb forward + ssh -L)        ┌──────────────────────────────────────────┐
│  筆電端（Web 戰情室與閘道）  │  ◄─────── TCP Port 5005 (JSON) ───────►  │  Arduino UNO Q (Linux MPU / Docker 容器)  │
│  pc_station/radar_station │   4-byte length (>I) + UTF-8 JSON (≤10MB)  │  sky-radar-main-1  (edge_mpu/main.py)    │
│  • 網頁介面：127.0.0.1:8000│                                            │  • sky_vision.py（光學特徵萃取）          │
│  • 即時氣象抓取 / 情境模擬  │                                            │  • nowcast_mlp.npz（Edge MLP 推論）      │
│  •（選用）Gemini VLM 診斷  │                                            │  • arduino.app_utils.Bridge（IPC 橋接）   │
└───────────────────────────┘                                            └────────────────────┬─────────────────────┘
                                                                                              │ Arduino_RouterBridge
                                                                                              │ setRadar(r, w, p, m)
                                                                                              ▼
                                                                         ┌──────────────────────────────────────────┐
                                                                         │  STM32U585 MCU (mcu_firmware/sky_radar)  │
                                                                         │  • 8×13 LED 矩陣動態圖案與降雨機率輪播    │
                                                                         │  • 待機全暗保護（m=0 或逾 8 秒無心跳）    │
                                                                         └──────────────────────────────────────────┘
```

### 重要設計說明
* **為什麼需要透過 `arduino-app-cli` 與 `ssh -L`？**  
  UNO Q 系統預設的 `python3` 環境不含 `arduino` 橋接模組，直接手動執行 `python3 main.py` 雖可啟動網頁與推論，但**無法驅動實體 8×13 LED 矩陣**（`HAS_BRIDGE=False`）。透過 `arduino-app-cli` 啟動 App 後，Python 會運行於具備 `Bridge` 權限的 Docker 容器（`sky-radar-main-1`）內；因該容器預設使用隔離網路且未映射連接埠到主機，故須以 `ssh -L` 將筆電 `5005` 轉發至容器 IP 的 `5005` 埠口。
* **雙端通訊介面 `setRadar(int r, int w, int p, int m)`**  
  改採 4 個獨立 `int` 參數透過 `Arduino_RouterBridge` 傳遞，避免型別不相容錯誤：
  * `r`：風險等級（`0` 晴朗、`1` 多雲、`2` 對流警戒、`3` 劇烈雷陣雨）
  * `w`：風速 `km/h`（`main.py` 限幅 `0～100`；風速 `≥ 20 km/h` 雨滴會斜飄，`≥ 25 km/h` 動畫加速）
  * `p`：降雨機率 `0～100`（`main.py` 取整數後傳遞）
  * `m`：顯示模式（`0` 未連線全暗待機、`1` 即時偵測、`2` 網頁情境模擬）
* **斷線與待機保護**  
  網頁端未連線時維持 `m=0` 全暗待機；連線後 `main.py` 每秒發送一次心跳。筆電端斷線時會即時送出 `[0, 0, 0, 0]` 歸零熄燈，MCU 端超過 8 秒未收到心跳亦會自動清空畫面。

---

## 專案檔案對應

| 本機專案路徑 | UNO Q 部署路徑 | 說明 |
| :--- | :--- | :--- |
| `mcu_firmware/sky_radar.ino` | `~/ArduinoApps/sky-radar/sketch/sketch.ino` | STM32U585 韌體（8×13 LED 動態圖案與數字輪播） |
| `edge_mpu/main.py` | `~/ArduinoApps/sky-radar/python/main.py` | 邊緣 TCP 伺服器（Port `5005`）、MLP 推論與 Bridge 控制 |
| `edge_mpu/sky_vision.py` | `~/ArduinoApps/sky-radar/python/sky_vision.py` | 天空影像光學特徵萃取（雲量、暗雲密度、R/B 光譜比） |
| `edge_mpu/nowcast_mlp.npz` | `~/ArduinoApps/sky-radar/python/nowcast_mlp.npz` | 預訓練 MLP 權重與標準化參數（`W1, b1, W2, b2, mean, std`） |
| `pc_station/radar_station.py` | （僅於筆電執行） | Web 戰情室（Port `8000`）、氣象整合與模擬切換閘道 |
| — | `~/ArduinoApps/sky-radar/app.yaml` | UNO Q App 描述檔（板端保留既有設定） |
| — | `~/ArduinoApps/sky-radar/sketch/sketch.yaml` | 編譯設定檔（部署時保留板端原配，勿覆蓋） |

---

## 環境需求

* **硬體**：Arduino UNO Q 開發板、USB-C 傳輸線
* **筆電端工具**：`adb`、OpenSSH（`ssh`）、Python 3 與 `radar_station.py` 所需套件、現代瀏覽器
* **UNO Q 板端**（編譯紀錄確認版本）：
  * `arduino-app-cli` 與 Docker
  * 平台套件：`arduino:zephyr (1.1.0)`
  * 關鍵函式庫：`Arduino_LED_Matrix (0.1.3)`、`Arduino_RouterBridge (0.4.4)`（相依 `Arduino_RPClite`、`MsgPack`、`DebugLog`、`ArxTypeTraits`、`ArxContainer`）

---

## 首次部署（若板子已部署完成可略過）

在筆電終端機進入專案資料夾後，確認連線並推送檔案至 UNO Q（**請勿覆蓋板端 `sketch.yaml`**）：

```powershell
cd <專案資料夾路徑>/sky-radar-nowcasting
adb devices
adb push mcu_firmware/sky_radar.ino /home/arduino/ArduinoApps/sky-radar/sketch/sketch.ino
adb push edge_mpu/main.py /home/arduino/ArduinoApps/sky-radar/python/main.py
adb push edge_mpu/sky_vision.py /home/arduino/ArduinoApps/sky-radar/python/sky_vision.py
adb push edge_mpu/nowcast_mlp.npz /home/arduino/ArduinoApps/sky-radar/python/nowcast_mlp.npz
```

---

## 快速啟動步驟（展示／評分標準流程）

請準備**兩個終端機視窗**（視窗 A 操作筆電、視窗 B 連線 UNO Q）。接上 USB-C 後請先等待約 30～60 秒讓板子完成開機。

### 步驟 1｜【視窗 A：筆電】建立 USB SSH 轉發通道

```powershell
cd <專案資料夾路徑>/sky-radar-nowcasting
adb devices
adb forward --remove tcp:5005
adb forward tcp:2222 tcp:22
adb forward --list
```
* **驗證**：`adb devices` 顯示狀態為 `device`；`adb forward --list` 只列出 `tcp:2222 tcp:22`（若 `--remove` 提示找不到 `tcp:5005` 可忽略）。

### 步驟 2｜【視窗 B：UNO Q】啟動 App 並查詢容器 IP

```powershell
ssh -p 2222 arduino@127.0.0.1
```
登入 UNO Q 後執行：
```bash
arduino-app-cli app ps
```
* 若列表中**沒有** `user:sky-radar running`，請啟動 App（首次編譯燒錄約需數十秒至一分鐘）：
  ```bash
  arduino-app-cli app start user:sky-radar
  ```
* 確認啟動日誌與容器 IP：
  ```bash
  arduino-app-cli app logs user:sky-radar | tail -n 10
  docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' sky-radar-main-1
  ```
* **驗證**：日誌顯示 `Bridge 模組載入狀態: True`、`監聽 Port 5005...` 且無 `[Bridge 警告]`；記下印出的容器 IP（例如 `172.19.0.2`，容器重建後可能會變動）。此時尚未連接網站，**實體 LED 矩陣維持全暗為正常待機狀態**。

### 步驟 3｜【視窗 B】重新建立 `ssh -L` 直通容器 `5005` 埠口

在視窗 B 先輸入 `exit` 退回筆電終端機，再帶入步驟 2 查到的容器 IP 重新連線（下方以 `172.19.0.2` 為例）：

```powershell
ssh -L 5005:172.19.0.2:5005 -p 2222 arduino@127.0.0.1
```
* **重要**：登入後請**保持視窗 B 開啟**（此視窗負責維持 `5005` 轉發通道），不要關閉或按 `Ctrl + C`。

### 步驟 4｜【視窗 A：筆電】啟動戰情室並開啟網頁

```powershell
python pc_station/radar_station.py
```
* **驗證**：終端機印出 `已成功連接 UNO Q 邊緣氣象伺服器 (127.0.0.1:5005)`。

接著以瀏覽器開啟 **`http://127.0.0.1:8000`**，右上角亮綠燈顯示 **`UNO Q 已連線`** 後，即可切換以下模式測試：
* **即時大氣 + 鏡頭感測**
* **模擬 1：高壓晴朗**
* **模擬 2：氣壓驟降警戒**
* **模擬 3：劇烈強降雨臨近**

---

## 天氣等級與實體 8×13 LED 矩陣對照

網站連線並傳送推論結果後，板載 8×13 矩陣會以 **5 秒為一週期**自動輪播（前 3 秒動態天氣圖案、後 2 秒降雨機率 `XX%` ＋ 底部雨量進度條）：

| 等級 (`r`) | 狀態名稱 | 對應測試情境 | 前 3 秒動態圖案 | 後 2 秒數值顯示 |
| :---: | :--- | :--- | :--- | :--- |
| 未連線 | 待機 (`m=0`) | 關閉戰情室或逾 8 秒無心跳 | 全暗待機 | 全暗待機 |
| `0` | 晴朗穩定 (Clear) | 模擬 1：高壓晴朗 | 太陽（光芒每 0.5 秒交替閃動） | `XX%` ＋ 底部雨量條 |
| `1` | 多雲觀察 (Cloudy Watch) | 即時多雲畫面 | 雲朵（左右緩慢飄動） | `XX%` ＋ 底部雨量條 |
| `2` | 對流發展警戒 (Convective Alert) | 模擬 2：氣壓驟降警戒 | 烏雲＋雨滴（強風時斜飄與加速） | `XX%` ＋ 底部雨量條 |
| `3` | 劇烈強降雨臨近 (Severe Nowcast) | 模擬 3：劇烈強降雨臨近 | 厚雷雨雲＋閃電交替大雨 | `XX%` ＋ 底部雨量條 |

> **註**：`main.py` 以 `int()` 捨去小數點後再送出，例如網頁顯示 `71.9%`、`37.5%` 時，板載矩陣會顯示 `71%`、`37%`。

---

## （選用）雲端 Gemini 雲種診斷設定

系統預設為純邊緣自主預警模式（未設定金鑰時不發出雲端請求，雲端節省率為 `100%`）。若欲啟用 **Gemini 2.5 Flash 雲種語意診斷與防災簡報**（於風險等級 `≥ 2` 或點擊網頁「**立即呼叫 Gemini 雲種檢驗**」時觸發），請於筆電端專案 `.env` 檔補上：

```env
GEMINI_API_KEY=你的_Gemini_API_金鑰
```

---

## 安全關機與收工步驟

1. **視窗 A**：按 `Ctrl + C` 停止 `radar_station.py`（此時實體 LED 矩陣會自動切回全暗待機）。
2. **視窗 B**：停止背景 App 並安全關機（避免直接拔除 USB 電源造成 Linux 檔案系統損毀）：
   ```bash
   arduino-app-cli app stop user:sky-radar 2>/dev/null || true
   sudo shutdown -h now
   ```
3. 待 SSH 自動斷線且板子狀態燈熄滅／靜止後，再拔除 USB-C 線。

---

## 常見問題排查

* **網頁能連線且 AI 推論正常，但實體 LED 矩陣完全不亮**  
  通常代表視窗 B 誤跑了主機上手動的 `python3 main.py`（缺少 `arduino` 模組），或未透過 `ssh -L` 連進容器。請停掉手動程序，改依「快速啟動步驟」以 `arduino-app-cli app start user:sky-radar` + `ssh -L` 連線。
* **執行 `ssh -L` 時出現 `Address already in use` 或 `bind` 失敗**  
  筆電的 `5005` 埠可能仍被舊的 `adb forward` 佔用。請先在視窗 A 執行 `adb forward --remove tcp:5005`，確認 `adb forward --list` 無 `tcp:5005` 後再重連 `ssh -L`。
* **板端顯示 `Port 5005 尚未監聽` 或重啟容器後筆電連不上**  
  容器採隔離網路，`ss -ltn` 在 UNO Q 主機上看不到 `5005` 屬正常現象；若容器重啟後 IP 變動，請重跑 `docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' sky-radar-main-1` 取得新 IP，並更新 `ssh -L 5005:<新IP>:5005` 指令。
* **實體 LED 矩陣圖案與數字看起來上下顛倒**  
  若 USB-C 線由板子**左側**接入，矩陣方向會旋轉 180°。展示時直接將板子旋轉 180°（USB-C 從**右側**接入）即可正向閱讀；若需固定左側接線，可於 `mcu_firmware/sky_radar.ino` 的 `setPx()` 中將寫入位置改為 `frame[(7 - y) * 13 + (12 - x)] = val;` 後重新推送啟動。
* **修改 `main.py` 或 `sky_radar.ino` 後如何套用新版？**  
  重新 `adb push` 對應檔案後，在 UNO Q 執行 `arduino-app-cli app stop user:sky-radar && arduino-app-cli app start user:sky-radar` 重新編譯與啟動（並重新查詢容器 IP）。

---

## MLP 模型輸入特徵

`nowcast_mlp.npz` 依序使用以下 7 維特徵進行標準化與推論：
1. `delta_p_3h`（3 小時氣壓變化）
2. `dewpoint_spread`（露點溫差 `T - Td`）
3. `cape`（對流可用位能 `J/kg`）
4. `humidity`（相對濕度 `%`）
5. `cloud_cover`（天空雲量 `%`）
6. `dark_density`（暗雲密度 `%`）
7. `rb_ratio`（紅藍光譜比 `R/B`）