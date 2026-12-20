# UNO Q 天氣風險監測與邊緣推論展示系統
**UNO Q Weather Risk Monitoring and Edge Inference Demonstration System**

本專題以 Arduino UNO Q 為核心平台，結合天空影像特徵擷取、氣象資料整合、機器學習模型及嵌入式硬體控制，實作一套智慧天氣風險監測與視覺化展示系統。

系統利用 Arduino UNO Q 的 Linux MPU 與 STM32U585 MCU 雙核心架構，由 MPU 負責天空影像特徵擷取、氣象資料處理及 MLP 模型推論，再透過 MCU 控制板載 8×13 LED 矩陣，呈現不同天氣風險等級與降雨機率估算值。

此外，本專題也設計了 Web 戰情室，整合即時影像、氣象資訊、模型推論結果、系統效能紀錄及情境模擬，提供完整的操作與展示介面。

本作品主要展示邊緣 AI 推論、雙核心通訊、影像處理、氣象資料整合及嵌入式硬體控制的整合應用。

---

## 一、專題功能

### 1. 天空影像特徵擷取（OpenCV）
系統透過筆電連接的 USB 攝影機取得即時天空影像（若未偵測到實體攝影機，則自動產生模擬天空畫面供展示測試），並傳送至 Arduino UNO Q 的 Linux MPU 使用 OpenCV 進行影像處理與特徵擷取。

本專題並非直接使用深度學習模型辨識雲層種類，而是採用傳統電腦視覺（Computer Vision）方法，利用 HSV 色彩空間及影像條件判斷，分析天空區域的色彩、亮度與暗雲分布，將影像轉換成可供後續機器學習模型使用的數值特徵。

主要擷取以下特徵：

| 特徵 | 說明 |
| :--- | :--- |
| **Cloud Cover** | 根據天空影像分析得到的雲量估計值 |
| **Dark Density** | 影像中暗色區域的比例，用於觀察暗雲分布 |
| **R/B Ratio** | 紅色與藍色通道的比例，用於分析天空色彩變化 |
| **Brightness** | 影像平均亮度，用於觀察天空明暗程度 |

影像處理主要步驟：
1. 取得攝影機即時影像（或無鏡頭時的模擬天空畫面）。
2. 使用 OpenCV 將影像轉換至 HSV 色彩空間。
3. 根據色相及飽和度條件分析藍色天空區域。
4. 分析影像中的暗色區域及色彩分布。
5. 計算天空影像的相關特徵，轉換成數值資料。

擷取完成的影像特徵會與中央氣象署測站觀測資料及其他氣象參數整合，再輸入 MLP 模型，進行天氣風險分類。透過這種方式，系統能將原始天空影像轉換成結構化的數值資訊，讓影像特徵可以與氣象觀測資料共同參與後續的邊緣 AI 推論。

> **技術說明**：目前的影像處理屬於基於色彩條件的規則式特徵擷取方法，並非經過大量標註影像訓練的雲層辨識模型，實際分析結果可能受到日照強度、拍攝角度、攝影機品質及環境光線影響。未來可導入天空影像資料集及深度學習影像分割模型，進一步提升雲層辨識與影像分析能力。

### 2. 氣象資料整合
透過氣象資料 API 取得環境資訊，主要包含：
- **Temperature**：氣溫。
- **Dew Point**：露點溫度。
- **Humidity**：相對濕度。
- **Surface Pressure**：地面氣壓。
- **Delta Pressure**：3 小時氣壓變化。
- **CAPE**：對流可用位能。
- **Wind Speed**：風速。
- **Precipitation Probability**：降雨機率。

目前整合中央氣象署（CWA）開放資料及 Open-Meteo。當有設定 CWA API 金鑰時，系統會優先取得鄰近氣象觀測站資料；若無法取得資料，則改用 Open-Meteo 作為備援來源。氣象資料預設每 5 分鐘更新一次。

### 3. 邊緣 AI 推論
在 Arduino UNO Q 的 Linux MPU 上執行輕量化 MLP（Multi-Layer Perceptron）模型，使用 7 個輸入特徵：

| 特徵 | 說明 |
| :--- | :--- |
| `delta_p_3h` | 3 小時氣壓變化 |
| `dewpoint_spread` | 氣溫與露點溫差 |
| `cape` | 對流可用位能 |
| `humidity` | 相對濕度 |
| `cloud_cover` | 天空雲量 |
| `dark_density` | 暗雲密度 |
| `rb_ratio` | 紅藍光譜比 |

模型將輸入資料標準化後，透過神經網路進行四類風險分類：

| 等級 | 分類 | 說明 |
| :---: | :--- | :--- |
| `0` | Clear | 晴朗穩定 |
| `1` | Cloudy Watch | 多雲觀察 |
| `2` | Convective Alert | 對流發展警戒 |
| `3` | Severe Weather Scenario | 劇烈天氣情境 |

系統另外根據模型各分類的輸出結果，計算一個降雨機率估算值，供網頁及 LED 矩陣展示。目前模型主要用於展示邊緣 AI 推論流程與系統整合，尚未透過真實歷史降雨資料完成預測準確率驗證，相關說明詳見本文第八節。

### 4. UNO Q 8×13 LED 矩陣顯示
利用 STM32U585 MCU 控制 Arduino UNO Q 板載 8×13 LED 矩陣，依照 MPU 傳送的風險等級顯示不同的動態天氣圖案：
- **晴朗**：太陽圖案與閃動光芒。
- **多雲**：左右移動的雲朵。
- **對流警戒**：烏雲與雨滴。
- **劇烈天氣情境**：厚重雷雨雲、閃電及降雨動畫。

LED 矩陣會定期輪播天氣圖案與降雨機率數字，並使用底部 LED 進度條呈現估算值。

### 5. Web 天氣戰情室
透過 Flask 建立網頁監控介面，提供：
- 即時天空影像。
- 天氣與大氣參數資訊。
- AI 模型風險分類與降雨機率估算值。
- UNO Q 連線狀態、邊緣推論時間與 TCP 通訊延遲。
- Gemini 雲端複檢狀態。
- 不同天氣情境的模擬切換。

使用者可以透過瀏覽器操作系統，觀察模型輸出及實體 LED 矩陣的變化。

### 6. Gemini 雲端影像診斷（選用）
系統提供選用的 Gemini 2.5 Flash 視覺語言模型（VLM）功能。當風險等級達到設定門檻，或使用者透過網頁手動觸發時，可以將天空影像及氣象特徵送至 Gemini，取得雲層判讀與防災提醒文字。此功能屬於輔助診斷，並非核心邊緣推論程序；即使沒有設定 Gemini API 金鑰，系統仍可執行基本的邊緣推論與硬體顯示功能。

---

## 二、系統架構

本專題採用三個主要運作單元：

### 1. 筆電端（PC Station）
負責 USB 攝影機影像取得、氣象 API 資料取得、Web 戰情室運作、情境模擬、TCP 通訊閘道、效能資料紀錄，以及選用的 Gemini 雲端影像診斷。
- 主要程式：`pc_station/radar_station.py`

### 2. Arduino UNO Q Linux MPU
負責接收筆電傳送的天空影像及氣象資料、進行天空影像特徵擷取、載入 MLP 模型權重、執行 AI 邊緣推論、計算天氣風險等級與降雨機率估算值，並透過 Arduino Bridge 與 MCU 通訊。
- 主要程式：`edge_mpu/main.py`、`edge_mpu/sky_vision.py`、`edge_mpu/nowcast_mlp.npz`

### 3. STM32U585 MCU
負責接收 MPU 傳送的天氣資訊、控制 8×13 LED 矩陣、顯示不同的天氣動畫與降雨機率數字，以及執行通訊逾時及待機保護。
- 主要程式：`mcu_firmware/sky_radar.ino`

### 系統資料流程

```text
        筆電端 PC Station
   ┌──────────────────────────┐
   │   USB 攝影機              │
   │   氣象 API                │
   │   Web 戰情室              │
   │   Gemini（選用）          │
   └────────────┬─────────────┘
                │ TCP Port 5005
                │ JSON 封包
                ▼
       Arduino UNO Q Linux MPU
   ┌──────────────────────────┐
   │   天空影像特徵擷取         │
   │   氣象特徵整合             │
   │   MLP 邊緣 AI 推論         │
   │   Arduino Bridge         │
   └────────────┬─────────────┘
                │ RouterBridge
                ▼
        STM32U585 MCU
   ┌──────────────────────────┐
   │   8×13 LED Matrix        │
   │   天氣動態圖案             │
   │   降雨機率數字             │
   │   風雨動畫                 │
   └──────────────────────────┘
```

### 雙端通訊介面
MPU 與 MCU 使用以下介面傳遞資料：

```cpp
setRadar(int r, int w, int p, int m)
```

| 參數 | 說明 | 數值範圍 |
| :---: | :--- | :---: |
| `r` | 天氣風險等級 | `0～3` |
| `w` | 風速（km/h） | `0～100` |
| `p` | 降雨機率估算值（%） | `0～100` |
| `m` | LED 顯示模式 | `0～2` |

顯示模式：
- `m=0`：未連線，全暗待機。
- `m=1`：即時偵測。
- `m=2`：網頁情境模擬。

MPU 每秒傳送一次心跳資訊。若筆電端斷線，系統會將顯示資料歸零；MCU 若超過 8 秒沒有收到心跳，也會自動清除 LED 畫面。

---

## 三、專案檔案結構

```text
uno-q-edge-weather-monitor/
├── benchmarks/
│   └── nowcast_benchmark.csv
├── edge_mpu/
│   ├── main.py
│   ├── sky_vision.py
│   ├── meteo_fetcher.py
│   ├── train_edge_model.py
│   └── nowcast_mlp.npz
├── mcu_firmware/
│   └── sky_radar.ino
├── pc_station/
│   ├── radar_station.py
│   └── templates/
│       └── dashboard.html
├── app.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

### 主要程式說明

| 檔案 | 功能 |
| :--- | :--- |
| `edge_mpu/main.py` | MPU 邊緣伺服器、MLP 推論及 MCU Bridge 控制 |
| `edge_mpu/sky_vision.py` | 天空影像特徵擷取 |
| `edge_mpu/meteo_fetcher.py` | 氣象資料取得及備援處理 |
| `edge_mpu/train_edge_model.py` | MLP 模型訓練程式 |
| `edge_mpu/nowcast_mlp.npz` | MLP 模型權重及標準化參數 |
| `mcu_firmware/sky_radar.ino` | STM32U585 LED 矩陣控制 |
| `pc_station/radar_station.py` | Flask 網頁伺服器、攝影機及資料整合 |
| `pc_station/templates/dashboard.html` | Web 戰情室前端介面 |
| `benchmarks/nowcast_benchmark.csv` | 系統效能及執行紀錄 |
| `app.yaml` | Arduino UNO Q App 描述檔 |

---

## 四、環境需求

### 硬體需求
- Arduino UNO Q 開發板
- USB-C 傳輸線
- 筆電或桌上型電腦
- USB 攝影機（選用；沒有攝影機時會自動使用模擬畫面）

### 筆電端軟體
- Python 3
- ADB（Android Debug Bridge）
- OpenSSH
- 現代網頁瀏覽器

### Arduino UNO Q 板端環境
- Arduino App CLI 與 Docker
- `arduino:zephyr (1.1.0)` 平台套件
- `Arduino_LED_Matrix (0.1.3)`
- `Arduino_RouterBridge (0.4.4)`

以上為本專案目前採用的部署及編譯環境版本紀錄。

---

## 五、安裝與部署

### 步驟 1：下載專案
在筆電終端機執行：

```bash
git clone [https://github.com/411221253/uno-q-edge-weather-monitor.git](https://github.com/411221253/uno-q-edge-weather-monitor.git)
cd uno-q-edge-weather-monitor
```

### 步驟 2：安裝 Python 套件
建議建立獨立的 Python 虛擬環境：

```bash
python -m venv .venv
```

啟用虛擬環境：
- Windows：`.venv\Scripts\activate`
- Linux / macOS：`source .venv/bin/activate`

安裝依賴套件：

```bash
python -m pip install -r requirements.txt
```

主要套件：`OpenCV`、`NumPy`、`Requests`、`Flask`、`Matplotlib`、`Pandas`、`pyttsx3`。

### 步驟 3：設定 API 金鑰（選用）
本專題使用環境變數管理 API 金鑰，避免直接將金鑰寫入程式碼。可在專案根目錄建立 `.env`：

```env
CWA_API_KEY=你的中央氣象署API金鑰
GEMINI_API_KEY=你的Gemini_API金鑰
```

說明：
- `CWA_API_KEY`：用於取得中央氣象署開放資料；未設定或請求失敗時，系統會改用 Open-Meteo。
- `GEMINI_API_KEY`：用於啟用 Gemini 雲端影像診斷；未設定時不會發送 Gemini API 請求。
- **請勿將 `.env` 上傳至 GitHub。**

### 步驟 4：確認 UNO Q 連線
將 Arduino UNO Q 透過 USB-C 連接至筆電，執行：

```bash
adb devices
```

確認裝置出現在清單中，且狀態為 `device`。

### 步驟 5：首次部署程式至 UNO Q
若 UNO Q 尚未部署本專案，請先將必要檔案推送至板端：

```bash
adb push mcu_firmware/sky_radar.ino /home/arduino/ArduinoApps/sky-radar/sketch/sketch.ino
adb push edge_mpu/main.py /home/arduino/ArduinoApps/sky-radar/python/main.py
adb push edge_mpu/sky_vision.py /home/arduino/ArduinoApps/sky-radar/python/sky_vision.py
adb push edge_mpu/nowcast_mlp.npz /home/arduino/ArduinoApps/sky-radar/python/nowcast_mlp.npz
```

> **注意**：UNO Q 原有的 `app.yaml` 與 `sketch.yaml` 屬於板端 App 設定檔，部署時請保留板端原有的設定，不要任意覆蓋。若板端尚未建立 Arduino App 目錄，需先完成 App 初始化。

---

## 六、快速啟動與展示流程

建議準備兩個終端機視窗：**視窗 A** 操作筆電端、**視窗 B** 負責 UNO Q SSH 連線。接上 USB-C 後，先等待 UNO Q 完成開機。

### 步驟 1：建立 USB SSH 轉發通道
在**視窗 A**（筆電）執行：

```powershell
adb devices
adb forward --remove tcp:5005
adb forward tcp:2222 tcp:22
adb forward --list
```

如果 `adb forward --remove` 顯示沒有對應的轉發項目，可以忽略。確認 `adb devices` 顯示 `device`，且 `adb forward --list` 顯示 `tcp:2222 tcp:22`。

### 步驟 2：登入 UNO Q 並啟動 App
在**視窗 B** 執行：

```powershell
ssh -p 2222 arduino@127.0.0.1
```

登入 UNO Q 後，確認 App 狀態：

```bash
arduino-app-cli app ps
```

如果沒有看到 `user:sky-radar running`，請執行：

```bash
arduino-app-cli app start user:sky-radar
```

確認啟動紀錄：

```bash
arduino-app-cli app logs user:sky-radar | tail -n 10
```

確認日誌中出現 `Bridge 模組載入狀態: True` 與 `監聽 Port 5005...`。接著取得 Docker 容器 IP：

```bash
docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' sky-radar-main-1
```

請記下查詢到的 IP（例如 `172.19.0.2`，實際 IP 會依容器啟動狀況而變動）。

### 步驟 3：建立 SSH 埠轉發
先從 UNO Q SSH 登出：

```bash
exit
```

回到筆電終端機後，使用剛才取得的容器 IP 建立轉發（請將 `172.19.0.2` 換成實際查詢到的 IP）：

```powershell
ssh -L 5005:172.19.0.2:5005 -p 2222 arduino@127.0.0.1
```

> **重要**：成功登入後，請**保持視窗 B 開啟**。此視窗負責維持筆電與 UNO Q Docker 容器之間的 TCP 通訊，不可關閉。

### 步驟 4：啟動筆電端 Web 戰情室
回到**視窗 A**，在專案根目錄執行：

```powershell
python pc_station/radar_station.py
```

成功啟動時，終端機應顯示：

```text
已成功連接 UNO Q 邊緣氣象伺服器 (127.0.0.1:5005)
```

### 步驟 5：開啟網頁
在瀏覽器輸入 `http://127.0.0.1:8000`。當網頁右上角顯示 **`UNO Q 已連線`**，表示筆電與 UNO Q 之間的通訊已建立，即可進行即時監測或情境模擬。

---

## 七、展示模式與 LED 顯示

### Web 戰情室測試模式

| 模式 | 說明 |
| :--- | :--- |
| 即時大氣＋鏡頭感測 | 使用攝影機及氣象資料進行即時運算 |
| 模擬 1：高壓晴朗 | 模擬晴朗穩定的天氣情境 |
| 模擬 2：氣壓驟降警戒 | 模擬氣壓下降及對流發展的情境 |
| 模擬 3：劇烈強降雨 | 模擬高濕度及強對流的天氣情境 |

### 8×13 LED 矩陣顯示

| 風險等級 | LED 顯示內容 |
| :--- | :--- |
| `0`：晴朗穩定 | 太陽及閃動光芒 |
| `1`：多雲觀察 | 雲朵移動動畫 |
| `2`：對流警戒 | 烏雲及雨滴動畫 |
| `3`：劇烈天氣情境 | 雷雨雲及閃電動畫 |

每個顯示週期約 5 秒：前 3 秒顯示動態天氣圖案，後 2 秒顯示降雨機率數字及底部進度條（降雨機率會先轉換成整數再傳送至 MCU 顯示）。

### 通訊保護機制
為避免系統斷線後 LED 持續顯示舊資料，特別設計：
1. 未連線時，LED 維持全暗。
2. 連線後，MPU 定期傳送心跳資訊。
3. 筆電端斷線時，送出歸零資料。
4. MCU 超過 8 秒未收到心跳，自動清空 LED 矩陣。

---

## 八、模型訓練方式與技術限制

### 1. MLP 模型訓練
本專題使用 MLP（Multi-Layer Perceptron，多層感知器）建立天氣風險分類模型，並將訓練完成的模型部署至 Arduino UNO Q Linux MPU，執行邊緣 AI 推論。

訓練程式位於：`edge_mpu/train_edge_model.py`。目前模型使用 7 個輸入特徵，分別為氣壓變化、露點溫差、對流可用位能、相對濕度、天空雲量、暗雲密度及紅藍色彩比例。模型架構如下：

| 網路層 | 節點數 | 功能 |
| :--- | :---: | :--- |
| **Input Layer** | `7` | 接收氣象與天空影像特徵 |
| **Hidden Layer** | `16` | 透過 ReLU 進行特徵運算 |
| **Output Layer** | `4` | 輸出四種天氣風險分類（Softmax） |

### 2. 訓練資料與模型驗證
目前訓練程式會使用 NumPy 產生 3,200 筆人工合成資料，依照預先設定的氣象與影像特徵分布，建立四種天氣風險類別：
- **Clear**：晴朗穩定。
- **Cloudy Watch**：多雲觀察。
- **Convective Alert**：對流警戒。
- **Severe Weather Scenario**：劇烈天氣情境。

訓練資料以 **80% 作為訓練集、20% 作為驗證集**，透過 400 次訓練迭代（使用 ReLU、Softmax 及交叉熵相關梯度計算）更新訓練集上的模型權重。訓練完成後，使用驗證集計算分類準確率，並將模型權重、偏差及資料標準化參數儲存至 `edge_mpu/nowcast_mlp.npz`。

此模型可部署至 UNO Q Linux MPU，在不需要每次呼叫雲端 AI 服務的情況下，直接執行本地端模型推論。

### 3. 目前技術限制
目前模型的訓練資料是根據預先設定的特徵分布，以程式人工產生，並非直接使用真實歷史氣象觀測及實際降雨紀錄建立的資料集。因此，目前驗證集的準確率主要反映模型對於人工合成資料分布的分類能力，尚不能代表模型在真實天氣環境中的分類或預測準確率。

此外，目前系統顯示的降雨機率是依照模型分類輸出進行加權計算的估算值，尚未使用真實降雨紀錄進行機率校正，因此不能直接視為經過驗證的實際降雨機率。本專題目前著重於 MLP 模型訓練、邊緣推論部署，以及氣象資料與天空影像特徵整合的實作。

### 4. 未來改進方向
1. **導入真實歷史氣象資料**：使用中央氣象署歷史觀測資料，建立具有時間及地點資訊的訓練資料集。
2. **建立實際降雨標籤**：將模型輸入特徵與後續實際降雨紀錄進行時間對應，建立可供模型訓練及驗證的資料。
3. **改善模型泛化能力**：使用不同季節、天氣型態及觀測條件的資料進行訓練與測試。
4. **建立客觀評估指標**：使用 Accuracy、Precision、Recall、F1-score 等分類指標，以及適合機率預測的校準評估方法。
5. **優化邊緣 AI 推論**：在維持 UNO Q 本地端推論效率的同時，提升模型的可靠性及實際應用能力。

> **注意**：本系統目前為課程專題及技術展示原型，主要展示邊緣 AI 模型訓練、部署與系統整合流程，尚未完成真實氣象預報準確率驗證，不能取代中央氣象署正式氣象預報或官方災害警報。

---

## 九、效能紀錄與測試

本專題將系統運作過程中的相關資訊記錄於 `benchmarks/nowcast_benchmark.csv`：

| 欄位 | 說明 |
| :--- | :--- |
| `timestamp` | 資料紀錄時間 |
| `scenario` | 執行情境 |
| `risk_level` | 模型風險分類 |
| `nowcast_rain_prob` | 降雨機率估算值 |
| `delta_p_3h` | 3 小時氣壓變化 |
| `dewpoint_spread` | 露點溫差 |
| `cape` | 對流可用位能 |
| `cloud_cover` | 雲量 |
| `dark_density` | 暗雲密度 |
| `rb_ratio` | 紅藍光譜比 |
| `edge_infer_ms` | 邊緣推論時間 |
| `rtt_ms` | TCP 通訊往返時間 |
| `vlm_triggered` | 是否觸發 Gemini |
| `vlm_ms` | Gemini 回應時間 |
| `api_saving_pct` | API 使用節省比例紀錄 |

目前的 Benchmark 主要用於系統效能與運作紀錄，並未包含足以計算真實預報準確率的實際降雨標籤，因此不能將其直接解讀為氣象預測準確率測試結果。

---

## 十、Gemini API 設定（選用）

若需啟用 Gemini 雲端影像診斷，請在專案根目錄的 `.env` 設定：

```env
GEMINI_API_KEY=你的_Gemini_API_金鑰
```

重新啟動 Web 戰情室後即可依照系統觸發條件使用 Gemini 2.5 Flash 複檢功能。
- Gemini 為額外的雲端輔助功能，啟用時需要網際網路連線，使用 API 可能產生額外費用。
- 未設定金鑰時，基本邊緣推論功能仍可正常運作。
- 雲端影像診斷結果不應直接視為正式氣象預報。

---

## 十一、常見問題排查

- **問題 1：網頁有顯示資料，但實體 LED 矩陣沒有亮**  
  可能原因為 UNO Q 沒有透過 Arduino App CLI 啟動、Bridge 模組未載入，或 SSH 埠轉發未建立。請依序檢查 `arduino-app-cli app ps` 與 `arduino-app-cli app logs user:sky-radar`（確認 `Bridge 模組載入狀態: True`），並確保視窗 B 的 SSH 轉發連線保持開啟。

- **問題 2：SSH 出現 `Address already in use`**  
  代表筆電的 `5005` 埠可能仍被舊的轉發程序占用。請先執行 `adb forward --remove tcp:5005`，再重新建立 `ssh -L 5005:<UNO_Q容器IP>:5005 -p 2222 arduino@127.0.0.1`。

- **問題 3：重啟 UNO Q 後無法連線**  
  Docker 容器重新建立後 IP 可能改變，請重跑 `docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' sky-radar-main-1` 取得新 IP 後更新 SSH 轉發指令。

- **問題 4：未連接 USB 攝影機時沒有即時畫面**  
  系統會自動啟用內建天空影像模擬功能。若要使用真實影像，請確認 USB 攝影機已正確連接、作業系統可辨識，且未被其他程式占用。

- **問題 5：LED 圖案上下顛倒**  
  由於 USB-C 接線方向可能影響板子的展示方向，可先將板子旋轉 180° 擺放；若需固定接線方向，可調整 `mcu_firmware/sky_radar.ino` 中的 `setPx()` 座標對應方式後重新部署。

- **問題 6：修改程式後如何重新部署？**  
  重新 `adb push` 修改後的檔案至 UNO Q（例如 `adb push edge_mpu/main.py /home/arduino/ArduinoApps/sky-radar/python/main.py`），接著執行：
  ```bash
  arduino-app-cli app stop user:sky-radar
  arduino-app-cli app start user:sky-radar
  ```
  若重新建立了 Docker 容器，請再次查詢容器 IP 並建立 SSH 轉發。

---

## 十二、安全關機

1. **停止筆電端程式**：在視窗 A 按下 `Ctrl + C` 停止 Web 戰情室。
2. **停止 UNO Q App**：在視窗 B 執行 `arduino-app-cli app stop user:sky-radar`。
3. **安全關閉 UNO Q**：執行 `sudo shutdown -h now`，等待完成關機後再拔除 USB-C 傳輸線（請勿直接拔電以免檔案系統損毀）。

---

## 十三、專題總結

本專題以 Arduino UNO Q 為主要運算平台，完成一套結合影像特徵擷取、氣象資料、機器學習及嵌入式硬體控制的天氣風險監測展示系統。完成的主要技術項目包括：
- Arduino UNO Q 雙核心架構整合與跨核心通訊
- OpenCV 天空影像特徵擷取
- MLP 機器學習模型訓練（`7 → 16 → 4`）、部署與邊緣推論
- CWA 與 Open-Meteo 氣象資料整合
- 8×13 LED 矩陣動態顯示
- Flask Web 戰情室與 TCP 通訊斷線保護機制
- 系統執行效能紀錄
- Gemini 雲端影像診斷（選用）

未來若能導入更多真實氣象觀測資料及實際降雨紀錄，將有機會進一步提升模型的實用性與可靠性。
