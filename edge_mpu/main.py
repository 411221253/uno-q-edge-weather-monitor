import base64
import json
import os
import socket
import struct
import threading
import time
import cv2
import numpy as np

from sky_vision import extract_sky_features

try:
    from arduino.app_utils import App, Bridge
    HAS_BRIDGE = True
except ImportError:
    App = None
    Bridge = None
    HAS_BRIDGE = False


RISK_NAMES = {
    0: "晴朗穩定 (Clear)",
    1: "多雲觀察 (Cloudy Watch)",
    2: "對流發展警戒 (Convective Alert)",
    3: "劇烈強降雨臨近 (Severe Nowcast)",
}

DEFAULT_METEO = {
    "temperature": 24.0,
    "dewpoint": 18.0,
    "dewpoint_spread": 6.0,
    "surface_pressure": 1013.0,
    "delta_p_3h": 0.0,
    "cape": 150.0,
    "humidity": 68.0,
    "wind_speed": 10.0,
    "precip_prob": 15.0,
    "source": "offline_default",
}

SCENARIO_METEO = {
    "clear": {
        "temperature": 26.5, "dewpoint": 14.0, "dewpoint_spread": 12.5,
        "surface_pressure": 1016.5, "delta_p_3h": 0.8, "cape": 80.0,
        "humidity": 46.0, "wind_speed": 8.0, "precip_prob": 5.0,
        "source": "sim_clear",
    },
    "pressure_drop": {
        "temperature": 25.0, "dewpoint": 22.8, "dewpoint_spread": 2.2,
        "surface_pressure": 1006.0, "delta_p_3h": -2.4, "cape": 1150.0,
        "humidity": 88.0, "wind_speed": 28.0, "precip_prob": 65.0,
        "source": "sim_pressure_drop",
    },
    "thunderstorm": {
        "temperature": 24.0, "dewpoint": 23.2, "dewpoint_spread": 0.8,
        "surface_pressure": 1001.5, "delta_p_3h": -4.2, "cape": 2450.0,
        "humidity": 95.0, "wind_speed": 48.0, "precip_prob": 96.0,
        "source": "sim_thunderstorm",
    },
}

MAX_MSG_SIZE = 10 * 1024 * 1024  # 單筆 TCP 封包上限 10 MB


def _merge_meteo(scenario: str, incoming) -> dict:
    """以情境預設值為底，安全合併筆電端傳來的即時氣象字典"""
    base = dict(SCENARIO_METEO.get(scenario, DEFAULT_METEO))
    if isinstance(incoming, dict):
        for k, v in incoming.items():
            if v is None:
                continue
            if k == "source":
                base[k] = str(v)
            else:
                try:
                    num = float(v)
                    if np.isfinite(num):
                        base[k] = num
                except (TypeError, ValueError):
                    pass
    return base


class EdgeNowcastEngine:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, "nowcast_mlp.npz")

        weights = np.load(model_path)
        self.W1 = weights["W1"]
        self.b1 = weights["b1"]
        self.W2 = weights["W2"]
        self.b2 = weights["b2"]
        self.mean = weights["mean"]
        self.std = weights["std"]

        print("[系統] Edge MLP 模型載入成功（離線邊緣模式，氣象與雲端交由筆電閘道處理）")
        print(f"[系統] Bridge 模組載入狀態: {HAS_BRIDGE}")

        self._lock = threading.Lock()
        self._bridge_lock = threading.Lock()
        # 預設 mode=0（未連線待機），網站連線並傳送資料前不點亮天氣動畫
        self.latest_mcu_payload = [0, 0, 0, 0]
        self.active_clients = 0
        self._last_heartbeat_send = 0.0
        self.prev_risk_level = 0
        self.last_vlm_time = 0.0
        self.last_vlm_report = "UNO Q 離線邊緣推論中（氣象抓取與 Gemini 複檢交由筆電執行）。"
        self.frames_total = 0
        self.vlm_calls = 0

    def predict_mlp(self, feat_vec: np.ndarray):
        t0 = time.perf_counter()
        xn = (feat_vec - self.mean) / self.std
        h = np.maximum(0.0, xn @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        risk_level = int(np.argmax(probs))
        # 結合各等級權重估算未來 30 分鐘局部降雨機率
        rain_prob = float(np.clip((probs[1] * 25.0 + probs[2] * 70.0 + probs[3] * 98.0), 2.0, 99.0))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return risk_level, round(rain_prob, 1), probs.tolist(), round(infer_ms, 3)

    def _send_radar(self, payload: list):
        if HAS_BRIDGE and Bridge is not None:
            with self._bridge_lock:
                try:
                    # 4 個獨立 int 參數：risk, wind, prob, mode(0=待機, 1=即時, 2=模擬)
                    r, w, p, m = (
                        int(payload[0]),
                        int(payload[1]),
                        int(payload[2]),
                        int(payload[3]),
                    )
                    Bridge.call("setRadar", r, w, p, m)
                except Exception as e:
                    print(f"[Bridge 警告] {e}")

    def on_client_connected(self):
        with self._lock:
            self.active_clients += 1

    def on_client_disconnected(self):
        with self._lock:
            self.active_clients = max(0, self.active_clients - 1)
            should_reset = (self.active_clients == 0)
            if should_reset:
                self.latest_mcu_payload = [0, 0, 0, 0]
                self._last_heartbeat_send = time.monotonic()
        if should_reset:
            self._send_radar([0, 0, 0, 0])
            print("[系統] 筆電戰情室已離線，LED 矩陣切回待機")

    def push_to_mcu(self, payload: list):
        with self._lock:
            self.latest_mcu_payload = list(payload)
            self._last_heartbeat_send = time.monotonic()
        self._send_radar(payload)

    def heartbeat_sync(self):
        now = time.monotonic()
        with self._lock:
            if now - self._last_heartbeat_send < 1.0:
                should_send = False
                payload = None
            else:
                should_send = True
                payload = list(self.latest_mcu_payload)
                self._last_heartbeat_send = now
        if should_send:
            self._send_radar(payload)
        else:
            time.sleep(0.05)

    def process_packet(self, req: dict) -> dict:
        scenario = req.get("scenario", "live")
        force_vlm = bool(req.get("force_vlm", False))
        img_b64 = req.get("image_b64", "")

        jpeg_bytes = b""
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        if img_b64:
            try:
                jpeg_bytes = base64.b64decode(img_b64)
                arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None:
                    frame = decoded
            except Exception as e:
                print(f"[影像警告] 解碼失敗，改用空畫面: {e}")

        # 優先採用筆電端傳來的氣象資料；未傳送時以情境預設值補足
        meteo_d = _merge_meteo(scenario, req.get("meteo"))
        vision_d = extract_sky_features(frame, scenario=scenario)

        # 特徵順序對齊 train_edge_model.py
        feat = np.array([
            meteo_d["delta_p_3h"],
            meteo_d["dewpoint_spread"],
            meteo_d["cape"],
            meteo_d["humidity"],
            vision_d["cloud_cover"],
            vision_d["dark_density"],
            vision_d["rb_ratio"],
        ], dtype=np.float32)

        risk_level, nowcast_prob, class_probs, edge_ms = self.predict_mlp(feat)
        self.frames_total += 1

        # 更新 STM32U585 8x13 LED 矩陣顯示（1=即時偵測, 2=網站模擬）
        wind_byte = int(np.clip(meteo_d["wind_speed"], 0, 100))
        prob_byte = int(np.clip(nowcast_prob, 0, 100))
        mode_byte = 1 if scenario == "live" else 2
        self.push_to_mcu([risk_level, wind_byte, prob_byte, mode_byte])

        # 事件驅動旗標：只通知筆電端何時該呼叫 Gemini，不在板端發網路請求
        now = time.time()
        vlm_needed = False
        should_trigger = force_vlm or (
            risk_level >= 2 and (risk_level > self.prev_risk_level or (now - self.last_vlm_time) > 25.0)
        )

        if should_trigger and jpeg_bytes:
            vlm_needed = True
            self.vlm_calls += 1
            self.last_vlm_time = now

        self.prev_risk_level = risk_level
        api_saving_pct = round((1.0 - (self.vlm_calls / max(1, self.frames_total))) * 100.0, 1)

        return {
            "scenario": scenario,
            "risk_level": risk_level,
            "risk_label": RISK_NAMES[risk_level],
            "nowcast_rain_prob": nowcast_prob,
            "class_probs": [round(p, 3) for p in class_probs],
            "edge_infer_ms": edge_ms,
            "vlm_triggered": False,
            "vlm_needed": vlm_needed,
            "vlm_ms": 0.0,
            "vlm_report": self.last_vlm_report,
            "api_saving_pct": api_saving_pct,
            "meteo": meteo_d,
            "vision": vision_d,
        }


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def start_tcp_server(engine: EdgeNowcastEngine, port: int = 5005):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(2)
    print(f"[系統] UNO Q 邊緣氣象雷達伺服器啟動，監聽 Port {port}...")

    while True:
        conn, addr = srv.accept()
        print(f"[連線] 筆電戰情室已連線: {addr}")
        engine.on_client_connected()
        try:
            while True:
                hdr = recv_exact(conn, 4)
                if not hdr:
                    break
                msg_len = struct.unpack(">I", hdr)[0]
                if msg_len == 0 or msg_len > MAX_MSG_SIZE:
                    print(f"[連線警告] 收到異常封包長度: {msg_len}")
                    break
                raw = recv_exact(conn, msg_len)
                if not raw:
                    break
                req = json.loads(raw.decode("utf-8"))
                res = engine.process_packet(req)
                out_bytes = json.dumps(res, ensure_ascii=False).encode("utf-8")
                conn.sendall(struct.pack(">I", len(out_bytes)) + out_bytes)
        except Exception as e:
            print(f"[連線中斷] {e}")
        finally:
            conn.close()
            engine.on_client_disconnected()


engine = EdgeNowcastEngine()
threading.Thread(target=start_tcp_server, args=(engine, 5005), daemon=True).start()

if HAS_BRIDGE and App is not None:
    App.run(user_loop=engine.heartbeat_sync)
else:
    while True:
        engine.heartbeat_sync()