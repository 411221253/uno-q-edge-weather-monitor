import base64
import csv
import datetime
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template, request

try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # pc_station/
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))       # sky-radar-nowcasting/
EDGE_MPU_DIR = os.path.join(ROOT_DIR, "edge_mpu")
CSV_PATH = os.path.join(ROOT_DIR, "benchmarks", "nowcast_benchmark.csv")

if EDGE_MPU_DIR not in sys.path:
    sys.path.insert(0, EDGE_MPU_DIR)

from meteo_fetcher import MeteoFetcher

MAX_RESP_SIZE = 10 * 1024 * 1024

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

state_lock = threading.Lock()
latest_jpeg = None
latest_telemetry = {
    "connected": False,
    "scenario": "live",
    "risk_level": 0,
    "risk_label": "連線初始化中...",
    "nowcast_rain_prob": 0.0,
    "class_probs": [1.0, 0.0, 0.0, 0.0],
    "edge_infer_ms": 0.0,
    "rtt_ms": 0.0,
    "vlm_triggered": False,
    "vlm_ms": 0.0,
    "vlm_report": "等待 UNO Q 回傳資料...",
    "api_saving_pct": 100.0,
    "meteo": {
        "temperature": 24.0,
        "dewpoint": 17.5,
        "dewpoint_spread": 6.5,
        "surface_pressure": 1013.0,
        "delta_p_3h": 0.0,
        "cape": 200.0,
        "humidity": 65.0,
        "wind_speed": 10.0,
        "precip_prob": 15.0,
        "source": "waiting",
    },
    "vision": {
        "cloud_cover": 0.1,
        "dark_density": 0.05,
        "rb_ratio": 0.55,
        "brightness": 180.0,
    },
}

current_scenario = "live"
force_vlm_flag = False
tts_queue = queue.Queue()
vlm_result_queue = queue.Queue()

vlm_busy = False
last_vlm_report = "目前處於邊緣離線監測模式（風險達 2 級以上或手動觸發時，由筆電呼叫 Gemini 複檢）。"
pc_frames_total = 0
pc_vlm_calls = 0

# 花蓮壽豐預設經緯度，由筆電背景每 5 分鐘抓 CWA（失敗自動備援 Open-Meteo）
meteo_fetcher = MeteoFetcher(latitude=23.89, longitude=121.54, interval_sec=300)


def load_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    candidates = [
        os.path.join(ROOT_DIR, ".env"),
        os.path.join(BASE_DIR, ".env"),
        os.path.join(EDGE_MPU_DIR, ".env"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("GEMINI_API_KEY="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val
    return ""


def call_gemini_vlm(api_key: str, jpeg_bytes: bytes, meteo_d: dict, vision_d: dict, risk_level: int):
    t0 = time.perf_counter()
    prompt = (
        f"你是專業氣象臨近預報員。邊緣感測器偵測到劇烈天氣風險（等級 {risk_level}/3）："
        f"3小時氣壓變化 {meteo_d.get('delta_p_3h', 0)} hPa，露點溫差 {meteo_d.get('dewpoint_spread', 0)}°C，"
        f"對流能量 CAPE {meteo_d.get('cape', 0)} J/kg，天空暗雲密度 {vision_d.get('dark_density', 0)}，"
        f"紅藍光譜比 {vision_d.get('rb_ratio', 0.55)}。"
        f"請結合附圖天空雲層形態，用繁體中文給出一句不超過 45 字的精準雲種判讀與防災提醒。"
    )
    b64_img = base64.b64encode(jpeg_bytes).decode("utf-8")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
            ]
        }]
    }
    try:
        resp = requests.post(url, json=body, timeout=12)
        vlm_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code == 200:
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip().replace("\n", " ")
            return text, vlm_ms, True
        return f"雲端複檢回應異常 (HTTP {resp.status_code})", vlm_ms, False
    except Exception as e:
        vlm_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return f"雲端連線逾時，維持邊緣獨立防護 ({e})", vlm_ms, False


def vlm_background_worker(api_key: str, jpeg_bytes: bytes, meteo_d: dict, vision_d: dict, risk_level: int):
    global vlm_busy, last_vlm_report
    try:
        report, vlm_ms, ok = call_gemini_vlm(api_key, jpeg_bytes, meteo_d, vision_d, risk_level)
        with state_lock:
            last_vlm_report = report
            latest_telemetry["vlm_report"] = report
        vlm_result_queue.put((report, vlm_ms, ok))
    finally:
        with state_lock:
            vlm_busy = False


def tts_worker():
    if not HAS_TTS:
        return
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
    except Exception as e:
        print(f"[語音提示] pyttsx3 初始化失敗，略過語音播報: {e}")
        return
    while True:
        text = tts_queue.get()
        if text:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass


def ensure_adb_forward():
    try:
        subprocess.run(["adb", "forward", "tcp:5005", "tcp:5005"], capture_output=True, timeout=3)
    except Exception:
        pass


def init_csv():
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "scenario", "risk_level", "nowcast_rain_prob",
                "delta_p_3h", "dewpoint_spread", "cape", "cloud_cover",
                "dark_density", "rb_ratio", "edge_infer_ms", "rtt_ms",
                "vlm_triggered", "vlm_ms", "api_saving_pct"
            ])


def append_csv_row(data: dict, rtt_ms: float):
    meteo = data.get("meteo", {})
    vision = data.get("vision", {})
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            data.get("scenario", "live"),
            data.get("risk_level", 0),
            data.get("nowcast_rain_prob", 0.0),
            meteo.get("delta_p_3h", 0.0),
            meteo.get("dewpoint_spread", 0.0),
            meteo.get("cape", 0.0),
            vision.get("cloud_cover", 0.0),
            vision.get("dark_density", 0.0),
            vision.get("rb_ratio", 0.55),
            data.get("edge_infer_ms", 0.0),
            round(rtt_ms, 2),
            int(bool(data.get("vlm_triggered", False))),
            data.get("vlm_ms", 0.0),
            data.get("api_saving_pct", 100.0),
        ])


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def generate_synthetic_sky(scenario: str, tick: int) -> np.ndarray:
    """無實體鏡頭時自動產生對應情境的模擬天空畫面"""
    img = np.zeros((360, 480, 3), dtype=np.uint8)
    if scenario == "clear":
        img[:] = (225, 165, 85)  # 晴朗蔚藍 BGR
        cv2.circle(img, (380, 75), 32, (210, 245, 255), -1)
    elif scenario == "pressure_drop":
        img[:] = (155, 145, 138)
        for i in range(6):
            cx = (80 + i * 75 + tick * 4) % 480
            cv2.ellipse(img, (cx, 120 + (i % 2) * 35), (75, 32), 0, 0, 360, (115, 110, 108), -1)
    elif scenario == "thunderstorm":
        img[:] = (72, 68, 66)
        for i in range(8):
            cx = (50 + i * 65 + tick * 7) % 480
            cv2.ellipse(img, (cx, 100 + (i % 3) * 30), (85, 38), 0, 0, 360, (48, 45, 44), -1)
        if tick % 7 == 0:
            cv2.line(img, (240, 110), (215, 200), (220, 250, 255), 3)
            cv2.line(img, (215, 200), (245, 290), (220, 250, 255), 2)
    else:
        img[:] = (205, 160, 105)
        cx = (140 + tick * 3) % 480
        cv2.ellipse(img, (cx, 110), (70, 28), 0, 0, 360, (240, 240, 240), -1)
    return img


def edge_stream_worker():
    global latest_jpeg, latest_telemetry, force_vlm_flag
    global vlm_busy, last_vlm_report, pc_frames_total, pc_vlm_calls

    init_csv()
    ensure_adb_forward()
    meteo_fetcher.start()

    cap = cv2.VideoCapture(0)
    use_synthetic = not cap.isOpened()
    if use_synthetic:
        print("[提示] 未偵測到 USB 攝影機，啟用內建天空光學模擬畫面。")

    sock = None
    tick = 0

    while True:
        tick += 1
        with state_lock:
            scen = current_scenario
            trigger_vlm = force_vlm_flag
            force_vlm_flag = False

        if not use_synthetic:
            ret, frame = cap.read()
            if not ret or frame is None:
                frame = generate_synthetic_sky(scen, tick)
            else:
                frame = cv2.resize(frame, (480, 360))
        else:
            frame = generate_synthetic_sky(scen, tick)

        # 先編碼未疊字原圖送給 UNO Q（避免標線與文字干擾 live 光學特徵）
        ok_raw, enc_raw = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        raw_bytes = enc_raw.tobytes() if ok_raw else b""

        # 再複製一份畫上 ROI 掃描框與情境浮水印，供網頁 /video_feed 顯示
        hud = frame.copy()
        roi_y = int(hud.shape[0] * 0.70)
        cv2.line(hud, (0, roi_y), (hud.shape[1], roi_y), (0, 220, 255), 1)
        cv2.putText(hud, f"SKY ROI | MODE: {scen.upper()}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        ok_hud, enc_hud = cv2.imencode(".jpg", hud, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok_hud:
            with state_lock:
                latest_jpeg = enc_hud.tobytes()

        if sock is None:
            try:
                ensure_adb_forward()
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(5.0)
                s.connect(("127.0.0.1", 5005))
                sock = s
                print("[連線] 已成功連接 UNO Q 邊緣氣象伺服器 (127.0.0.1:5005)")
            except Exception:
                with state_lock:
                    latest_telemetry["connected"] = False
                time.sleep(1.5)
                continue

        try:
            b64_str = base64.b64encode(raw_bytes).decode("utf-8") if raw_bytes else ""
            meteo_payload = meteo_fetcher.get_latest(scenario=scen)

            req_payload = json.dumps({
                "scenario": scen,
                "force_vlm": trigger_vlm,
                "image_b64": b64_str,
                "meteo": meteo_payload,
            }).encode("utf-8")

            t0 = time.perf_counter()
            sock.sendall(struct.pack(">I", len(req_payload)) + req_payload)
            hdr = recv_exact(sock, 4)
            if not hdr:
                raise ConnectionError("UNO Q 關閉連線")
            resp_len = struct.unpack(">I", hdr)[0]
            if resp_len == 0 or resp_len > MAX_RESP_SIZE:
                raise ConnectionError(f"收到異常回應長度: {resp_len}")
            raw_resp = recv_exact(sock, resp_len)
            if not raw_resp:
                raise ConnectionError("讀取回應不完整")
            rtt_ms = (time.perf_counter() - t0) * 1000.0

            res = json.loads(raw_resp.decode("utf-8"))
            res["connected"] = True
            res["rtt_ms"] = round(rtt_ms, 2)

            # 收割背景已完成的 Gemini 複檢結果
            vlm_triggered_now = False
            vlm_ms_now = 0.0
            try:
                v_report, v_ms, v_ok = vlm_result_queue.get_nowait()
                vlm_triggered_now = True
                vlm_ms_now = v_ms
                if v_ok:
                    print(f"[雲端警報] {v_report}")
                    tts_queue.put(v_report)
                else:
                    print(f"[雲端提醒] {v_report}")
            except queue.Empty:
                pass

            # 若 UNO Q 通知需要雲端複檢，由筆電在背景呼叫 Gemini（不卡住即時畫面與 LED）
            if res.get("vlm_needed") and raw_bytes:
                gemini_key = load_gemini_key()
                if not gemini_key:
                    with state_lock:
                        last_vlm_report = "未在筆電 .env 設定 GEMINI_API_KEY，維持邊緣自主預警。"
                else:
                    with state_lock:
                        can_start_vlm = not vlm_busy
                        if can_start_vlm:
                            vlm_busy = True
                            pc_vlm_calls += 1
                            last_vlm_report = "Gemini 雲種複檢分析中..."
                    if can_start_vlm:
                        threading.Thread(
                            target=vlm_background_worker,
                            args=(
                                gemini_key,
                                raw_bytes,
                                dict(res.get("meteo", {})),
                                dict(res.get("vision", {})),
                                int(res.get("risk_level", 0)),
                            ),
                            daemon=True,
                        ).start()

            with state_lock:
                pc_frames_total += 1
                res["api_saving_pct"] = round(
                    (1.0 - (pc_vlm_calls / max(1, pc_frames_total))) * 100.0, 1
                )
                res["vlm_triggered"] = vlm_triggered_now
                res["vlm_ms"] = vlm_ms_now
                res["vlm_report"] = last_vlm_report
                latest_telemetry = res

            append_csv_row(res, rtt_ms)

        except Exception as e:
            print(f"[通訊重連中] {e}")
            try:
                sock.close()
            except Exception:
                pass
            sock = None
            with state_lock:
                latest_telemetry["connected"] = False

        time.sleep(0.25)


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/status")
def api_status():
    with state_lock:
        return jsonify(latest_telemetry)


@app.route("/api/scenario", methods=["POST"])
def api_scenario():
    global current_scenario
    body = request.get_json(silent=True) or {}
    scen = body.get("scenario", "live")
    if scen in ("live", "clear", "pressure_drop", "thunderstorm"):
        with state_lock:
            current_scenario = scen
    return jsonify({"ok": True, "scenario": current_scenario})


@app.route("/api/trigger_vlm", methods=["POST"])
def api_trigger_vlm():
    global force_vlm_flag
    with state_lock:
        force_vlm_flag = True
    return jsonify({"ok": True})


@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            with state_lock:
                jpg = latest_jpeg
            if jpg is not None:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.08)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    print(f"[啟動] Gemini API Key 長度: {len(load_gemini_key())} | 氣象抓取交由筆電背景執行")
    threading.Thread(target=tts_worker, daemon=True).start()
    threading.Thread(target=edge_stream_worker, daemon=True).start()
    print("[啟動] 氣象雷達戰情室已開啟: http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)