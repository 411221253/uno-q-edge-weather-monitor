from collections import deque
import math
import os
import threading
import time
import requests


def load_cwa_key() -> str:
    key = os.environ.get("CWA_API_KEY", "").strip()
    if key:
        return key

    base_dir = os.path.dirname(os.path.abspath(__file__))   # edge_mpu/
    root_dir = os.path.dirname(base_dir)                     # sky-radar-nowcasting/
    candidates = [
        os.path.join(root_dir, ".env"),
        os.path.join(root_dir, "pc_station", ".env"),
        os.path.join(base_dir, ".env"),
        "/home/arduino/.env",
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("CWA_API_KEY="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val
    return ""


def _parse_float(val, min_v=None, max_v=None):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "X":
        return None
    if s.upper() == "T":
        return 0.1
    try:
        x = float(s)
    except ValueError:
        return None
    if x <= -90.0:
        return None
    if min_v is not None and x < min_v:
        return None
    if max_v is not None and x > max_v:
        return None
    return x


def _last_valid(seq):
    vals = [v for v in (seq or []) if v is not None]
    return float(vals[-1]) if vals else None


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _calc_dewpoint(temp_c: float, rh_pct: float) -> float:
    rh = max(1.0, min(100.0, float(rh_pct)))
    a, b = 17.625, 243.04
    gamma = math.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return round((b * gamma) / (a - gamma), 1)


def _estimate_precip_prob(weather_text: str, rain_mm, rh: float) -> float:
    if rain_mm is not None and rain_mm > 0.0:
        return 85.0
    w = str(weather_text or "")
    if "雷" in w:
        return 90.0
    if "雨" in w:
        return 75.0
    if "陰" in w:
        return 35.0
    if "多雲" in w:
        return 20.0
    if "晴" in w:
        return 5.0
    return round(max(5.0, min(70.0, (rh - 50.0) * 1.2)), 1)


class MeteoFetcher:
    def __init__(self, latitude=23.89, longitude=121.54, interval_sec=300):
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.interval_sec = max(60, int(interval_sec))
        self.cwa_key = load_cwa_key()

        self._lock = threading.Lock()
        self._running = False
        history_len = max(60, int(4 * 3600 / self.interval_sec) + 2)
        self._pressure_history = deque(maxlen=history_len)  # (unix_ts, pressure_hpa)
        self._latest = {
            "temperature": 24.0,
            "dewpoint": 18.0,
            "dewpoint_spread": 6.0,
            "surface_pressure": 1013.0,
            "delta_p_3h": 0.0,
            "cape": 150.0,
            "humidity": 68.0,
            "wind_speed": 10.0,
            "precip_prob": 15.0,
            "source": "init",
        }

    def start(self):
        if self._running:
            return
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        self._fetch_once()
        while self._running:
            time.sleep(self.interval_sec)
            self._fetch_once()

    def _pick_nearest_cwa_station(self, dataset_id: str):
        url = f"https://opendata.cwa.gov.tw/api/v1/rest/datastore/{dataset_id}"
        resp = requests.get(
            url,
            params={"Authorization": self.cwa_key, "format": "JSON"},
            timeout=15,
        )
        if resp.status_code != 200:
            snippet = resp.text.replace("\n", " ").strip()[:200]
            print(f"[氣象警告] {dataset_id} 回傳 HTTP {resp.status_code}: {snippet}")
            return None

        stations = (resp.json().get("records") or {}).get("Station") or []
        candidates = []
        for st in stations:
            geo = st.get("GeoInfo") or {}
            lat = lon = None
            for coord in geo.get("Coordinates") or []:
                if coord.get("CoordinateName") == "WGS84":
                    lat = _parse_float(coord.get("StationLatitude"), -90.0, 90.0)
                    lon = _parse_float(coord.get("StationLongitude"), -180.0, 180.0)
                    break
            if lat is None or lon is None:
                continue

            we = st.get("WeatherElement") or {}
            temp = _parse_float(we.get("AirTemperature"), -15.0, 50.0)
            rh = _parse_float(we.get("RelativeHumidity"), 1.0, 100.0)
            pres = _parse_float(we.get("AirPressure"), 800.0, 1080.0)
            if temp is None or rh is None or pres is None:
                continue

            ws_ms = _parse_float(we.get("WindSpeed"), 0.0, 100.0)
            rain_mm = _parse_float((we.get("Now") or {}).get("Precipitation"), 0.0, 500.0)
            dist = _haversine_km(self.latitude, self.longitude, lat, lon)
            candidates.append((dist, st, temp, rh, pres, ws_ms, rain_mm, we.get("Weather", "")))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[0]

    def _fetch_upper_air_supplement(self):
        """從 Open-Meteo 選配補強地面測站缺少的 CAPE 與初始 3 小時氣壓差"""
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "hourly": "surface_pressure,cape",
                    "past_hours": 4,
                    "forecast_hours": 1,
                    "timezone": "Asia/Taipei",
                },
                timeout=6,
            )
            resp.raise_for_status()
            hourly = resp.json().get("hourly") or {}
            press = [float(p) for p in (hourly.get("surface_pressure") or []) if p is not None]
            cape = _last_valid(hourly.get("cape"))
            dp3 = round(press[-1] - press[max(0, len(press) - 4)], 2) if len(press) >= 2 else None
            return dp3, (round(cape, 1) if cape is not None else None)
        except Exception:
            return None, None

    def _fetch_open_meteo_fallback(self) -> bool:
        """CWA 金鑰未設定或抓取失敗時，改用免金鑰 Open-Meteo 取得即時氣象"""
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,precipitation_probability,cape",
                    "wind_speed_unit": "kmh",
                    "past_hours": 4,
                    "forecast_hours": 1,
                    "timezone": "Asia/Taipei",
                },
                timeout=8,
            )
            resp.raise_for_status()
            hourly = resp.json().get("hourly") or {}

            temp = _last_valid(hourly.get("temperature_2m"))
            rh = _last_valid(hourly.get("relative_humidity_2m"))
            pres = _last_valid(hourly.get("surface_pressure"))
            if temp is None or rh is None or pres is None:
                return False

            ws_kmh = _last_valid(hourly.get("wind_speed_10m"))
            prob = _last_valid(hourly.get("precipitation_probability"))
            cape = _last_valid(hourly.get("cape"))
            press_list = [float(p) for p in (hourly.get("surface_pressure") or []) if p is not None]
            dp3 = round(press_list[-1] - press_list[max(0, len(press_list) - 4)], 2) if len(press_list) >= 2 else 0.0

            dew = _calc_dewpoint(temp, rh)
            spread = round(temp - dew, 1)
            wind_kmh = round(ws_kmh if ws_kmh is not None else 0.0, 1)
            precip_prob = round(prob, 1) if prob is not None else _estimate_precip_prob("", None, rh)
            cape_val = round(cape, 1) if cape is not None else 150.0

            record = {
                "temperature": round(temp, 1),
                "dewpoint": dew,
                "dewpoint_spread": spread,
                "surface_pressure": round(pres, 1),
                "delta_p_3h": dp3,
                "cape": cape_val,
                "humidity": round(rh, 1),
                "wind_speed": wind_kmh,
                "precip_prob": precip_prob,
                "source": "Open-Meteo(fallback)",
            }
            with self._lock:
                self._latest = record

            print(
                f"[氣象] Open-Meteo 備援 | {temp:.1f}°C RH {rh:.0f}% P {pres:.1f}hPa "
                f"風速 {wind_kmh}km/h ΔP3h {dp3}hPa CAPE {cape_val}J/kg 降雨機率 {precip_prob}%"
            )
            return True
        except Exception as e:
            print(f"[氣象警告] Open-Meteo 備援也失敗: {e}")
            return False

    def _calc_local_delta_p_3h(self, now_ts: float, cur_p: float):
        self._pressure_history.append((now_ts, cur_p))
        target_ts = now_ts - 3 * 3600
        old_samples = [(ts, p) for ts, p in self._pressure_history if now_ts - ts >= 2.5 * 3600]
        if not old_samples:
            return None
        _, ref_p = min(old_samples, key=lambda item: abs(item[0] - target_ts))
        return round(cur_p - ref_p, 2)

    def _fetch_once(self):
        if not self.cwa_key:
            self.cwa_key = load_cwa_key()

        picked = None
        used_ds = ""
        if self.cwa_key:
            for ds in ("O-A0001-001", "O-A0003-001"):
                try:
                    picked = self._pick_nearest_cwa_station(ds)
                    if picked is not None:
                        used_ds = ds
                        break
                except Exception as e:
                    print(f"[氣象警告] 抓取 {ds} 失敗: {e}")
        else:
            print("[氣象警告] 未設定 CWA_API_KEY，改用 Open-Meteo 備援。")

        if picked is None:
            if not self._fetch_open_meteo_fallback():
                print("[氣象警告] 無法更新即時氣象，維持目前數值。")
            return

        dist_km, st, temp, rh, pres, ws_ms, rain_mm, weather_txt = picked
        st_name = st.get("StationName", "未知")
        st_id = st.get("StationId", "")
        obs_time = (st.get("ObsTime") or {}).get("DateTime", "")
        wind_kmh = round((ws_ms if ws_ms is not None else 0.0) * 3.6, 1)
        dew = _calc_dewpoint(temp, rh)
        spread = round(temp - dew, 1)

        local_dp3 = self._calc_local_delta_p_3h(time.time(), pres)
        sup_dp3, sup_cape = self._fetch_upper_air_supplement()
        delta_p_3h = local_dp3 if local_dp3 is not None else (sup_dp3 if sup_dp3 is not None else 0.0)
        cape = sup_cape if sup_cape is not None else 150.0
        precip_prob = _estimate_precip_prob(weather_txt, rain_mm, rh)

        record = {
            "temperature": round(temp, 1),
            "dewpoint": dew,
            "dewpoint_spread": spread,
            "surface_pressure": round(pres, 1),
            "delta_p_3h": delta_p_3h,
            "cape": cape,
            "humidity": round(rh, 1),
            "wind_speed": wind_kmh,
            "precip_prob": precip_prob,
            "source": f"CWA:{st_id}({st_name})/{used_ds}",
        }
        with self._lock:
            self._latest = record

        print(
            f"[氣象] CWA {st_name}({st_id}) {dist_km:.1f}km @ {obs_time} | "
            f"{temp}°C RH {rh:.0f}% P {pres:.1f}hPa 風速 {wind_kmh}km/h "
            f"ΔP3h {delta_p_3h}hPa CAPE {cape}J/kg ({weather_txt})"
        )

    def get_latest(self, scenario="live") -> dict:
        if scenario == "clear":
            return {
                "temperature": 26.5, "dewpoint": 14.0, "dewpoint_spread": 12.5,
                "surface_pressure": 1016.5, "delta_p_3h": 0.8, "cape": 80.0,
                "humidity": 46.0, "wind_speed": 8.0, "precip_prob": 5.0,
                "source": "sim_clear",
            }
        if scenario == "pressure_drop":
            return {
                "temperature": 25.0, "dewpoint": 22.8, "dewpoint_spread": 2.2,
                "surface_pressure": 1006.0, "delta_p_3h": -2.4, "cape": 1150.0,
                "humidity": 88.0, "wind_speed": 28.0, "precip_prob": 65.0,
                "source": "sim_pressure_drop",
            }
        if scenario == "thunderstorm":
            return {
                "temperature": 24.0, "dewpoint": 23.2, "dewpoint_spread": 0.8,
                "surface_pressure": 1001.5, "delta_p_3h": -4.2, "cape": 2450.0,
                "humidity": 95.0, "wind_speed": 48.0, "precip_prob": 96.0,
                "source": "sim_thunderstorm",
            }
        with self._lock:
            return dict(self._latest)