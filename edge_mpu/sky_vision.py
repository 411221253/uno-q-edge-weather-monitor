import cv2
import numpy as np


def extract_sky_features(frame: np.ndarray, roi_top_ratio: float = 0.70, scenario: str = "live") -> dict:
    """
    萃取天空畫面 ROI 的三項光學物理特徵：
1. cloud_cover: 雲層覆蓋率 (0.0 ~ 1.0)
2. dark_density: 暗雲光學密度 (0.0 ~ 1.0)
3. rb_ratio: 紅藍光譜比 R/B (晴空偏藍約 0.55，厚雨雲偏灰暗約 0.98)
    """
    if scenario == "clear":
        return {"cloud_cover": 0.12, "dark_density": 0.05, "rb_ratio": 0.55, "brightness": 185.0}
    if scenario == "pressure_drop":
        return {"cloud_cover": 0.78, "dark_density": 0.52, "rb_ratio": 0.91, "brightness": 108.0}
    if scenario == "thunderstorm":
        return {"cloud_cover": 0.96, "dark_density": 0.84, "rb_ratio": 0.99, "brightness": 62.0}

    h, w = frame.shape[:2]
    roi_h = max(1, int(h * roi_top_ratio))
    roi = frame[:roi_h, :]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # 非晴朗藍天色相（藍天 Hue 約在 95~130 且飽和度較高）視為雲層覆蓋
    is_blue_sky = (h_ch >= 92) & (h_ch <= 132) & (s_ch >= 55) & (v_ch >= 80)
    cloud_cover = float(1.0 - np.mean(is_blue_sky))

    # 低亮度且低飽和度區域視為厚重暗雲
    is_dark_cloud = (v_ch < 115) & (s_ch < 90)
    dark_density = float(np.mean(is_dark_cloud))

    # 計算紅藍通道比值 R / B
    b_mean = float(np.mean(roi[:, :, 0])) + 1e-5
    r_mean = float(np.mean(roi[:, :, 2]))
    rb_ratio = float(np.clip(r_mean / b_mean, 0.45, 1.15))

    brightness = float(np.mean(v_ch))

    return {
        "cloud_cover": round(cloud_cover, 3),
        "dark_density": round(dark_density, 3),
        "rb_ratio": round(rb_ratio, 3),
        "brightness": round(brightness, 1),
    }