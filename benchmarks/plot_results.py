import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))      # benchmarks/
ROOT_DIR = os.path.dirname(BASE_DIR)                       # sky-radar-nowcasting/
EDGE_MPU_DIR = os.path.join(ROOT_DIR, "edge_mpu")
CSV_PATH = os.path.join(BASE_DIR, "nowcast_benchmark.csv")
MODEL_PATH = os.path.join(EDGE_MPU_DIR, "nowcast_mlp.npz")
FIG_DIR = os.path.join(BASE_DIR, "figures")

REQUIRED_COLS = [
    "nowcast_rain_prob",
    "delta_p_3h",
    "rb_ratio",
    "edge_infer_ms",
    "rtt_ms",
    "vlm_triggered",
    "vlm_ms",
    "api_saving_pct",
]


def _load_clean_csv():
    if not (os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 0):
        return pd.DataFrame()
    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as e:
        print(f"[警告] 讀取 CSV 失敗，將以示意資料出圖: {e}")
        return pd.DataFrame()

    if len(df) == 0 or not all(col in df.columns for col in REQUIRED_COLS):
        return pd.DataFrame()

    for col in REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _train_and_eval_mlp(X: np.ndarray, y: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, seed: int = 7) -> float:
    """使用與 train_edge_model.py 相同的超參數訓練並評估單模態 / 多模態 MLP"""
    X_tr_raw = X[tr_idx]
    X_va_raw = X[va_idx]
    mean = X_tr_raw.mean(axis=0)
    std = X_tr_raw.std(axis=0) + 1e-6
    X_tr = (X_tr_raw - mean) / std
    X_va = (X_va_raw - mean) / std
    y_tr, y_va = y[tr_idx], y[va_idx]

    in_dim = X_tr.shape[1]
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.3, (in_dim, 16)).astype(np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    W2 = rng.normal(0, 0.3, (16, 4)).astype(np.float32)
    b2 = np.zeros(4, dtype=np.float32)

    lr = 0.08
    Y_onehot = np.eye(4, dtype=np.float32)[y_tr]

    for _ in range(400):
        z1 = X_tr @ W1 + b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ W2 + b2
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        dz2 = (probs - Y_onehot) / len(X_tr)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X_tr.T @ dz1
        db1 = dz1.sum(axis=0)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    va_logits = np.maximum(0.0, X_va @ W1 + b1) @ W2 + b2
    return float((va_logits.argmax(axis=1) == y_va).mean() * 100.0)


def _eval_ablation():
    """從 train_edge_model.py 的資料集實際計算單模態與融合模型驗證準確率"""
    if EDGE_MPU_DIR not in sys.path:
        sys.path.insert(0, EDGE_MPU_DIR)

    try:
        from train_edge_model import generate_meteo_dataset
    except Exception as e:
        print(f"[警告] 找不到 train_edge_model.py，略過圖 3 計算: {e}")
        return None, ""

    X, y = generate_meteo_dataset(3200, seed=42)
    idx = np.random.default_rng(123).permutation(len(X))
    split = int(0.8 * len(X))
    tr_idx, va_idx = idx[:split], idx[split:]

    acc_meteo = _train_and_eval_mlp(X[:, :4], y, tr_idx, va_idx, seed=7)
    acc_vision = _train_and_eval_mlp(X[:, 4:], y, tr_idx, va_idx, seed=7)

    fusion_note = "Synthetic Val Set (n=640)"
    acc_fusion = None
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        try:
            w = np.load(MODEL_PATH)
            needed = {"W1", "b1", "W2", "b2", "mean", "std"}
            if needed.issubset(w.files) and w["W1"].shape == (7, 16):
                X_va_n = (X[va_idx] - w["mean"]) / w["std"]
                logits = np.maximum(0.0, X_va_n @ w["W1"] + w["b1"]) @ w["W2"] + w["b2"]
                acc_fusion = float((logits.argmax(axis=1) == y[va_idx]).mean() * 100.0)
                fusion_note = "Synthetic Val Set (n=640, using nowcast_mlp.npz)"
        except Exception as e:
            print(f"[警告] 讀取 nowcast_mlp.npz 失敗，改以重訓評估: {e}")

    if acc_fusion is None:
        acc_fusion = _train_and_eval_mlp(X, y, tr_idx, va_idx, seed=7)
        fusion_note = "Synthetic Val Set (n=640, retrained inline)"

    return [acc_meteo, acc_vision, acc_fusion], fusion_note


def generate_figures():
    os.makedirs(FIG_DIR, exist_ok=True)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")

    df = _load_clean_csv()
    has_csv = len(df) > 0

    # 圖 1：端雲架構推論延遲對比與雲端 API 呼叫節省率
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    edge_vals = df["edge_infer_ms"].dropna() if has_csv else pd.Series(dtype=float)
    edge_vals = edge_vals[edge_vals >= 0]
    has_edge = len(edge_vals) > 0
    edge_ms = float(edge_vals.mean()) if has_edge else 1.45

    rtt_vals = df["rtt_ms"].dropna() if has_csv else pd.Series(dtype=float)
    rtt_vals = rtt_vals[rtt_vals > 0]
    has_rtt = len(rtt_vals) > 0
    rtt_ms = float(rtt_vals.mean()) if has_rtt else 14.8

    vlm_vals = df.loc[df["vlm_ms"] > 0, "vlm_ms"].dropna() if has_csv else pd.Series(dtype=float)
    has_vlm = len(vlm_vals) > 0
    vlm_ms = float(vlm_vals.mean()) if has_vlm else 1280.0

    labels = [
        "UNO Q Edge MLP\n(Local Inference)" + ("" if has_edge else "\n[Est.]"),
        "Edge + USB RTT\n(PC <-> UNO Q)" + ("" if has_rtt else "\n[Est.]"),
        "Cloud Gemini VLM\n(PC Gateway, Event)" + ("" if has_vlm else "\n[Est.]"),
    ]
    raw_lats = [edge_ms, rtt_ms, vlm_ms]
    plot_lats = [max(0.01, v) for v in raw_lats]
    colors = ["#10b981", "#3b82f6", "#8b5cf6"]
    measured_flags = [has_edge, has_rtt, has_vlm]

    bars = ax1.bar(labels, plot_lats, color=colors, width=0.52)
    for bar, is_real in zip(bars, measured_flags):
        if not is_real:
            bar.set_hatch("//")
            bar.set_alpha(0.65)
            bar.set_edgecolor("#1e293b")

    ax1.set_yscale("log")
    ymin = max(0.005, min(plot_lats) * 0.3)
    ymax = max(plot_lats) * 3.2
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Latency (ms, Log Scale)")
    ax1.set_title("End-to-End Inference Latency Comparison")
    for bar, raw_val, plot_val in zip(bars, raw_lats, plot_lats):
        txt = f"{raw_val:.2f} ms" if raw_val < 1.0 else f"{raw_val:.1f} ms"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            plot_val * 1.25,
            txt,
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    saving_series = df["api_saving_pct"].dropna() if has_csv else pd.Series(dtype=float)
    has_saving = len(saving_series) > 0
    saving_pct = float(np.clip(saving_series.iloc[-1], 0.0, 100.0)) if has_saving else 91.5
    vlm_count = int((df["vlm_triggered"] > 0).sum()) if has_csv else 0

    pie_vals, pie_colors = [], []
    if saving_pct > 0:
        pie_vals.append(saving_pct)
        pie_colors.append("#0ea5e9")
    if saving_pct < 100:
        pie_vals.append(100.0 - saving_pct)
        pie_colors.append("#f59e0b")

    ax2.pie(
        pie_vals,
        colors=pie_colors,
        startangle=140,
        autopct=lambda p: f"{p:.1f}%" if p >= 3.0 else "",
        textprops={"fontsize": 10, "fontweight": "bold", "color": "#0f172a"},
    )
    ax2.legend(
        [
            f"Filtered by Edge MLP ({saving_pct:.1f}%)",
            f"Cloud VLM Calls ({100.0 - saving_pct:.1f}%)",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.14),
        frameon=False,
        fontsize=9,
    )
    if has_saving:
        ax2.set_title(f"Cloud VLM Call Reduction\n(Latest Session Saving | {len(df)} CSV rows, {vlm_count} VLM responses)")
    else:
        ax2.set_title("Cloud VLM Call Reduction\n[Demo Reference]")

    plt.tight_layout()
    fig1_path = os.path.join(FIG_DIR, "fig1_latency_and_savings.png")
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close()

    # 圖 2：鋒面過境 / 情境切換時序變化曲線
    fig, ax1 = plt.subplots(figsize=(10.5, 4.3), dpi=300)
    ts_df = df[["nowcast_rain_prob", "rb_ratio", "delta_p_3h"]].dropna() if has_csv else pd.DataFrame()
    if len(ts_df) >= 12:
        sub = ts_df.tail(60).reset_index(drop=True)
        t_axis = np.arange(len(sub))
        rain_prob = sub["nowcast_rain_prob"].values
        rb_ratio = sub["rb_ratio"].values
        delta_p = sub["delta_p_3h"].values
        fig2_title = "Multimodal Front Passage Nowcasting Time-Series (Measured CSV)"
    else:
        t_axis = np.arange(40)
        rain_prob = np.concatenate([np.linspace(8, 18, 12), np.linspace(22, 68, 14), np.linspace(75, 97, 14)])
        rb_ratio = np.concatenate([np.linspace(0.55, 0.62, 12), np.linspace(0.65, 0.91, 14), np.linspace(0.92, 0.99, 14)])
        delta_p = np.concatenate([np.linspace(0.8, 0.1, 12), np.linspace(-0.2, -2.1, 14), np.linspace(-2.3, -4.2, 14)])
        fig2_title = "Multimodal Front Passage Nowcasting Time-Series [Demo Reference]"

    dp_norm = np.clip((delta_p + 5.0) / 6.5, 0.0, 1.15)

    ax1.plot(t_axis, rain_prob, color="#ef4444", linewidth=2.5, label="Nowcast Rain Probability (%)")
    ax1.set_xlabel("Sample Step (~0.25s + RTT / frame)")
    ax1.set_ylabel("Nowcast Rain Probability (%)", color="#ef4444", fontweight="bold")
    ax1.set_ylim(0, 105)

    ax2 = ax1.twinx()
    ax2.plot(t_axis, rb_ratio, color="#2563eb", linestyle="--", linewidth=2.0, label="Sky Optical R/B Ratio")
    ax2.plot(
        t_axis,
        dp_norm,
        color="#059669",
        linestyle=":",
        linewidth=2.2,
        label="Normalized ΔP3h (-5.0 to +1.5 hPa)",
    )
    ax2.set_ylabel("Optical R/B & Normalized Pressure", color="#2563eb", fontweight="bold")
    ax2.set_ylim(0.0, 1.15)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    ax1.set_title(fig2_title)

    plt.tight_layout()
    fig2_path = os.path.join(FIG_DIR, "fig2_front_passage_timeseries.png")
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close()

    # 圖 3：單模態 vs. 多模態融合模型準確率對比（由 train_edge_model.py 資料集實算）
    accs, fusion_note = _eval_ablation()
    if accs is not None:
        fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=300)
        models = [
            "Meteorology Only\n(4 Features: ΔP, T-Td, CAPE, RH)",
            "Sky Vision Only\n(3 Features: Cloud, Dark, R/B)",
            "Proposed Edge Fusion MLP\n(All 7 Features)",
        ]
        bar_colors = ["#94a3b8", "#38bdf8", "#10b981"]

        bars = ax.bar(models, accs, color=bar_colors, width=0.48)
        y_floor = 50.0 if min(accs) >= 55.0 else 0.0
        ax.set_ylim(y_floor, 108)
        ax.set_ylabel("Validation Accuracy (%)")
        ax.set_title(f"Single-Modality vs. Fusion MLP Ablation\n({fusion_note})")
        for bar, val in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=11,
            )

        plt.tight_layout()
        fig3_path = os.path.join(FIG_DIR, "fig3_ablation_accuracy.png")
        plt.savefig(fig3_path, bbox_inches="tight")
        plt.close()
        print(
            f"[消融評估] 氣象={accs[0]:.2f}% | 視覺={accs[1]:.2f}% | 融合={accs[2]:.2f}% ({fusion_note})"
        )

    print(
        f"[圖表完成] CSV 筆數={len(df)} | VLM 實測筆數={len(vlm_vals)} | "
        f"輸出目錄: {FIG_DIR}"
    )


if __name__ == "__main__":
    generate_figures()