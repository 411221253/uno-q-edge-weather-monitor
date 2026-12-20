import os
import numpy as np


def generate_meteo_dataset(n_samples: int = 3200, seed: int = 42):
    """生成 7 維大氣物理與天空視覺特徵訓練集（0:晴朗, 1:多雲, 2:對流警戒, 3:劇烈降雨臨近）"""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 7), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % 4
        y[i] = cls
        if cls == 0:
            X[i] = [
                rng.normal(0.8, 0.6),
                rng.normal(9.5, 2.0),
                rng.uniform(0, 300),
                rng.normal(55, 8),
                rng.uniform(0.0, 0.25),
                rng.uniform(0.0, 0.15),
                rng.normal(0.56, 0.05),
            ]
        elif cls == 1:
            X[i] = [
                rng.normal(-0.3, 0.5),
                rng.normal(5.0, 1.5),
                rng.uniform(200, 700),
                rng.normal(72, 7),
                rng.uniform(0.35, 0.70),
                rng.uniform(0.15, 0.35),
                rng.normal(0.78, 0.06),
            ]
        elif cls == 2:
            X[i] = [
                rng.normal(-1.8, 0.6),
                rng.normal(2.2, 0.8),
                rng.uniform(800, 1600),
                rng.normal(84, 5),
                rng.uniform(0.65, 0.90),
                rng.uniform(0.40, 0.68),
                rng.normal(0.92, 0.04),
            ]
        else:
            X[i] = [
                rng.normal(-3.4, 0.7),
                rng.normal(0.7, 0.4),
                rng.uniform(1400, 2500),
                rng.normal(93, 4),
                rng.uniform(0.85, 1.00),
                rng.uniform(0.68, 0.95),
                rng.normal(0.99, 0.03),
            ]
    return X, y


def train():
    X, y = generate_meteo_dataset(3200)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xn = (X - mean) / std

    idx = np.random.default_rng(123).permutation(len(Xn))
    split = int(0.8 * len(Xn))
    X_tr, y_tr = Xn[idx[:split]], y[idx[:split]]
    X_va, y_va = Xn[idx[split:]], y[idx[split:]]

    rng = np.random.default_rng(7)
    W1 = rng.normal(0, 0.3, (7, 16)).astype(np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    W2 = rng.normal(0, 0.3, (16, 4)).astype(np.float32)
    b2 = np.zeros(4, dtype=np.float32)

    lr = 0.08
    Y_onehot = np.eye(4, dtype=np.float32)[y_tr]

    for _ in range(400):
        z1 = X_tr @ W1 + b1
        a1 = np.maximum(0, z1)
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

    va_logits = np.maximum(0, X_va @ W1 + b1) @ W2 + b2
    acc = (va_logits.argmax(axis=1) == y_va).mean() * 100

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nowcast_mlp.npz")
    np.savez(out_path, W1=W1, b1=b1, W2=W2, b2=b2, mean=mean, std=std)
    print(f"[訓練完成] 模型已儲存至 {out_path} | 驗證集準確率: {acc:.2f}%")


if __name__ == "__main__":
    train()