"""
check_distribution.py

作用：
统计并可视化 train / val 中 6 个目标参数的分布情况，
用于检查训练集和验证集是否存在分布偏移，尤其关注 mu 相关的 3 个参数。

关键可调参数：
- SAVE_DIR: 统计结果与图像保存目录
- BINS: 直方图分箱数量
- SHOW_PLOT: 是否弹出图像窗口
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from TaskA_transfer import config
from TaskA_transfer.label_utils import normalize_numpy


SAVE_DIR = config.MODEL_RESULT_ROOT / "distribution_check"
BINS = 50
SHOW_PLOT = False


TARGET_NAMES = config.TARGET_NAMES


def ensure_dir(path: Path):
    """确保目录存在。"""
    path.mkdir(parents=True, exist_ok=True)


def read_one_target(csv_path: Path, normalize: bool = False) -> np.ndarray:
    """从单个参数文件计算 6 维目标。"""
    df = pd.read_csv(csv_path)

    if len(df) != 1:
        raise RuntimeError(f"参数文件行数异常，应为 1 行: {csv_path}")

    row = df.iloc[0]

    Ly = float(row["Ly"])
    h = float(row["h"])
    T0 = float(row["T0"])
    rho = float(row["rho"])
    E = float(row["E"])
    nu = float(row["nu"])
    op_x = float(row["op_x"])
    op_y = float(row["op_y"])

    mu = rho / h
    D = E * (h ** 3) / (12.0 * (1.0 - nu ** 2))
    D_over_mu = D / mu
    T0_over_mu = T0 / mu

    target = np.array(
        [mu, D_over_mu, T0_over_mu, Ly, op_x, op_y],
        dtype=np.float64
    )

    if normalize:
        target = normalize_numpy(target)

    return target


def collect_targets(data_dir: Path, normalize: bool = False) -> np.ndarray:
    """收集一个目录下所有样本的 6 维目标。"""
    csv_files = sorted(data_dir.glob("random_IR_params_*.csv"))

    targets = []
    for csv_path in csv_files:
        target = read_one_target(csv_path, normalize=normalize)
        targets.append(target)

    if len(targets) == 0:
        raise RuntimeError(f"目录中未找到参数文件: {data_dir}")

    return np.stack(targets, axis=0)  # [N, 6]


def summarize_targets(targets: np.ndarray, split_name: str) -> pd.DataFrame:
    """统计一个 split 的参数分布。"""
    rows = []

    for i, name in enumerate(TARGET_NAMES):
        x = targets[:, i]
        rows.append({
            "split": split_name,
            "param": name,
            "count": len(x),
            "min": np.min(x),
            "max": np.max(x),
            "mean": np.mean(x),
            "std": np.std(x),
            "median": np.median(x),
            "p01": np.quantile(x, 0.01),
            "p05": np.quantile(x, 0.05),
            "p25": np.quantile(x, 0.25),
            "p75": np.quantile(x, 0.75),
            "p95": np.quantile(x, 0.95),
            "p99": np.quantile(x, 0.99),
        })

    return pd.DataFrame(rows)


def compare_mean_std(train_targets: np.ndarray, val_targets: np.ndarray) -> pd.DataFrame:
    """比较 train / val 的均值与标准差差异。"""
    rows = []

    for i, name in enumerate(TARGET_NAMES):
        tr = train_targets[:, i]
        va = val_targets[:, i]

        train_mean = np.mean(tr)
        val_mean = np.mean(va)
        train_std = np.std(tr)
        val_std = np.std(va)

        rows.append({
            "param": name,
            "train_mean": train_mean,
            "val_mean": val_mean,
            "mean_diff": val_mean - train_mean,
            "mean_ratio": val_mean / (train_mean + 1e-12),
            "train_std": train_std,
            "val_std": val_std,
            "std_diff": val_std - train_std,
            "std_ratio": val_std / (train_std + 1e-12),
        })

    return pd.DataFrame(rows)


def plot_hist_overlay(train_targets: np.ndarray, val_targets: np.ndarray, save_path: Path, title_suffix: str):
    """绘制 train / val 叠加直方图。"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, name in enumerate(TARGET_NAMES):
        ax = axes[i]
        ax.hist(train_targets[:, i], bins=BINS, alpha=0.6, density=True, label="train")
        ax.hist(val_targets[:, i], bins=BINS, alpha=0.6, density=True, label="val")
        ax.set_title(f"{name} ({title_suffix})")
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    if SHOW_PLOT:
        plt.show()
    plt.close()


def plot_boxplot(train_targets: np.ndarray, val_targets: np.ndarray, save_path: Path, title_suffix: str):
    """绘制 train / val 箱线图。"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, name in enumerate(TARGET_NAMES):
        ax = axes[i]
        ax.boxplot(
            [train_targets[:, i], val_targets[:, i]],
            labels=["train", "val"],
            showfliers=True
        )
        ax.set_title(f"{name} ({title_suffix})")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    if SHOW_PLOT:
        plt.show()
    plt.close()


def main():
    """主函数。"""
    ensure_dir(SAVE_DIR)

    train_dir = config.TRAIN_DIR
    val_dir = config.VAL_DIR

    print(f"读取训练集目录: {train_dir}")
    print(f"读取验证集目录: {val_dir}")

    # 原始值
    train_raw = collect_targets(train_dir, normalize=False)
    val_raw = collect_targets(val_dir, normalize=False)

    # 归一化值
    train_norm = collect_targets(train_dir, normalize=True)
    val_norm = collect_targets(val_dir, normalize=True)

    print(f"train_raw shape: {train_raw.shape}")
    print(f"val_raw shape: {val_raw.shape}")
    print(f"train_norm shape: {train_norm.shape}")
    print(f"val_norm shape: {val_norm.shape}")

    # 统计表
    raw_summary = pd.concat([
        summarize_targets(train_raw, "train"),
        summarize_targets(val_raw, "val")
    ], ignore_index=True)

    norm_summary = pd.concat([
        summarize_targets(train_norm, "train"),
        summarize_targets(val_norm, "val")
    ], ignore_index=True)

    raw_compare = compare_mean_std(train_raw, val_raw)
    norm_compare = compare_mean_std(train_norm, val_norm)

    raw_summary_path = SAVE_DIR / "raw_summary.csv"
    norm_summary_path = SAVE_DIR / "norm_summary.csv"
    raw_compare_path = SAVE_DIR / "raw_compare.csv"
    norm_compare_path = SAVE_DIR / "norm_compare.csv"

    raw_summary.to_csv(raw_summary_path, index=False)
    norm_summary.to_csv(norm_summary_path, index=False)
    raw_compare.to_csv(raw_compare_path, index=False)
    norm_compare.to_csv(norm_compare_path, index=False)

    # 图像
    plot_hist_overlay(
        train_raw, val_raw,
        SAVE_DIR / "hist_overlay_raw.png",
        "raw"
    )

    plot_hist_overlay(
        train_norm, val_norm,
        SAVE_DIR / "hist_overlay_norm.png",
        "normalized"
    )

    plot_boxplot(
        train_raw, val_raw,
        SAVE_DIR / "boxplot_raw.png",
        "raw"
    )

    plot_boxplot(
        train_norm, val_norm,
        SAVE_DIR / "boxplot_norm.png",
        "normalized"
    )

    print("统计完成，结果已保存到:")
    print(SAVE_DIR)
    print("重点查看文件：")
    print("- raw_compare.csv")
    print("- norm_compare.csv")
    print("- hist_overlay_raw.png")
    print("- hist_overlay_norm.png")


if __name__ == "__main__":
    main()

# /home/dafx26/miniconda3/envs/torchgpu/bin/python -m TaskA_transfer.check_distribution