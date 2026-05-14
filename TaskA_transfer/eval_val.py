"""
eval_val.py

作用：
在验证集上评估训练好的 Task A 模型，输出整体 NMSE、各参数 NMSE、各参数 MAE，
并保存预测结果与可视化图像。

关键可调参数：
- --checkpoint: 待评估模型权重路径
- --val_dir: 验证集路径，默认使用 config.VAL_DIR
- --batch_size: 评估 batch size
- --device: 评估设备
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from TaskA_transfer import config
from TaskA_transfer.dataset import TaskADataset
from TaskA_transfer.model import build_taskA_model
#from TaskA_transfer.model_2heads import build_taskA_2heads_model
'''
# 如果当前训练使用线性归一化版本，则启用下面这一组
from TaskA_transfer.label_utils import (
    denormalize_numpy,
    PARAM_RANGES,
    TARGET_ORDER,
)
'''
# 如果当前训练使用 log 归一化版本，则启用下面这一组

from TaskA_transfer.label_utils_log import (
    denormalize_numpy,
    PARAM_RANGES,
    TARGET_ORDER,
)


def build_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    """构建模型并加载训练权重。"""
    #model = build_taskA_2heads_model().to(device)
    model = build_taskA_model().to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def get_param_range_array():
    """返回按 TARGET_ORDER 排列的参数范围数组。"""
    ranges = []
    for name in TARGET_ORDER:
        low, high = PARAM_RANGES[name]
        ranges.append(high - low)
    return np.array(ranges, dtype=np.float64)


def evaluate(model, dataloader, device):
    """在验证集上推理并收集预测结果。"""
    all_audio_names = []
    all_pred_norm = []
    all_target_norm = []

    use_physics_features = getattr(config, "USE_PHYSICS_FEATURES", False)

    with torch.no_grad():
        for batch in dataloader:
            waveform = batch["waveform"].to(device)
            target_norm = batch["target"].cpu().numpy()
            audio_names = batch["audio_name"]

            if use_physics_features:
                if "physics_features" not in batch:
                    raise RuntimeError(
                        "当前 USE_PHYSICS_FEATURES=True，但 batch 中没有 physics_features。"
                    )

                physics_features = batch["physics_features"].to(device)
                pred_norm = model(waveform, physics_features).cpu().numpy()
            else:
                pred_norm = model(waveform).cpu().numpy()

            pred_norm = np.clip(pred_norm, 0.0, 1.0)

            all_audio_names.extend(list(audio_names))
            all_pred_norm.append(pred_norm)
            all_target_norm.append(target_norm)

    all_pred_norm = np.concatenate(all_pred_norm, axis=0)
    all_target_norm = np.concatenate(all_target_norm, axis=0)

    all_pred = np.stack([denormalize_numpy(x) for x in all_pred_norm], axis=0)
    all_target = np.stack([denormalize_numpy(x) for x in all_target_norm], axis=0)

    return all_audio_names, all_pred_norm, all_target_norm, all_pred, all_target


def compute_metrics(pred, target):
    """计算 overall NMSE、各参数 NMSE、各参数 MAE。"""
    param_ranges = get_param_range_array()
    normalized_sq_error = ((pred - target) / param_ranges) ** 2

    per_param_nmse = normalized_sq_error.mean(axis=0)
    overall_nmse = per_param_nmse.mean()

    per_param_mae = np.abs(pred - target).mean(axis=0)

    return overall_nmse, per_param_nmse, per_param_mae


def save_metrics_csv(output_dir: Path, overall_nmse, per_param_nmse, per_param_mae):
    """保存指标摘要。"""
    rows = [
        {"metric": "overall_nmse", "value": float(overall_nmse)},
        {
            "metric": "use_physics_features",
            "value": str(getattr(config, "USE_PHYSICS_FEATURES", False))
        },
        {
            "metric": "physics_feature_dim",
            "value": int(getattr(config, "PHYSICS_FEATURE_DIM", 0))
        },
    ]

    for i, name in enumerate(TARGET_ORDER):
        rows.append({"metric": f"{name}_nmse", "value": float(per_param_nmse[i])})
    for i, name in enumerate(TARGET_ORDER):
        rows.append({"metric": f"{name}_mae", "value": float(per_param_mae[i])})

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "metrics_summary.csv", index=False)


def save_predictions_csv(output_dir: Path, audio_names, pred, target):
    """保存逐样本预测结果。"""
    rows = []
    for i, audio_name in enumerate(audio_names):
        row = {"audio_name": audio_name}
        for j, name in enumerate(TARGET_ORDER):
            row[f"{name}_true"] = float(target[i, j])
            row[f"{name}_pred"] = float(pred[i, j])
            row[f"{name}_abs_error"] = float(abs(pred[i, j] - target[i, j]))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "val_predictions.csv", index=False)


def plot_scatter(pred, target, output_dir: Path):
    """绘制各参数预测值 vs 真实值散点图。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    log_params = {"mu", "D_mu", "T0_mu"}

    for i, name in enumerate(TARGET_ORDER):
        ax = axes[i]
        x = target[:, i]
        y = pred[:, i]

        ax.scatter(x, y, s=10, alpha=0.6)
        xy_min = min(x.min(), y.min())
        xy_max = max(x.max(), y.max())
        ax.plot([xy_min, xy_max], [xy_min, xy_max], linestyle="--", linewidth=1)

        if name in log_params:
            ax.set_xscale("log")
            ax.set_yscale("log")

        ax.set_title(name)
        ax.set_xlabel("True")
        ax.set_ylabel("Pred")

    fig.tight_layout()
    fig.savefig(output_dir / "scatter_all_params.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_hist(pred, target, output_dir: Path):
    """绘制各参数误差直方图。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, name in enumerate(TARGET_ORDER):
        ax = axes[i]
        error = pred[:, i] - target[:, i]
        ax.hist(error, bins=30, alpha=0.8)
        ax.axvline(0.0, linestyle="--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Pred - True")
        ax.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(output_dir / "error_hist_all_params.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_vs_true(pred, target, output_dir: Path):
    """绘制各参数误差 vs 真实值图。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    log_params = {"mu", "D_mu", "T0_mu"}

    for i, name in enumerate(TARGET_ORDER):
        ax = axes[i]
        x = target[:, i]
        error = pred[:, i] - target[:, i]

        ax.scatter(x, error, s=10, alpha=0.6)
        ax.axhline(0.0, linestyle="--", linewidth=1)

        if name in log_params:
            ax.set_xscale("log")

        ax.set_title(name)
        ax.set_xlabel("True")
        ax.set_ylabel("Pred - True")

    fig.tight_layout()
    fig.savefig(output_dir / "error_vs_true_all_params.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_norm(pred_norm, target_norm, output_dir: Path):
    """绘制各参数归一化预测值 vs 归一化真实值散点图。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, name in enumerate(TARGET_ORDER):
        ax = axes[i]
        x = target_norm[:, i]
        y = pred_norm[:, i]

        ax.scatter(x, y, s=10, alpha=0.6)
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1)

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(name)
        ax.set_xlabel("True (normalized)")
        ax.set_ylabel("Pred (normalized)")

    fig.tight_layout()
    fig.savefig(output_dir / "scatter_all_params_norm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_hist_norm(pred_norm, target_norm, output_dir: Path):
    """绘制各参数归一化误差直方图。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, name in enumerate(TARGET_ORDER):
        ax = axes[i]
        error_norm = pred_norm[:, i] - target_norm[:, i]

        ax.hist(error_norm, bins=30, alpha=0.8)
        ax.axvline(0.0, linestyle="--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Pred_norm - True_norm")
        ax.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(output_dir / "error_hist_all_params_norm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_vs_true_norm(pred_norm, target_norm, output_dir: Path):
    """绘制各参数归一化误差 vs 归一化真实值图。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, name in enumerate(TARGET_ORDER):
        ax = axes[i]
        x = target_norm[:, i]
        error_norm = pred_norm[:, i] - target_norm[:, i]

        ax.scatter(x, error_norm, s=10, alpha=0.6)
        ax.axhline(0.0, linestyle="--", linewidth=1)

        ax.set_xlim(-0.02, 1.02)
        ax.set_title(name)
        ax.set_xlabel("True (normalized)")
        ax.set_ylabel("Pred_norm - True_norm")

    fig.tight_layout()
    fig.savefig(output_dir / "error_vs_true_all_params_norm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bar(per_param_nmse, per_param_mae, output_dir: Path):
    """绘制各参数 NMSE 柱状图。"""
    fig, axes = plt.subplots(1, 1, figsize=(14, 5))

    axes.bar(TARGET_ORDER, per_param_nmse)
    axes.set_title("Per-parameter NMSE")
    axes.set_xlabel("Parameter")
    axes.set_ylabel("NMSE")
    axes.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(output_dir / "metric_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """主函数。"""
    parser = argparse.ArgumentParser(description="在验证集上评估 Task A 模型")

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="模型权重路径，例如 model_result/checkpoints/best_model.pth"
    )
    parser.add_argument(
        "--val_dir",
        type=str,
        default=str(config.VAL_DIR),
        help="验证集路径，默认使用 config.VAL_DIR"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=config.BATCH_SIZE,
        help="评估 batch size"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="评估设备，例如 cuda:3 或 cpu；默认使用 config.GPU_ID"
    )

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    val_dir = Path(args.val_dir)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available() and config.GPU_ID is not None:
            device = torch.device(f"cuda:{config.GPU_ID}")
        else:
            device = torch.device("cpu")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"模型权重不存在: {checkpoint_path}")
    if not val_dir.exists():
        raise FileNotFoundError(f"验证集目录不存在: {val_dir}")

    feature_tag = "physics" if getattr(config, "USE_PHYSICS_FEATURES", False) else "no_physics"
    output_dir = config.MODEL_RESULT_ROOT / f"{checkpoint_path.stem}_{feature_tag}_visl"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"当前设备: {device}")
    if device.type == "cuda":
        print(f"当前 GPU 编号: {device.index}")
        print(f"当前 GPU 名称: {torch.cuda.get_device_name(device.index)}")
    print(f"验证集路径: {val_dir}")
    print(f"模型权重: {checkpoint_path}")
    print(f"输出目录: {output_dir}")
    print(f"是否使用 physics features: {getattr(config, 'USE_PHYSICS_FEATURES', False)}")
    if getattr(config, "USE_PHYSICS_FEATURES", False):
        print(f"physics feature dim: {config.PHYSICS_FEATURE_DIM}")
        print(f"physics feature stats: {config.PHYSICS_FEATURE_STATS_PATH}")

    dataset = TaskADataset(val_dir, normalize_target=True, use_physics_features=getattr(config, "USE_PHYSICS_FEATURES", False))
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )

    model = build_model(checkpoint_path, device)

    audio_names, pred_norm, target_norm, pred, target = evaluate(model, dataloader, device)
    overall_nmse, per_param_nmse, per_param_mae = compute_metrics(pred, target)

    print("\n===== Evaluation Results =====")
    print(f"overall_nmse: {overall_nmse:.8f}")
    for i, name in enumerate(TARGET_ORDER):
        print(f"{name}_nmse: {per_param_nmse[i]:.8f}")
    for i, name in enumerate(TARGET_ORDER):
        print(f"{name}_mae: {per_param_mae[i]:.8f}")

    save_metrics_csv(output_dir, overall_nmse, per_param_nmse, per_param_mae)
    save_predictions_csv(output_dir, audio_names, pred, target)

    plot_scatter(pred, target, output_dir)
    plot_error_hist(pred, target, output_dir)
    plot_error_vs_true(pred, target, output_dir)

    plot_scatter_norm(pred_norm, target_norm, output_dir)
    plot_error_hist_norm(pred_norm, target_norm, output_dir)
    plot_error_vs_true_norm(pred_norm, target_norm, output_dir)

    plot_metric_bar(per_param_nmse, per_param_mae, output_dir)

    print("\n结果已保存完成。")


if __name__ == "__main__":
    main()


# 如果没有进入PANNs_Guo1 -- cd /home/dafx26/，使用这个指令的时候注意config中的输出路径要是model_results
"""
/home/dafx26/miniconda3/envs/torchgpu/bin/python -m TaskA_transfer.eval_val \
  --checkpoint /home/dafx26/PANNs_Guo3/model_result/checkpoints/last_model.pth \
  --val_dir /home/dafx26/PANNs_Guo3/data_npz/val_npz
"""

# 5000数据集的测评，数据存放在PANNs_Guo1/val_data2/random-IR-5000-1.0s
# 使用这个指令的时候注意config中的输出路径应该是val_data2
"""
/home/dafx26/miniconda3/envs/torchgpu/bin/python -m TaskA_transfer.eval_val \
  --checkpoint /home/dafx26/PANNs_Guo3/model_result/checkpoints/best_model4.pth \
  --val_dir /home/dafx26/PANNs_Guo3/data_npz/val_npz
"""