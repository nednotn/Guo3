"""
train.py

作用：
构建 Task A 的训练与验证流程，完成数据加载、模型训练、验证、学习率调度、早停、模型保存和实验日志记录。

关键可调参数：
- BATCH_SIZE / LEARNING_RATE / EPOCHS: 训练超参数
- USE_PRETRAINED: 是否加载预训练权重
- FREEZE_BACKBONE: 是否冻结主干
- MODEL_TYPE: 当前使用的 backbone 类型
- LR_SCHEDULER_PATIENCE: 验证集损失多少轮不改善后降低学习率
- EARLY_STOP_PATIENCE: 验证集损失多少轮不改善后提前停止训练
"""

from pathlib import Path
import csv
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from TaskA_transfer import config
from TaskA_transfer.dataset import TaskADataset
from TaskA_transfer.model import build_taskA_model
# from TaskA_transfer.model_2heads import build_taskA_2heads_model


class WeightedMSELoss(nn.Module):
    """按参数维度加权的 MSE 损失。"""

    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, pred, target):
        sq_error = (pred - target) ** 2
        weighted_sq_error = sq_error * self.weights.view(1, -1)
        return weighted_sq_error.mean()


def ensure_dirs():
    """创建输出目录。"""
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    """固定随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    """为 DataLoader 的每个 worker 设置随机种子。"""
    worker_seed = config.SEED + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def run_one_epoch(model, dataloader, criterion, optimizer, device, training=True):
    """运行一个训练或验证 epoch。"""
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    use_physics_features = getattr(config, "USE_PHYSICS_FEATURES", False)

    for batch in dataloader:
        waveform = batch["waveform"].to(device)
        target = batch["target"].to(device)

        if use_physics_features:
            if "physics_features" not in batch:
                raise RuntimeError(
                    "当前 USE_PHYSICS_FEATURES=True，但 batch 中没有 physics_features。"
                )
            physics_features = batch["physics_features"].to(device)
        else:
            physics_features = None

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            if use_physics_features:
                pred = model(waveform, physics_features)
            else:
                pred = model(waveform)

            loss = criterion(pred, target)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = waveform.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def get_current_lr(optimizer):
    """获取当前学习率。"""
    return optimizer.param_groups[0]["lr"]


def get_experiment_info():
    """收集当前实验配置信息。"""
    return {
        "model_type": config.MODEL_TYPE,
        "use_pretrained": config.USE_PRETRAINED,
        "freeze_backbone": config.FREEZE_BACKBONE,
        "pretrained_checkpoint_path": str(config.PRETRAINED_CHECKPOINT_PATH) if config.USE_PRETRAINED else "",
        "sample_rate": config.SAMPLE_RATE,
        "window_size": config.WINDOW_SIZE,
        "hop_size": config.HOP_SIZE,
        "mel_bins": config.MEL_BINS,
        "fmin": config.FMIN,
        "fmax": config.FMAX,
        "batch_size": config.BATCH_SIZE,
        "num_workers": config.NUM_WORKERS,
        "learning_rate": config.LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY,
        "epochs": config.EPOCHS,
        "seed": config.SEED,
        "target_names": ",".join(config.TARGET_NAMES),
        # === new
        "use_physics_features": getattr(config, "USE_PHYSICS_FEATURES", False),
        "physics_feature_dim": getattr(config, "PHYSICS_FEATURE_DIM", 0),
        "physics_feature_stats_path": str(getattr(config, "PHYSICS_FEATURE_STATS_PATH", "")),
        # === new
        "lr_scheduler_patience": getattr(config, "LR_SCHEDULER_PATIENCE", 15),
        "lr_scheduler_factor": getattr(config, "LR_SCHEDULER_FACTOR", 0.5),
        "min_lr": getattr(config, "MIN_LR", 1e-6),
        "early_stop_patience": getattr(config, "EARLY_STOP_PATIENCE", 60),
        "early_stop_min_delta": getattr(config, "EARLY_STOP_MIN_DELTA", 0.0),
    }


def append_csv_row(csv_path: Path, row_dict: dict):
    """向 CSV 追加一行，不存在则自动写表头。"""
    file_exists = csv_path.exists()

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def main():
    """训练主函数。"""
    ensure_dirs()
    set_seed(config.SEED)

    lr_scheduler_patience = getattr(config, "LR_SCHEDULER_PATIENCE", 15)
    lr_scheduler_factor = getattr(config, "LR_SCHEDULER_FACTOR", 0.5)
    min_lr = getattr(config, "MIN_LR", 1e-6)
    early_stop_patience = getattr(config, "EARLY_STOP_PATIENCE", 60)
    early_stop_min_delta = getattr(config, "EARLY_STOP_MIN_DELTA", 0.0)

    if torch.cuda.is_available() and config.GPU_ID is not None:
        device = torch.device(f"cuda:{config.GPU_ID}")
    else:
        device = torch.device("cpu")

    print(f"当前设备: {device}")
    if device.type == "cuda":
        print(f"当前 GPU 编号: {config.GPU_ID}")
        print(f"当前 GPU 名称: {torch.cuda.get_device_name(config.GPU_ID)}")

    exp_info = get_experiment_info()

    train_dataset = TaskADataset(
        config.TRAIN_DIR,
        normalize_target=True,
        use_physics_features=getattr(config, "USE_PHYSICS_FEATURES", False),
    )

    val_dataset = TaskADataset(
        config.VAL_DIR,
        normalize_target=True,
        use_physics_features=getattr(config, "USE_PHYSICS_FEATURES", False),
    )

    g = torch.Generator()
    g.manual_seed(config.SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        worker_init_fn=seed_worker,
        generator=g
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        worker_init_fn=seed_worker,
        generator=g
    )

    model = build_taskA_model().to(device)
    # model = build_taskA_2heads_model().to(device)

    if config.USE_PRETRAINED:
        model.load_pretrained(str(config.PRETRAINED_CHECKPOINT_PATH))

    criterion = nn.MSELoss()
    # criterion = WeightedMSELoss([1.3, 1.0, 1.5, 1.0, 1.0, 1.0]).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_scheduler_factor,
        patience=lr_scheduler_patience,
        min_lr=min_lr
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    best_model_path = config.CHECKPOINT_DIR / "best_model.pth"
    last_model_path = config.CHECKPOINT_DIR / "last_model.pth"

    feature_tag = "physics" if getattr(config, "USE_PHYSICS_FEATURES", False) else "no_physics"
    history_csv_path = config.LOG_DIR / f"train_history_{config.MODEL_TYPE}_{feature_tag}.csv"
    summary_csv_path = config.LOG_DIR / "experiment_summary.csv"

    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    print(f"随机种子: {config.SEED}")
    print(f"TARGET_NAMES: {config.TARGET_NAMES}")
    print(f"MODEL_TYPE: {config.MODEL_TYPE}")
    print(f"是否加载预训练: {config.USE_PRETRAINED}")
    print(f"是否冻结主干: {config.FREEZE_BACKBONE}")
    print(f"预训练权重路径: {exp_info['pretrained_checkpoint_path']}")

    print(f"是否使用 physics features: {getattr(config, 'USE_PHYSICS_FEATURES', False)}")
    if getattr(config, "USE_PHYSICS_FEATURES", False):
        print(f"physics feature dim: {config.PHYSICS_FEATURE_DIM}")
        print(f"physics feature stats: {config.PHYSICS_FEATURE_STATS_PATH}")

    print(f"sample_rate={config.SAMPLE_RATE}, window_size={config.WINDOW_SIZE}, hop_size={config.HOP_SIZE}")
    print(f"mel_bins={config.MEL_BINS}, fmin={config.FMIN}, fmax={config.FMAX}")
    print(f"batch_size={config.BATCH_SIZE}, lr={config.LEARNING_RATE}, weight_decay={config.WEIGHT_DECAY}, epochs={config.EPOCHS}")
    print(f"ReduceLROnPlateau: patience={lr_scheduler_patience}, factor={lr_scheduler_factor}, min_lr={min_lr}")
    print(f"Early stopping: patience={early_stop_patience}, min_delta={early_stop_min_delta}")

    for epoch in range(config.EPOCHS):
        train_loss = run_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            training=True
        )

        val_loss = run_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            training=False
        )

        old_lr = get_current_lr(optimizer)
        scheduler.step(val_loss)
        current_lr = get_current_lr(optimizer)
        lr_changed = current_lr != old_lr

        improved = val_loss < (best_val_loss - early_stop_min_delta)

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"保存最优模型到: {best_model_path}")
        else:
            epochs_without_improvement += 1

        torch.save(model.state_dict(), last_model_path)

        print(
            f"Epoch [{epoch + 1}/{config.EPOCHS}] "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} "
            f"best_val_loss={best_val_loss:.6f} "
            f"lr={current_lr:.2e} "
            f"no_improve={epochs_without_improvement}/{early_stop_patience}"
        )

        if lr_changed:
            print(f"学习率调整: {old_lr:.2e} -> {current_lr:.2e}")

        history_row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "model_type": config.MODEL_TYPE,
            "use_physics_features": getattr(config, "USE_PHYSICS_FEATURES", False),
            "physics_feature_dim": getattr(config, "PHYSICS_FEATURE_DIM", 0),
            "use_pretrained": config.USE_PRETRAINED,
            "freeze_backbone": config.FREEZE_BACKBONE,
            "learning_rate_initial": config.LEARNING_RATE,
            "learning_rate_current": current_lr,
            "batch_size": config.BATCH_SIZE,
            "fmax": config.FMAX,
            "seed": config.SEED,
            "epochs_without_improvement": epochs_without_improvement,
        }
        append_csv_row(history_csv_path, history_row)

        if epochs_without_improvement >= early_stop_patience:
            print(
                f"验证集损失连续 {early_stop_patience} 个 epoch 未改善，提前停止训练。"
            )
            break

    summary_row = {
        **exp_info,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "best_val_loss": best_val_loss,
        "best_model_path": str(best_model_path),
        "last_model_path": str(last_model_path),
        "stopped_epoch": epoch + 1,
        "final_lr": get_current_lr(optimizer),
    }
    append_csv_row(summary_csv_path, summary_row)

    print("训练完成。")
    print(f"最优验证损失: {best_val_loss:.6f}")
    print(f"最终学习率: {get_current_lr(optimizer):.2e}")
    print(f"训练历史已保存到: {history_csv_path}")
    print(f"实验摘要已保存到: {summary_csv_path}")


if __name__ == "__main__":
    main()

# 使用tmux new -s train1创建一个虚拟的终端，然后ctrl+b，再按d脱离；重联后tmux attach -t train1；最后使用tmux kill-session -t train1结束
# /home/dafx26/miniconda3/envs/torchgpu/bin/python -m TaskA_transfer.train
# 4.4 1:22问题：传文件的时候，太大了，没有将train的csv文件传成功

# 4.16 当前可以调整的：pretrained model、训练轮数、输出头的结构，另外还可以指定使用哪个GPU
# 后续应该重点从3个较难预测的参数入手，重点分析一下数据分布情况；或者考虑一下损失函数的调整