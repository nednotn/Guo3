"""
compute_feature_stats.py

作用：
遍历训练集 .npz 文件，计算 physics features 的训练集 mean/std，并保存到 model_result。

关键可调参数：
- TRAIN_DIR: 训练集路径
- SAMPLE_RATE: 特征提取使用的采样率
- PHYSICS_FEATURE_STATS_PATH: mean/std 保存路径
"""

import argparse
import re
from pathlib import Path

import librosa
import numpy as np

from TaskA_transfer import config
from TaskA_transfer.physics_features import (
    extract_physics_features,
    PHYSICS_FEATURE_NAMES,
)


EPS = 1e-12


def collect_npz_files(data_dir: Path):
    """收集训练集中的 npz 文件。"""
    npz_files = sorted(data_dir.glob("random_IR_[0-9]*.npz"))

    valid_files = []
    for npz_path in npz_files:
        match = re.search(r"random_IR_(\d+)$", npz_path.stem)
        if match is None:
            print(f"[跳过] npz 命名不符合规则: {npz_path.name}")
            continue

        idx = match.group(1)
        csv_path = data_dir / f"random_IR_params_{idx}.csv"

        if not csv_path.exists():
            print(f"[跳过] 缺少参数文件: {csv_path.name}")
            continue

        valid_files.append(npz_path)

    return valid_files


def load_waveform_from_npz(npz_path: Path):
    """从 npz 读取未归一化 IR，并重采样到 config.SAMPLE_RATE。"""
    try:
        with np.load(npz_path) as data:
            if "ir" not in data:
                raise RuntimeError(f"npz 中缺少 'ir' 字段: {npz_path}")
            if "sample_rate" not in data:
                raise RuntimeError(f"npz 中缺少 'sample_rate' 字段: {npz_path}")

            waveform = np.asarray(data["ir"], dtype=np.float32)
            src_sr = int(data["sample_rate"])
    except Exception as e:
        raise RuntimeError(f"读取 npz 失败: {npz_path}, 错误: {e}")

    if waveform.ndim != 1:
        waveform = np.squeeze(waveform)
        if waveform.ndim != 1:
            raise RuntimeError(
                f"ir 维度异常，应为 1 维: {npz_path}, 实际 shape={waveform.shape}"
            )

    if src_sr != config.SAMPLE_RATE:
        waveform = librosa.resample(
            waveform,
            orig_sr=src_sr,
            target_sr=config.SAMPLE_RATE
        ).astype(np.float32)

    return waveform


def compute_stats(npz_files, max_samples=None):
    """计算所有 physics features 的 mean/std。"""
    if max_samples is not None:
        npz_files = npz_files[:max_samples]

    features_list = []

    for i, npz_path in enumerate(npz_files):
        waveform = load_waveform_from_npz(npz_path)
        features = extract_physics_features(waveform, config.SAMPLE_RATE)

        if not np.all(np.isfinite(features)):
            print(f"[警告] 特征存在 NaN/Inf，已跳过: {npz_path.name}")
            continue

        features_list.append(features)

        if (i + 1) % 500 == 0 or (i + 1) == len(npz_files):
            print(f"已处理: {i + 1}/{len(npz_files)}")

    if len(features_list) == 0:
        raise RuntimeError("没有成功提取任何 physics features。")

    feature_matrix = np.stack(features_list, axis=0).astype(np.float32)

    mean = np.mean(feature_matrix, axis=0).astype(np.float32)
    std = np.std(feature_matrix, axis=0).astype(np.float32)
    raw_std = std.copy()

    std = np.maximum(std, EPS).astype(np.float32)

    return feature_matrix, mean, std, raw_std


def save_stats(mean, std, raw_std, save_path: Path):
    """保存 mean/std 到 npz 文件。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        save_path,
        mean=mean,
        std=std,
        raw_std=raw_std,
        feature_names=np.array(PHYSICS_FEATURE_NAMES),
    )


def print_summary(feature_matrix, mean, std, raw_std):
    """打印特征统计摘要。"""
    feature_min = np.min(feature_matrix, axis=0)
    feature_max = np.max(feature_matrix, axis=0)

    print("\nphysics feature 统计结果:")
    print("-" * 100)
    print(f"{'idx':>3}  {'name':<28}  {'mean':>14}  {'std':>14}  {'min':>14}  {'max':>14}")
    print("-" * 100)

    for i, name in enumerate(PHYSICS_FEATURE_NAMES):
        print(
            f"{i:>3}  {name:<28}  "
            f"{mean[i]:>14.6g}  "
            f"{raw_std[i]:>14.6g}  "
            f"{feature_min[i]:>14.6g}  "
            f"{feature_max[i]:>14.6g}"
        )

    print("-" * 100)

    near_zero_std = [
        PHYSICS_FEATURE_NAMES[i]
        for i, value in enumerate(raw_std)
        if value < 1e-8
    ]

    if near_zero_std:
        print("\n[警告] 以下特征 std 接近 0，后续可能信息量很低:")
        for name in near_zero_std:
            print(f"  - {name}")


def main():
    """主函数。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="调试用：最多处理多少个样本。默认处理完整训练集。"
    )
    args = parser.parse_args()

    print("开始计算 physics feature 训练集统计量")
    print(f"训练集目录: {config.TRAIN_DIR}")
    print(f"目标采样率: {config.SAMPLE_RATE}")
    print(f"保存路径: {config.PHYSICS_FEATURE_STATS_PATH}")

    if list(config.PHYSICS_FEATURE_NAMES) != list(PHYSICS_FEATURE_NAMES):
        raise RuntimeError("config.py 与 physics_features.py 中的特征名称不一致。")

    npz_files = collect_npz_files(config.TRAIN_DIR)

    if len(npz_files) == 0:
        raise RuntimeError(f"训练集目录中没有找到可用 npz: {config.TRAIN_DIR}")

    print(f"可用训练样本数: {len(npz_files)}")

    feature_matrix, mean, std, raw_std = compute_stats(
        npz_files=npz_files,
        max_samples=args.max_samples
    )

    save_stats(
        mean=mean,
        std=std,
        raw_std=raw_std,
        save_path=config.PHYSICS_FEATURE_STATS_PATH
    )

    print_summary(feature_matrix, mean, std, raw_std)

    print("\n统计量保存完成:")
    print(config.PHYSICS_FEATURE_STATS_PATH)


if __name__ == "__main__":
    main()

# test
# python -m TaskA_transfer.compute_feature_stats --max_samples 20