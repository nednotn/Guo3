"""
dataset.py

作用：
读取 Task A 的 .npz 音频、参数标签和 physics features，返回 waveform、physics_features 与 6 维 target。

关键可调参数：
- 文件名匹配规则：_collect_samples()
- 音频读取与重采样：_load_waveform()
- 标签是否归一化：normalize_target
- 是否使用物理特征：use_physics_features
"""

import re
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import librosa

from TaskA_transfer import config
from TaskA_transfer.label_utils_log import normalize_numpy
from TaskA_transfer.physics_features import extract_physics_features, PHYSICS_FEATURE_NAMES

# 如果后续你想切回线性归一化版本，只需要把上一行改成：
# from TaskA_transfer.label_utils import normalize_numpy


class TaskADataset(Dataset):
    """读取 Task A 数据集。"""

    def __init__(
        self,
        data_dir: Path,
        normalize_target: bool = True,
        use_physics_features: bool = None,
    ):
        self.data_dir = Path(data_dir)
        self.normalize_target = normalize_target

        if use_physics_features is None:
            use_physics_features = getattr(config, "USE_PHYSICS_FEATURES", False)
        self.use_physics_features = use_physics_features

        self.physics_mean = None
        self.physics_std = None

        if self.use_physics_features:
            self._load_physics_feature_stats()

        self.samples = self._collect_samples()

        if len(self.samples) == 0:
            raise RuntimeError(f"没有找到可用样本: {self.data_dir}")

    def _load_physics_feature_stats(self):
        """加载训练集 physics feature 的 mean/std。"""
        stats_path = Path(config.PHYSICS_FEATURE_STATS_PATH)

        if not stats_path.exists():
            raise FileNotFoundError(
                f"找不到 physics feature 统计文件: {stats_path}\n"
                f"请先运行: python -m TaskA_transfer.compute_feature_stats"
            )

        data = np.load(stats_path, allow_pickle=True)

        self.physics_mean = np.asarray(data["mean"], dtype=np.float32)
        self.physics_std = np.asarray(data["std"], dtype=np.float32)

        if "feature_names" in data:
            saved_names = [str(x) for x in data["feature_names"]]
            current_names = list(PHYSICS_FEATURE_NAMES)

            if saved_names != current_names:
                raise RuntimeError(
                    "physics feature 名称不一致，请重新运行 compute_feature_stats.py。\n"
                    f"stats 中的特征名: {saved_names}\n"
                    f"当前代码特征名: {current_names}"
                )

        expected_dim = len(PHYSICS_FEATURE_NAMES)

        if self.physics_mean.shape[0] != expected_dim:
            raise RuntimeError(
                f"physics mean 维度错误: got {self.physics_mean.shape}, "
                f"expected ({expected_dim},)"
            )

        if self.physics_std.shape[0] != expected_dim:
            raise RuntimeError(
                f"physics std 维度错误: got {self.physics_std.shape}, "
                f"expected ({expected_dim},)"
            )

        self.physics_std = np.maximum(self.physics_std, 1e-12).astype(np.float32)

    def _collect_samples(self) -> List[Dict]:
        """仅匹配 npz 文件和对应的参数 csv 文件。"""
        npz_files = sorted(self.data_dir.glob("random_IR_[0-9]*.npz"))
        samples = []

        for npz_path in npz_files:
            stem = npz_path.stem
            match = re.search(r"random_IR_(\d+)$", stem)
            if match is None:
                print(f"[跳过] npz 命名不符合规则: {npz_path.name}")
                continue

            idx = match.group(1)
            csv_path = self.data_dir / f"random_IR_params_{idx}.csv"

            if not csv_path.exists():
                print(f"[跳过] 缺少参数文件: {csv_path.name}")
                continue

            samples.append({
                "npz_path": npz_path,
                "csv_path": csv_path,
                "sample_id": idx
            })

        return samples

    def __len__(self) -> int:
        """返回样本数。"""
        return len(self.samples)

    def _load_waveform(self, npz_path: Path) -> np.ndarray:
        """从 npz 读取未归一化 IR，并按 config.SAMPLE_RATE 重采样。"""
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

        return waveform.astype(np.float32)

    def _read_param_csv(self, csv_path: Path) -> np.ndarray:
        """从原始参数 csv 计算 Task A 的 6 维目标。"""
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

        # 按最新版官方 baseline 的可辨识参数定义
        mu = rho * h
        D_mu = E * (h ** 2) / (12.0 * (1.0 - nu ** 2) * rho)
        T0_mu = T0 / mu

        target = np.array(
            [mu, D_mu, T0_mu, Ly, op_x, op_y],
            dtype=np.float32
        )

        if self.normalize_target:
            target = normalize_numpy(target)

        return target

    def _compute_physics_features(self, waveform: np.ndarray) -> np.ndarray:
        """提取并标准化 physics features。"""
        features = extract_physics_features(
            waveform=waveform,
            sr=config.SAMPLE_RATE
        )

        features = (features - self.physics_mean) / self.physics_std
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        return features.astype(np.float32)

    def __getitem__(self, index: int) -> Dict:
        """返回一个样本字典。"""
        sample = self.samples[index]

        waveform = self._load_waveform(sample["npz_path"])
        target = self._read_param_csv(sample["csv_path"])

        item = {
            "waveform": torch.tensor(waveform, dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
            "audio_name": sample["npz_path"].name,
            "sample_id": sample["sample_id"]
        }

        if self.use_physics_features:
            physics_features = self._compute_physics_features(waveform)
            item["physics_features"] = torch.tensor(
                physics_features,
                dtype=torch.float32
            )

        return item


if __name__ == "__main__":
    dataset = TaskADataset(
        config.TRAIN_DIR,
        normalize_target=True,
        use_physics_features=getattr(config, "USE_PHYSICS_FEATURES", False),
    )

    print(f"数据集样本数量: {len(dataset)}")

    item = dataset[0]
    print("输入文件名:", item["audio_name"])
    print("样本编号:", item["sample_id"])
    print("waveform shape:", item["waveform"].shape)
    print("target shape:", item["target"].shape)
    print("target:", item["target"])
    print("target names:", config.TARGET_NAMES)

    if "physics_features" in item:
        print("physics_features shape:", item["physics_features"].shape)
        print("physics_features:", item["physics_features"])
        print("physics feature names:", PHYSICS_FEATURE_NAMES)

# python -m TaskA_transfer.dataset