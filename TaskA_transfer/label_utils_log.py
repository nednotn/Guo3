"""
label_utils_log.py

作用：
提供 Task A 6维目标参数的归一化和反归一化工具。
前3个参数使用 log + min-max，后3个参数使用 raw + min-max。

关键可调参数：
- PARAM_RANGES: 6个目标参数的原始范围
- LOG_TARGET_NAMES: 需要做对数变换的参数
"""

import numpy as np
import torch


PARAM_RANGES = {
    "mu": [2.43, 106.15],
    "D_mu": [0.2805254619, 201.1888431642],
    "T0_mu": [9.4206311823e-05, 411.5226337449],
    "Ly": [1.1, 4.0],
    "op_x": [0.51, 1.0],
    "op_y": [0.51, 1.0],
}

TARGET_ORDER = [
    "mu",
    "D_mu",
    "T0_mu",
    "Ly",
    "op_x",
    "op_y"
]

LOG_TARGET_NAMES = {"mu", "D_mu", "T0_mu"}


def _transform_value(name: str, value: float) -> float:
    """将单个原始参数映射到训练空间。"""
    if name in LOG_TARGET_NAMES:
        return np.log(value)
    return value


def _inverse_transform_value(name: str, value: float) -> float:
    """将单个训练空间参数映射回原始空间。"""
    if name in LOG_TARGET_NAMES:
        return np.exp(value)
    return value


def get_transformed_min_max_arrays():
    """返回按目标顺序排列的训练空间最小值和最大值。"""
    mins = []
    maxs = []

    for name in TARGET_ORDER:
        low, high = PARAM_RANGES[name]
        mins.append(_transform_value(name, low))
        maxs.append(_transform_value(name, high))

    mins = np.array(mins, dtype=np.float64)
    maxs = np.array(maxs, dtype=np.float64)
    return mins, maxs


def transform_numpy(target: np.ndarray) -> np.ndarray:
    """将原始目标向量映射到训练空间。"""
    out = target.astype(np.float64).copy()
    for i, name in enumerate(TARGET_ORDER):
        out[i] = _transform_value(name, out[i])
    return out


def inverse_transform_numpy(target_transformed: np.ndarray) -> np.ndarray:
    """将训练空间目标向量映射回原始空间。"""
    out = target_transformed.astype(np.float64).copy()
    for i, name in enumerate(TARGET_ORDER):
        out[i] = _inverse_transform_value(name, out[i])
    return out


def normalize_numpy(target: np.ndarray) -> np.ndarray:
    """对原始目标向量做归一化。"""
    target_transformed = transform_numpy(target)
    mins, maxs = get_transformed_min_max_arrays()
    return ((target_transformed - mins) / (maxs - mins + 1e-12)).astype(np.float32)


def denormalize_numpy(target_norm: np.ndarray) -> np.ndarray:
    """对归一化目标向量做反归一化，输出原始物理量。"""
    mins, maxs = get_transformed_min_max_arrays()
    target_transformed = target_norm.astype(np.float64) * (maxs - mins) + mins
    return inverse_transform_numpy(target_transformed).astype(np.float64)


def normalize_tensor(target: torch.Tensor) -> torch.Tensor:
    """对 torch 张量做归一化。"""
    target_np = target.detach().cpu().numpy()
    target_norm_np = np.stack([normalize_numpy(x) for x in target_np], axis=0)
    return torch.tensor(target_norm_np, dtype=target.dtype, device=target.device)


def denormalize_tensor(target_norm: torch.Tensor) -> torch.Tensor:
    """对 torch 张量做反归一化，输出原始物理量。"""
    target_norm_np = target_norm.detach().cpu().numpy()
    target_np = np.stack([denormalize_numpy(x) for x in target_norm_np], axis=0)
    return torch.tensor(target_np, dtype=target_norm.dtype, device=target_norm.device)