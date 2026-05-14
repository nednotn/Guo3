"""
label_utils.py

作用：
提供 Task A 6维目标参数的归一化和反归一化工具。

关键可调参数：
- PARAM_RANGES: 6个目标参数的范围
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


def get_min_max_arrays():
    """返回按目标顺序排列的最小值和最大值。"""
    mins = np.array([PARAM_RANGES[k][0] for k in TARGET_ORDER], dtype=np.float32)
    maxs = np.array([PARAM_RANGES[k][1] for k in TARGET_ORDER], dtype=np.float32)
    return mins, maxs


def normalize_numpy(target: np.ndarray) -> np.ndarray:
    """对 numpy 目标做归一化。"""
    mins, maxs = get_min_max_arrays()
    return (target - mins) / (maxs - mins + 1e-12)


def denormalize_numpy(target_norm: np.ndarray) -> np.ndarray:
    """对 numpy 目标做反归一化。"""
    mins, maxs = get_min_max_arrays()
    return target_norm * (maxs - mins) + mins


def normalize_tensor(target: torch.Tensor) -> torch.Tensor:
    """对 torch 张量做归一化。"""
    mins, maxs = get_min_max_arrays()
    mins = torch.tensor(mins, dtype=target.dtype, device=target.device)
    maxs = torch.tensor(maxs, dtype=target.dtype, device=target.device)
    return (target - mins) / (maxs - mins + 1e-12)


def denormalize_tensor(target_norm: torch.Tensor) -> torch.Tensor:
    """对 torch 张量做反归一化。"""
    mins, maxs = get_min_max_arrays()
    mins = torch.tensor(mins, dtype=target_norm.dtype, device=target_norm.device)
    maxs = torch.tensor(maxs, dtype=target_norm.dtype, device=target_norm.device)
    return target_norm * (maxs - mins) + mins