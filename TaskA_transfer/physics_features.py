"""
physics_features.py

作用：
从未归一化 IR waveform 中提取物理统计特征，用于后续与 PANNs embedding 融合。

改进：
可以修改这个文件来修改使用的crafted_features

关键可调参数：
- EARLY_END_SEC / MID_END_SEC: 时间能量分段边界
- DECAY_WIN_SEC / DECAY_HOP_SEC: 衰减斜率计算的短时窗口参数
- LOW_BAND_MAX / MID_BAND_MAX: 频带能量划分边界
- ROLLOFF_RATIO: 频谱 rolloff 能量比例
"""

import numpy as np


EPS = 1e-12

# 时间能量分段
EARLY_END_SEC = 0.05
MID_END_SEC = 0.20

# 短时 RMS 包络参数
DECAY_WIN_SEC = 0.02
DECAY_HOP_SEC = 0.01

# 频带划分
LOW_BAND_MAX = 2000.0
MID_BAND_MAX = 8000.0

# spectral rolloff 参数
ROLLOFF_RATIO = 0.85


PHYSICS_FEATURE_NAMES = [
    "log_peak_abs",
    "log_rms",
    "log_energy",

    "early_energy_ratio",
    "mid_energy_ratio",
    "late_energy_ratio",
    "decay_slope",

    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
    "dominant_peak_freq",

    "low_band_energy_ratio",
    "mid_band_energy_ratio",
    "high_band_energy_ratio",
]


def _safe_waveform(waveform: np.ndarray) -> np.ndarray:
    """将输入 waveform 转成一维 float64，并处理 NaN / Inf。"""
    x = np.asarray(waveform, dtype=np.float64).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if x.size == 0:
        x = np.zeros(1, dtype=np.float64)

    return x


def _compute_amplitude_features(x: np.ndarray) -> list:
    """计算幅值尺度类特征。"""
    abs_x = np.abs(x)
    energy = np.sum(x ** 2)
    rms = np.sqrt(np.mean(x ** 2) + EPS)
    peak_abs = np.max(abs_x)

    log_peak_abs = np.log(peak_abs + EPS)
    log_rms = np.log(rms + EPS)
    log_energy = np.log(energy + EPS)

    return [
        log_peak_abs,
        log_rms,
        log_energy,
    ]


def _compute_temporal_features(x: np.ndarray, sr: int) -> list:
    """计算时间能量占比和 log-RMS 衰减斜率。"""
    n = len(x)
    energy = x ** 2
    total_energy = np.sum(energy) + EPS

    early_end = min(n, int(EARLY_END_SEC * sr))
    mid_end = min(n, int(MID_END_SEC * sr))

    early_energy = np.sum(energy[:early_end])
    mid_energy = np.sum(energy[early_end:mid_end])
    late_energy = np.sum(energy[mid_end:])

    early_ratio = early_energy / total_energy
    mid_ratio = mid_energy / total_energy
    late_ratio = late_energy / total_energy

    decay_slope = _compute_decay_slope(x, sr)

    return [
        early_ratio,
        mid_ratio,
        late_ratio,
        decay_slope,
    ]


def _compute_decay_slope(x: np.ndarray, sr: int) -> float:
    """计算短时 RMS 包络在 log 域下的线性衰减斜率。"""
    win = max(1, int(DECAY_WIN_SEC * sr))
    hop = max(1, int(DECAY_HOP_SEC * sr))

    if len(x) < win:
        rms = np.sqrt(np.mean(x ** 2) + EPS)
        return 0.0 if rms <= EPS else 0.0

    rms_values = []
    time_values = []

    for start in range(0, len(x) - win + 1, hop):
        frame = x[start:start + win]
        frame_rms = np.sqrt(np.mean(frame ** 2) + EPS)
        center_time = (start + win / 2) / sr

        rms_values.append(frame_rms)
        time_values.append(center_time)

    rms_values = np.asarray(rms_values, dtype=np.float64)
    time_values = np.asarray(time_values, dtype=np.float64)

    log_rms = np.log(rms_values + EPS)

    valid = np.isfinite(log_rms) & np.isfinite(time_values)
    if np.sum(valid) < 2:
        return 0.0

    slope, _ = np.polyfit(time_values[valid], log_rms[valid], deg=1)
    return float(slope)


def _compute_spectral_features(x: np.ndarray, sr: int) -> list:
    """计算频谱结构类特征。"""
    spectrum = np.fft.rfft(x)
    mag = np.abs(spectrum)
    power = mag ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)

    total_mag = np.sum(mag) + EPS
    total_power = np.sum(power) + EPS

    spectral_centroid = np.sum(freqs * mag) / total_mag
    spectral_bandwidth = np.sqrt(
        np.sum(((freqs - spectral_centroid) ** 2) * mag) / total_mag
    )

    cumulative_power = np.cumsum(power)
    rolloff_threshold = ROLLOFF_RATIO * total_power
    rolloff_idx = np.searchsorted(cumulative_power, rolloff_threshold)
    rolloff_idx = min(rolloff_idx, len(freqs) - 1)
    spectral_rolloff = freqs[rolloff_idx]

    spectral_flatness = np.exp(np.mean(np.log(mag + EPS))) / (np.mean(mag + EPS) + EPS)

    if len(mag) > 1:
        dominant_idx = np.argmax(mag[1:]) + 1
    else:
        dominant_idx = 0
    dominant_peak_freq = freqs[dominant_idx]

    low_mask = freqs < LOW_BAND_MAX
    mid_mask = (freqs >= LOW_BAND_MAX) & (freqs < MID_BAND_MAX)
    high_mask = freqs >= MID_BAND_MAX

    low_band_ratio = np.sum(power[low_mask]) / total_power
    mid_band_ratio = np.sum(power[mid_mask]) / total_power
    high_band_ratio = np.sum(power[high_mask]) / total_power

    return [
        spectral_centroid,
        spectral_bandwidth,
        spectral_rolloff,
        spectral_flatness,
        dominant_peak_freq,
        low_band_ratio,
        mid_band_ratio,
        high_band_ratio,
    ]


def extract_physics_features(waveform: np.ndarray, sr: int) -> np.ndarray:
    """
    从单条 IR waveform 中提取 15 维物理统计特征。

    参数：
    - waveform: 一维 IR 信号
    - sr: 采样率

    返回：
    - features: shape = [15]
    """
    x = _safe_waveform(waveform)

    features = []
    features.extend(_compute_amplitude_features(x))
    features.extend(_compute_temporal_features(x, sr))
    features.extend(_compute_spectral_features(x, sr))

    features = np.asarray(features, dtype=np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    if features.shape[0] != len(PHYSICS_FEATURE_NAMES):
        raise RuntimeError(
            f"物理特征维度错误: got {features.shape[0]}, "
            f"expected {len(PHYSICS_FEATURE_NAMES)}"
        )

    return features


if __name__ == "__main__":
    sr = 32000
    duration = 1.0

    rng = np.random.default_rng(42)
    dummy_ir = rng.normal(0.0, 1e-3, int(sr * duration)).astype(np.float32)
    dummy_ir *= np.exp(-np.linspace(0, 6, len(dummy_ir)))

    features = extract_physics_features(dummy_ir, sr)

    print("physics feature dim:", features.shape)
    for name, value in zip(PHYSICS_FEATURE_NAMES, features):
        print(f"{name}: {value:.6g}")

# test
# python -m TaskA_transfer.physics_features