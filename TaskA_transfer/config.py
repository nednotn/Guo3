"""
config.py

作用：
统一管理项目路径、音频前端参数、训练超参数和 Task A 输出维度。

关键可调参数：
- SAMPLE_RATE: 输入模型的采样率
- WINDOW_SIZE / HOP_SIZE / MEL_BINS / FMIN / FMAX: PANNs前端参数
- BATCH_SIZE / LEARNING_RATE / EPOCHS: 训练参数
- USE_PRETRAINED: 是否加载预训练权重
- PRETRAINED_CHECKPOINT_PATH: 预训练权重路径
- FREEZE_BACKBONE: 是否冻结主干
"""

from pathlib import Path


# ==========================================
#               路径参数配置
# ==========================================
# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# PANNs 代码根目录（用于导入 pytorch.models）
PANNS_ROOT = PROJECT_ROOT / "audioset_tagging_cnn_git"

# 预训练权重目录（用于存放 .pth）
PANNS_PRETRAINED_DIR = PANNS_ROOT / "pretrained"

CHALLENGE_ROOT = PROJECT_ROOT / "DAFx_Challenge_git"

# 数据路径--使用最新的.npz文件
DATA_ROOT = PROJECT_ROOT / "data_npz"
TRAIN_DIR = DATA_ROOT / "train_npz"
VAL_DIR = DATA_ROOT / "val_npz"
TEST_DIR = DATA_ROOT / "2026-DATASET-STRIPPED"                              # 官方的测试集数据路径

# 输出路径
MODEL_RESULT_ROOT = PROJECT_ROOT / "model_result"# "val_data2"              # ===================== 修改eval_val.py的输出路径 
CHECKPOINT_DIR = MODEL_RESULT_ROOT / "checkpoints"
LOG_DIR = MODEL_RESULT_ROOT / "logs"
PRED_DIR = MODEL_RESULT_ROOT / "predictions"


# ==========================================
#               物理特征融合参数
# ==========================================
USE_PHYSICS_FEATURES = True                                                 # 是否启用 physics feature 融合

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

PHYSICS_FEATURE_DIM = len(PHYSICS_FEATURE_NAMES)

PHYSICS_FEATURE_STATS_PATH = MODEL_RESULT_ROOT / "physics_feature_stats.npz"

# ==========================================
#               模型参数配置
# ==========================================
# 音频前端参数
SAMPLE_RATE = 32000
WINDOW_SIZE = 1024
HOP_SIZE = 320
MEL_BINS = 64
FMIN = 0                       # ==========================
FMAX = 14000                    # ==========================

# 训练参数
BATCH_SIZE = 16
NUM_WORKERS = 4
LEARNING_RATE = 1e-3           #======================== &&&&&
EPOCHS = 700                   # =======================

# Task A 参数
NUM_TARGETS = 6
TARGET_NAMES = [
    "mu",
    "D_mu",
    "T0_mu",
    "Ly",
    "op_x",
    "op_y"
]

# 迁移学习参数
USE_PRETRAINED = True           #========================
FREEZE_BACKBONE = False         #========================
MODEL_TYPE = "Wavegram_Cnn14" #"ResNet38" #"Wavegram_Logmel_Cnn14" #"ResNet54"
PRETRAINED_CHECKPOINT_PATH = PANNS_PRETRAINED_DIR / "Wavegram_Cnn14_mAP=0.389.pth" #==========
GPU_ID = 2                      #======================== 选择使用哪个GPU

# 防止过拟合
WEIGHT_DECAY = 1e-4
SEED = 88

# ==========================================
#               早停参数配置
# ==========================================
LR_SCHEDULER_PATIENCE = 1000            # 调整步数
LR_SCHEDULER_FACTOR = 0.5               # 调整因子
MIN_LR = 1e-6                           # 最低数值

EARLY_STOP_PATIENCE = 1000              # 早停步数
EARLY_STOP_MIN_DELTA = 0.0              # 不早停的最小改善量


# 5.6 14:45 使用ai建议的15个物理参数和embedding features直接fusion输入MLP，训练1000轮，最优验证NMSE为0.00362093，model1
# 5.7 00:51 按照相同的设置，只是将SEED从50改为42，训练1000轮，最优验证NMSE为0.015223，model2
# 5.7 10:30 继续位置相同设置，将SEED从42改成40，训练1000轮，最优验证NMSE为0.015568，model3   但是学习速度过慢，其实梯度一直在下降
# 5.8 11:31 将学习率从1e-4改成1e-3，训练700轮，最优验证NMSE为0.018420左右，model4