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

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# PANNs 代码根目录（用于导入 pytorch.models）
PANNS_ROOT = PROJECT_ROOT / "audioset_tagging_cnn_git"

# 预训练权重目录（用于存放 .pth）
PANNS_PRETRAINED_DIR = PANNS_ROOT / "pretrained"

CHALLENGE_ROOT = PROJECT_ROOT / "DAFx_Challenge_git"

# 数据路径：使用最新的 .npz 文件
DATA_ROOT = PROJECT_ROOT / "data_npz"
TRAIN_DIR = DATA_ROOT / "train_npz"
VAL_DIR = DATA_ROOT / "val_npz"
TEST_DIR = DATA_ROOT / "2026-DATASET-STRIPPED"   # 官方测试集数据路径

# 输出路径
MODEL_RESULT_ROOT = PROJECT_ROOT / "model_result"
CHECKPOINT_DIR = MODEL_RESULT_ROOT / "checkpoints"
LOG_DIR = MODEL_RESULT_ROOT / "logs"
PRED_DIR = MODEL_RESULT_ROOT / "predictions"

# 音频前端参数
SAMPLE_RATE = 32000
WINDOW_SIZE = 1024
HOP_SIZE = 320
MEL_BINS = 64
FMIN = 10
FMAX = 14000

# 训练参数
BATCH_SIZE = 16
NUM_WORKERS = 4
LEARNING_RATE = 1e-4
EPOCHS = 500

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
USE_PRETRAINED = True
FREEZE_BACKBONE = False
MODEL_TYPE = "Wavegram_Cnn14"   # "Wavegram_Logmel_Cnn14" / "ResNet54" / "ResNet38" / "Cnn14"
PRETRAINED_CHECKPOINT_PATH = PANNS_PRETRAINED_DIR / "Wavegram_Cnn14_mAP=0.389.pth"
GPU_ID = 3

# 正则化与实验控制
WEIGHT_DECAY = 1e-4
SEED = 42