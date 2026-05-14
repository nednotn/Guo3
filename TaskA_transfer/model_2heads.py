"""
model.py

作用：
统一管理 PANNs backbone 到 Task A 回归模型的构建。
通过 config.MODEL_TYPE 选择不同 backbone，并统一输出 6 维参数。

关键可调参数：
- MODEL_TYPE: 当前使用的 backbone 类型
- PRETRAINED_CHECKPOINT_PATH: 预训练权重路径
- FREEZE_BACKBONE: 是否冻结主干
"""

import sys
import torch
import torch.nn as nn

from TaskA_transfer import config


PANNS_ROOT = str(config.PANNS_ROOT)
PANNS_PYTORCH_ROOT = str(config.PANNS_ROOT / "pytorch")

if PANNS_ROOT not in sys.path:
    sys.path.append(PANNS_ROOT)

if PANNS_PYTORCH_ROOT not in sys.path:
    sys.path.append(PANNS_PYTORCH_ROOT)

from pytorch.models import ResNet38, ResNet54, Wavegram_Logmel_Cnn14, Wavegram_Cnn14, Cnn14


MODEL_REGISTRY = {
    "ResNet38": {
        "backbone_class": ResNet38,
        "embedding_dim": 2048,
    },
    "ResNet54": {
        "backbone_class": ResNet54,
        "embedding_dim": 2048,
    },
    "Wavegram_Logmel_Cnn14": {
        "backbone_class": Wavegram_Logmel_Cnn14,
        "embedding_dim": 2048,
    },
    "Wavegram_Cnn14": {
        "backbone_class": Wavegram_Cnn14,
        "embedding_dim": 2048,
    },
    "Cnn14": {
        "backbone_class": Cnn14,
        "embedding_dim": 2048,
    },
}


class PANNsTaskAModel(nn.Module):
    """统一的 Task A 单头回归模型封装。"""

    def __init__(
        self,
        model_type: str,
        sample_rate=config.SAMPLE_RATE,
        window_size=config.WINDOW_SIZE,
        hop_size=config.HOP_SIZE,
        mel_bins=config.MEL_BINS,
        fmin=config.FMIN,
        fmax=config.FMAX,
        classes_num=527,
        freeze_backbone=False,
    ):
        super().__init__()

        if model_type not in MODEL_REGISTRY:
            raise ValueError(f"不支持的 MODEL_TYPE: {model_type}")

        self.model_type = model_type
        backbone_class = MODEL_REGISTRY[model_type]["backbone_class"]
        embedding_dim = MODEL_REGISTRY[model_type]["embedding_dim"]

        self.backbone = backbone_class(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num
        )

        # 单头回归输出 6 维：
        # [mu, D_mu, T0_mu, Ly, op_x, op_y]
        self.regressor = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(32, config.NUM_TARGETS)
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def load_pretrained(self, pretrained_checkpoint_path: str):
        """加载对应 backbone 的预训练权重。"""
        checkpoint = torch.load(
            pretrained_checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        missing_keys, unexpected_keys = self.backbone.load_state_dict(
            state_dict,
            strict=False
        )

        print(f"已加载预训练权重: {pretrained_checkpoint_path}")
        print(f"当前 backbone: {self.model_type}")
        print(f"missing_keys: {len(missing_keys)}")
        print(f"unexpected_keys: {len(unexpected_keys)}")

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """输入 [B, T]，输出 [B, 6]。"""
        output_dict = self.backbone(waveform)

        if "embedding" not in output_dict:
            raise RuntimeError(f"{self.model_type} 输出中未找到 embedding。")

        embedding = output_dict["embedding"]
        prediction = self.regressor(embedding)
        return prediction


def build_taskA_model():
    """根据 config 构建统一的 Task A 单头模型。"""
    model = PANNsTaskAModel(
        model_type=config.MODEL_TYPE,
        freeze_backbone=config.FREEZE_BACKBONE,
    )
    return model


if __name__ == "__main__":
    model = build_taskA_model()

    if config.USE_PRETRAINED:
        model.load_pretrained(str(config.PRETRAINED_CHECKPOINT_PATH))

    dummy_waveform = torch.randn(2, config.SAMPLE_RATE)
    output = model(dummy_waveform)

    print("当前 MODEL_TYPE:", config.MODEL_TYPE)
    print("TARGET_NAMES:", config.TARGET_NAMES)
    print("输入 shape:", dummy_waveform.shape)
    print("输出 shape:", output.shape)

# python -m TaskA_transfer.model