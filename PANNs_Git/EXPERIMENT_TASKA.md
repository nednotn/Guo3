# DAFx Task A 实验记录（PANNs / Cnn14 微调）

## 1. 任务与目标

- **比赛**：1st DAFx Parameter Estimation Challenge — **Task A**
- **输入**：板振动模型的冲激响应（IR，`.wav`，挑战中采样率 **44100 Hz**；训练时脚本内 `librosa` 重采样为 **`sample_rate=32000`** 与 Cnn14 一致）
- **输出**：6 个派生物理量（与官方 Task A 定义一致）  
  \(S(P)=\{\mu,\;D/\mu,\;T_0/\mu,\;L_y,\;x_o,\;y_o\}\)  
  脚本中列名为：`mu`, `D_over_mu`, `T0_over_mu`, `Ly`, `xo`, `yo`
- **说明**：无法从 6 个数唯一反推原始 \(\rho,h,E,T_0\) 等全部原始参数；评测按 6 维派生量进行。

---

## 2. 方法概要

| 组件 | 说明 |
|------|------|
| Backbone | AudioSet 预训练 **Cnn14**（`Cnn14_mAP=0.431.pth`） |
| 回归头 | `Linear(2048 → 6)` |
| 标签 | 由 `random_IR_params_*.csv` 计算 6 维真值，再按 `_default_param_norm()` 做 **min-max 归一化** |
| 损失 | `MSELoss`（在 **归一化后的 6 维** 上；日志中的 `train_mse` / `val_mse` 即该空间下的 MSE） |
| 微调范围 | 默认 **全参数更新**（不加 `--freeze_base` 时 backbone + 头一起训练） |

---

## 3. 数据

- **生成**：`code_zy/1st-DAFx-Challenge-main` 下执行  
  `python -m ModalPlate.DatasetGen --number 10000 --duration 1.0 --out_root "/home/dafx26/PANNs1/data_zy"`
- **目录**：`/home/dafx26/PANNs1/data_zy/random-IR-10000-1.0s/`
- **内容**：每条样本  
  `random_IR_XXXX.wav` + `random_IR_params_XXXX.csv`（+ modes csv 等）
- **规模**：**10000** 条；训练时按 `seed=42`、`val_ratio=0.1` 划分：**训练 9000 / 验证 1000**（划分列表见下述 `split_seed42_val0.1`）

---

## 4. 代码与脚本

| 路径 | 作用 |
|------|------|
| `code_zy/1st-DAFx-Challenge-main/TaskA/panns_taskA_predict.py` | **train** / **infer**；日志写入 `log_zy`；checkpoint 带 `run_时间戳` 子目录；支持 `--resume_ckpt` |
| `code_zy/1st-DAFx-Challenge-main/ModalPlate/DatasetGen.py` | 支持 `--out_root` 指定生成目录（如 `data_zy`） |
| `code_zy/audioset_tagging_cnn-master/pytorch/` | 提供 `Cnn14` 定义（`models.py`） |

**预训练权重**：`/home/dafx26/PANNs1/pretrained_model/Cnn14_mAP=0.431.pth`

---

## 5. 当前主实验：50 epoch / batch 32（已完成）

- **启动方式**：`nohup` 后台（汇总日志见下）
- **超参数**：
  - `epochs=50`, `batch_size=32`, `num_workers=4`
  - `learning_rate=1e-4`（默认）
  - `val_ratio=0.1`, `seed=42`
  - `--cuda`

### 5.2 结果摘要（来自日志）

- **最终 `best_metric`（验证集归一化 MSE）**：**0.043554**
- **训练趋势**：前约 0–23 epoch 下降明显；约 23 epoch 后验证集在 **~0.0436** 附近波动，存在一定 **过拟合/平台期** 迹象（`train_mse` 仍缓慢下降而 `val_mse` 改善有限）。
- **备注**：`best.pth` 对应验证集最优一轮（本日志中最后一次刷新 best 在 **Epoch 047** 附近，以磁盘上 `best.pth` 内 `epoch` 字段为准）。

### 5.3 对照实验：固定 backbone（仅训练回归头）

与 **5** 节超参数相同（50 epoch、batch 32、`seed=42`、`val_ratio=0.1`、`num_workers=4`、`--cuda`），增加 **`--freeze_base`**：**Cnn14 权重冻结**，只更新 `Linear(2048,6)`。

**结果（验证集归一化 MSE）**：
- **最终 `best_metric`**：**0.043603**
- **best 出现位置**：`Epoch 048`（之后未再刷新）

**与全量微调对比**（同数据、同 split_seed42_val0.1）：
- 全量微调最佳：**0.043554**（`Epoch 047`）
- 冻结 backbone 最佳：**0.043603**（`Epoch 048`）
- 差异：冻结版本略差 **~4.9e-05**（在该验证划分上）

---

## 6. 常用命令（`conda activate torchgpu`）

**训练（新 run，自动生成 `run_时间戳`）**：

```bash
cd /home/dafx26/PANNs1/code_zy/1st-DAFx-Challenge-main
python TaskA/panns_taskA_predict.py train \
  --dataset_dir /home/dafx26/PANNs1/data_zy/random-IR-10000-1.0s \
  --pretrained_base_pth /home/dafx26/PANNs1/pretrained_model/Cnn14_mAP=0.431.pth \
  --ckpt_root /home/dafx26/PANNs1/model_zy \
  --log_dir /home/dafx26/PANNs1/log_zy \
  --epochs 50 --batch_size 32 --num_workers 4 --cuda
```

**固定 backbone（仅训头，其余同上）**：

```bash
python TaskA/panns_taskA_predict.py train \
  --dataset_dir /home/dafx26/PANNs1/data_zy/random-IR-10000-1.0s \
  --pretrained_base_pth /home/dafx26/PANNs1/pretrained_model/Cnn14_mAP=0.431.pth \
  --ckpt_root /home/dafx26/PANNs1/model_zy \
  --log_dir /home/dafx26/PANNs1/log_zy \
  --epochs 50 --batch_size 32 --num_workers 4 --cuda \
  --freeze_base
```

**断点续训**（示例：从某 `epoch_XXX.pth` 继续，总 epoch 仍为 50 则只跑剩余轮次）：

```bash
python TaskA/panns_taskA_predict.py train \
  --dataset_dir /home/dafx26/PANNs1/data_zy/random-IR-10000-1.0s \
  --resume_ckpt /path/to/epoch_023.pth \
  --ckpt_root /home/dafx26/PANNs1/model_zy \
  --log_dir /home/dafx26/PANNs1/log_zy \
  --epochs 50 --batch_size 32 --cuda
```

**推理（目标文件夹仅 wav）**：

```bash
python TaskA/panns_taskA_predict.py infer \
  --target_dir /path/to/TargetWavs \
  --output_dir /path/to/out_csv \
  --regressor_ckpt /home/dafx26/PANNs1/model_zy/checkpoints_taskA_panns/sr=32000/run_20260402_103844/best.pth \
  --cuda
```

---

## 7. 后续可改进方向（可选）

- 数据：增至 2–5 万条或加强噪声/时长分布，缓解平台期与 sim-to-real 差距。
- 训练：早停、学习率调度、更强正则；全量微调与 `--freeze_base` 对照见 **§5.3**。
- 评测：在固定 test 划分上报告 **反归一化后的参数误差**（NMSE），与 `TaskA/eval.py` 思路对齐（需自行把真值 CSV 转为 6 维派生量）。

---

*文档生成对应仓库路径：`/home/dafx26/PANNs1/`。若移动工程，请替换文中绝对路径。*
