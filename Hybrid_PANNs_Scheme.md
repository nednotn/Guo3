目标结构如下：

```text
未归一化 .npz IR
    ├── Wavegram_Cnn14 backbone → 2048维 embedding
    └── 物理统计特征提取 → F维 physics_features
                         ↓
              concat([embedding, physics_features])
                         ↓
                  MLP regression head
                         ↓
        [mu, D_mu, T0_mu, Ly, op_x, op_y]
```

---

# 一、总体方案

## 方案名称

```text
PANNs + Physics-Informed Feature Fusion
```

核心思想是：

* PANNs backbone 继续负责自动学习复杂时频表征；
* 额外从 IR 中提取少量有物理含义的统计特征；
* 把两类特征拼接后再进行 6 维参数回归。

这不是用物理模型做后处理优化，而是把物理信息直接注入模型输入到回归头之间。

---

# 二、第一版建议提取的物理特征

第一版不要太复杂，建议先用 **14 维左右**，分成三类。

## 1. 幅值尺度类特征

这类主要帮助 `mu`，因为新版 Task A 中：

```text
mu = rho * h
```

和绝对幅值尺度高度相关。

建议提取：

```text
log_peak_abs
log_rms
log_energy
```

含义：

* `log_peak_abs`：IR 最大绝对幅值的对数；
* `log_rms`：IR 均方根幅值的对数；
* `log_energy`：IR 总能量的对数。

这三项不能从 peak-normalized `.wav` 中可靠获得，但可以从未归一化 `.npz` 中获得。

---

## 2. 时间衰减类特征

这类主要描述 IR 的能量衰减形态。

建议提取：

```text
early_energy_ratio
mid_energy_ratio
late_energy_ratio
decay_slope
```

含义：

* `early_energy_ratio`：前段能量占比；
* `mid_energy_ratio`：中段能量占比；
* `late_energy_ratio`：后段能量占比；
* `decay_slope`：短时 RMS 包络在 log 域下的线性衰减斜率。

虽然你当前的参数中阻尼参数是固定的，但不同板参数会改变模态分布和整体响应形态，因此这些特征仍然有辅助意义。

---

## 3. 频谱结构类特征

这类主要帮助：

```text
D_mu, T0_mu, Ly
```

因为这三个参数直接影响模态频率分布。

建议提取：

```text
spectral_centroid
spectral_bandwidth
spectral_rolloff
spectral_flatness
dominant_peak_freq
low_band_energy_ratio
mid_band_energy_ratio
high_band_energy_ratio
```

含义：

* `spectral_centroid`：频谱质心；
* `spectral_bandwidth`：频谱带宽；
* `spectral_rolloff`：频谱能量滚降点；
* `spectral_flatness`：频谱平坦度；
* `dominant_peak_freq`：最大谱峰所在频率；
* `low/mid/high_band_energy_ratio`：低、中、高频能量占比。

---

# 三、第一版特征总表

建议第一版先用这 15 维：

```python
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
```

这 15 维足够作为第一版，不建议一开始上几十维甚至几百维。

---

# 四、需要新增和修改的文件

建议新增/修改这些文件：

```text
TaskA_transfer/
├── physics_features.py        # 新增：从 waveform 提取物理统计特征
├── compute_feature_stats.py   # 新增：计算训练集 physics feature 的 mean/std
├── dataset.py                 # 修改：返回 physics_features
├── model.py                   # 修改或新增模型类：embedding + physics_features 融合
├── train.py                   # 修改：把 physics_features 送入模型
├── eval_val.py                # 修改：评估时也传入 physics_features
└── config.py                  # 修改：增加物理特征相关配置
```

---

# 五、`config.py` 中建议新增的配置

你可以在 `config.py` 里加入：

```python
# 物理特征融合参数
USE_PHYSICS_FEATURES = True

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

# 物理特征标准化参数保存路径
PHYSICS_FEATURE_STATS_PATH = MODEL_RESULT_ROOT / "physics_feature_stats.npz"
```

这里要注意：

**物理特征需要标准化，但 waveform 不能做逐样本 peak normalization。**

也就是说：

```text
可以做：
physics_feature = (physics_feature - train_mean) / train_std

不能做：
waveform = waveform / max(abs(waveform))
```

---

# 六、物理特征的标准化方式

这一点很重要。

你不能直接把原始物理特征拼到 embedding 后面，因为不同特征尺度差异很大。例如：

* `dominant_peak_freq` 可能是几千 Hz；
* `energy_ratio` 在 0 到 1；
* `decay_slope` 可能是负数；
* `log_energy` 可能跨越很大范围。

所以必须使用训练集统计量做标准化：

```text
feature_norm = (feature - mean_train) / std_train
```

并且：

* `mean_train` 和 `std_train` 只能用训练集计算；
* 验证集和测试集必须复用训练集统计量；
* 不能用验证集一起计算均值方差，否则会有数据泄漏。

---

# 七、模型结构修改方式

你现在的原始结构大概是：

```text
Wavegram_Cnn14 embedding: [B, 2048]
        ↓
regressor
        ↓
[B, 6]
```

改成：

```text
Wavegram_Cnn14 embedding: [B, 2048]
physics_features:        [B, 15]
        ↓
concat:                  [B, 2063]
        ↓
regressor
        ↓
[B, 6]
```

对应回归头可以先这样设计：

```python
self.regressor = nn.Sequential(
    nn.Linear(embedding_dim + physics_feature_dim, 512),
    nn.ReLU(),
    nn.Dropout(p=0.2),

    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(p=0.2),

    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(p=0.2),

    nn.Linear(128, config.NUM_TARGETS)
)
```

第一版不建议再加太深。

---

# 八、训练流程如何变化

当前训练中你应该是：

```python
waveform = batch["waveform"].to(device)
target = batch["target"].to(device)

pred = model(waveform)
loss = criterion(pred, target)
```

改成：

```python
waveform = batch["waveform"].to(device)
physics_features = batch["physics_features"].to(device)
target = batch["target"].to(device)

pred = model(waveform, physics_features)
loss = criterion(pred, target)
```

`criterion` 可以继续用：

```python
nn.MSELoss()
```

因为你的 target 已经是 `label_utils_log` 归一化后的训练空间。

---

# 九、建议实验顺序

不要直接只跑融合模型。你应该做消融实验。

## 实验 A：当前 baseline

```text
Wavegram_Cnn14 + label_utils_log + 1head
```

这是你现在效果还可以的版本。

## 实验 B：只加幅值 + 时间特征

```text
Wavegram_Cnn14 + amplitude/temporal physics features
```

特征包括：

```text
log_peak_abs
log_rms
log_energy
early_energy_ratio
mid_energy_ratio
late_energy_ratio
decay_slope
```

重点看：

```text
mu 是否改善
```

## 实验 C：加完整 15 维物理特征

```text
Wavegram_Cnn14 + amplitude/temporal/spectral physics features
```

重点看：

```text
mu
D_mu
T0_mu
Ly
```

是否同时改善。

## 实验 D：只用 physics features，不用 PANNs embedding

这个可以作为辅助对照：

```text
physics_features → MLP → 6 params
```

如果这个模型也有一定效果，说明这些物理特征确实携带任务信息。

---

# 十、预期改善方向

这个方案最可能改善的是：

## 1. `mu`

因为你显式加入了：

```text
log_peak_abs
log_rms
log_energy
```

这些和绝对幅值尺度有关。

## 2. `D_mu / T0_mu / Ly`

因为你加入了：

```text
spectral_centroid
spectral_bandwidth
spectral_rolloff
dominant_peak_freq
band energy ratio
```

这些和模态频率分布有关。

## 3. `op_x / op_y`

改善可能不会特别稳定，因为输出点位置主要影响不同模态的相对权重，简单全局统计特征未必足够精细。

如果后续要进一步针对 `op_x / op_y`，可以再增加：

```text
top-k spectral peak relative amplitudes
peak amplitude distribution statistics
```

但第一版先不加。

---

# 十一、关键注意事项

## 1. 不要对 waveform 做逐样本归一化

否则 `mu` 相关信息会被破坏。

## 2. 物理特征必须来自 `.npz` 中的未归一化 IR

不能从官方 `.wav` 提取这些幅值相关特征。

## 3. 特征标准化只能用训练集统计量

不要用验证集参与计算 mean/std。

## 4. 不要一开始加入太多特征

第一版 15 维即可。
特征太多会增加过拟合和解释困难。

## 5. 保持其他实验条件不变

为了判断这个方案是否有效，第一轮应该保持：

```text
同一个 train/val split
同一个 Wavegram_Cnn14
同一个 label_utils_log
同一个学习率调度和早停
同一个 batch size
同一个 seed
```

只改变：

```text
是否加入 physics_features
```

---

# 十二、推荐落地步骤

## 第一步

新增：

```text
physics_features.py
```

实现从 waveform 提取 15 维特征。

## 第二步

新增：

```text
compute_feature_stats.py
```

遍历训练集，计算 physics features 的 mean/std，并保存到：

```text
model_result/physics_feature_stats.npz
```

## 第三步

修改 `dataset.py`：

返回：

```python
{
    "waveform": ...,
    "physics_features": ...,
    "target": ...,
    "audio_name": ...,
    "sample_id": ...
}
```

## 第四步

修改 `model.py`：

新增一个模型类，例如：

```python
PANNsTaskAModelWithPhysics
```

它的 `forward()` 接收：

```python
forward(self, waveform, physics_features)
```

## 第五步

修改 `train.py` 和 `eval_val.py`：

把 `physics_features` 一起送入模型。

## 第六步

跑一轮完整训练，对比：

```text
PANNs only
PANNs + physics features
```

重点看：

```text
overall_nmse
mu_nmse
D_mu_nmse
T0_mu_nmse
Ly_nmse
```

---

# 十三、我建议你当前采用的第一版配置

```text
backbone: Wavegram_Cnn14
target preprocessing: label_utils_log
physics features: 15维
feature normalization: train mean/std
loss: MSELoss
scheduler: ReduceLROnPlateau
early stopping: 保持当前设置
```

这个方案最小改动、物理解释清楚，也最适合验证“物理统计特征是否能突破纯黑盒模型的瓶颈”。

下一步建议先实现 `physics_features.py` 和 `compute_feature_stats.py`。
