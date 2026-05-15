# 备用损失函数说明：PhysicsIntervalLoss

这个文档记录之前用于四个对比模型的备用区间预测损失函数 `PhysicsIntervalLoss`。

当前正式对比脚本已经改为与你的 `Mamba_Frets_KAN` 一致的 `AdjustLoss`，但短跑测试中 `PhysicsIntervalLoss` 的效果表现更好，因此这里单独保存其设计和参数，方便后续恢复或继续实验。

## 损失函数目标

`PhysicsIntervalLoss` 用于区间预测任务，模型输出为：

```text
[lower, upper]
```

损失函数同时约束：

- 区间中心接近真实值。
- 区间宽度不要过大。
- 真实值尽量落入预测区间。
- 区间中心与基于 G/T/H 的物理估计值保持一致。

## 默认参数

之前使用的默认参数为：

```text
target_picp = 0.95
coverage_weight = 5.0
width_weight = 0.2
center_weight = 1.0
physics_weight = 0.1
softness = 50.0
```

参数含义：

- `target_picp`：目标区间覆盖率，默认 0.95。
- `coverage_weight`：覆盖率惩罚权重，值越大越强调真实值落入区间。
- `width_weight`：区间宽度惩罚权重，值越大越强调区间更窄。
- `center_weight`：区间中心误差权重，值越大越强调中心点接近真实值。
- `physics_weight`：物理约束权重，值越大越强调区间中心接近 G/T/H 计算出的物理估计值。
- `softness`：软覆盖率函数的平滑强度，值越大越接近硬区间判断。

## 损失组成

总损失大致为：

```text
loss = center_weight * center_loss
     + width_weight * width_loss
     + coverage_weight * coverage_loss
     + physics_weight * physics_loss
```

### 1. 区间中心误差

区间中心：

```text
center = (lower + upper) / 2
```

中心误差：

```text
center_loss = mean((center - y_true)^2)
```

作用：让预测区间的中心尽量靠近真实功率值。

### 2. 区间宽度惩罚

区间宽度：

```text
width = upper - lower
```

宽度损失：

```text
width_loss = mean(width)
```

作用：避免模型为了提高覆盖率而输出过宽区间。

### 3. 覆盖率惩罚

使用 sigmoid 构造软覆盖率：

```text
soft_inside = sigmoid(softness * (y_true - lower))
            * sigmoid(softness * (upper - y_true))
```

如果平均覆盖率低于目标覆盖率，则惩罚：

```text
coverage_shortfall = max(0, target_picp - mean(soft_inside))
```

同时对落在区间外的距离增加惩罚：

```text
outside_distance = max(0, lower - y_true) + max(0, y_true - upper)
```

覆盖率损失：

```text
coverage_loss = coverage_shortfall^2 + mean(outside_distance)
```

作用：提高 PICP，使真实值更多落入预测区间。

### 4. G/T/H 物理引导项

使用当前任务里的物理近似：

```text
phy = G * (1 - alpha_T * (T - 25)) * (1 - beta_H * abs(H - 50))
```

其中：

```text
alpha_T = 0.004
beta_H = 0.002
```

将 `phy` 按目标值的 `MinMaxScaler` 范围归一化后，与区间中心比较：

```text
physics_loss = mean(abs(center - phy_norm))
```

作用：让区间中心不要偏离由辐照度、温度、湿度估计出的物理功率趋势。

## 之前代码实现

之前在 `run_timefrequency_baselines.py` 中的实现大致如下：

```python
class PhysicsIntervalLoss(nn.Module):
    def __init__(self, target_picp=0.95, coverage_weight=5.0, width_weight=0.2,
                 center_weight=1.0, physics_weight=0.1, softness=50.0):
        super().__init__()
        self.target_picp = target_picp
        self.coverage_weight = coverage_weight
        self.width_weight = width_weight
        self.center_weight = center_weight
        self.physics_weight = physics_weight
        self.softness = softness
        self.alpha_t = 0.004
        self.beta_h = 0.002

    def forward(self, pred, y, gth, scaler_y):
        pred = normalize_interval(pred)
        lower = pred[:, 0]
        upper = pred[:, 1]
        y_flat = y.squeeze(-1)
        width = torch.clamp(upper - lower, min=1e-6)
        center = (lower + upper) / 2

        soft_inside = torch.sigmoid(self.softness * (y_flat - lower)) * torch.sigmoid(self.softness * (upper - y_flat))
        coverage_shortfall = torch.relu(torch.tensor(self.target_picp, device=pred.device) - soft_inside.mean())
        outside_distance = torch.relu(lower - y_flat) + torch.relu(y_flat - upper)

        center_loss = torch.mean((center - y_flat) ** 2)
        width_loss = torch.mean(width)
        coverage_loss = coverage_shortfall ** 2 + outside_distance.mean()

        data_min = float(scaler_y.data_min_[0])
        data_max = float(scaler_y.data_max_[0])
        denom = max(data_max - data_min, 1e-8)

        g = gth[:, 0].float()
        t = gth[:, 1].float()
        h = gth[:, 2].float()
        phy_raw = g * (1 - self.alpha_t * (t - 25)) * (1 - self.beta_h * torch.abs(h - 50))
        phy_norm = torch.clamp((phy_raw - data_min) / denom, 0.0, 1.0)
        physics_loss = torch.mean(torch.abs(center - phy_norm))

        return (
            self.center_weight * center_loss
            + self.width_weight * width_loss
            + self.coverage_weight * coverage_loss
            + self.physics_weight * physics_loss
        )
```

## 后续如何恢复使用

如果后续要重新启用这个损失函数，可以在 `comparison/run_timefrequency_baselines.py` 中：

1. 保留当前 `AdjustLoss`，新增 `PhysicsIntervalLoss` 类。
2. 增加命令行参数，例如：

```text
--loss-type adjust
--loss-type physics
```

3. 在 `train_one_model` 中根据参数选择损失函数：

```python
if args.loss_type == "physics":
    criterion = PhysicsIntervalLoss(
        target_picp=args.target_picp,
        coverage_weight=args.coverage_weight,
        width_weight=args.width_weight,
        center_weight=args.center_weight,
        physics_weight=args.physics_weight,
    )
else:
    criterion = AdjustLoss(
        k1=args.k1,
        k2=args.k2,
        lamda1=args.lamda1,
        u=args.u,
        a=args.a,
        M=args.M,
        lamda_phy=args.lamda_phy,
    )
```

## 建议实验方向

后续可以重点调这几个参数：

- 增大 `coverage_weight`：提高 PICP，但可能让区间变宽。
- 增大 `width_weight`：压窄区间，但可能降低 PICP。
- 增大 `center_weight`：让区间中心更贴近真实值。
- 增大 `physics_weight`：更强调物理引导，但如果物理估计不准，可能拉偏预测。
- 调整 `softness`：控制软覆盖率是否更接近硬判断。
