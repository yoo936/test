# nnU-Net Temporal Classification

基于时序 CT 图像的疾病分类框架（如鼻炎预测）。

## 项目结构

```
nnunetv2_temporal_classification/
├── configs/
│   └── default_config.py      # 默认配置
├── dataset/
│   ├── temporal_dataset.py    # 时序数据集
│   └── transforms.py          # 数据增强
├── networks/
│   ├── encoder.py             # 3D CNN 编码器
│   ├── temporal_modules.py    # 时序模块 (LSTM/GRU/Transformer)
│   └── model.py               # 完整模型
├── training/
│   ├── trainer.py             # 训练器
│   ├── losses.py              # 损失函数
│   └── metrics.py             # 评估指标
├── inference/
│   └── predictor.py           # 推理预测器
├── run_training.py            # 训练入口
└── run_inference.py           # 推理入口
```

## 数据准备

### 数据格式

将数据组织为以下格式：

```
Dataset_Rhinitis/
├── imagesTr/
│   ├── patient001_0000.nii.gz    # 患者1，第一次CT
│   ├── patient001_0001.nii.gz    # 患者1，第二次CT
│   ├── patient002_0000.nii.gz    # 患者2，第一次CT
│   ├── patient002_0001.nii.gz    # 患者2，第二次CT
│   └── ...
└── dataset.json
```

### dataset.json 格式

```json
{
    "channel_names": {
        "0": "CT_timepoint1",
        "1": "CT_timepoint2"
    },
    "labels": {
        "0": "no_rhinitis",
        "1": "rhinitis"
    },
    "numTraining": 500,
    "file_ending": ".nii.gz",
    "classification_labels": {
        "patient001": 1,
        "patient002": 0,
        "patient003": 1
    }
}
```

### 创建 dataset.json

```python
from nnunetv2_temporal_classification.dataset import create_dataset_json

# 准备标签字典
labels = {
    "patient001": 1,  # 患有鼻炎
    "patient002": 0,  # 未患鼻炎
    # ...
}

create_dataset_json(
    dataset_path="/path/to/Dataset_Rhinitis",
    classification_labels=labels,
)
```

## 训练

### 基本用法

```bash
python -m nnunetv2_temporal_classification.run_training \
    -d /path/to/Dataset_Rhinitis \
    -f 0 \
    --epochs 300 \
    --batch_size 2 \
    --temporal transformer \
    --encoder ResidualEncoder \
    -o ./outputs \
    --experiment_name rhinitis_prediction
```

### 参数说明

| 参数 | 说明 | 默认值 |
|-----|------|-------|
| `-d` | 数据集路径 | 必需 |
| `-f` | 训练的 fold | 0 |
| `-e/--epochs` | 训练轮数 | 300 |
| `-b/--batch_size` | 批大小 | 2 |
| `--encoder` | 编码器类型 | ResidualEncoder |
| `--temporal` | 时序模块 | transformer |
| `--patch_size` | Patch 尺寸 | 96 96 96 |
| `--lr` | 学习率 | 1e-4 |
| `--device` | 设备 | cuda |

### 5折交叉验证

```bash
for fold in 0 1 2 3 4; do
    python -m nnunetv2_temporal_classification.run_training \
        -d /path/to/Dataset_Rhinitis \
        -f $fold \
        --experiment_name rhinitis_5fold
done
```

## 推理

### 单个样本预测

```bash
python -m nnunetv2_temporal_classification.run_inference \
    -m ./outputs/rhinitis_prediction/fold_0/checkpoint_best.pth \
    -t1 /path/to/patient_ct_time1.nii.gz \
    -t2 /path/to/patient_ct_time2.nii.gz \
    -o prediction_result.json
```

### 集成预测（多个 fold）

```bash
python -m nnunetv2_temporal_classification.run_inference \
    -m ./outputs/rhinitis_5fold/fold_0/checkpoint_best.pth,./outputs/rhinitis_5fold/fold_1/checkpoint_best.pth,./outputs/rhinitis_5fold/fold_2/checkpoint_best.pth \
    -t1 /path/to/patient_ct_time1.nii.gz \
    -t2 /path/to/patient_ct_time2.nii.gz \
    --ensemble
```

### Python API

```python
from nnunetv2_temporal_classification.inference import TemporalCTPredictor, EnsemblePredictor

# 单模型预测
predictor = TemporalCTPredictor("path/to/checkpoint.pth")
result = predictor.predict("ct_t1.nii.gz", "ct_t2.nii.gz")
print(f"Predicted: {result['predicted_class']}, Confidence: {result['confidence']:.4f}")

# 集成预测
ensemble = EnsemblePredictor([
    "fold_0/checkpoint_best.pth",
    "fold_1/checkpoint_best.pth",
    "fold_2/checkpoint_best.pth",
])
result = ensemble.predict("ct_t1.nii.gz", "ct_t2.nii.gz")
```

## 模型架构

```
CT_t1 ──┬── 3D CNN Encoder ──┬── Global Pool ──┐
        │     (共享权重)      │                 │
CT_t2 ──┘                    └── Global Pool ──┼── Temporal Module ── Classifier
                                               │   (Transformer/LSTM)
                                               │
                                         [B, 2, 512]              → [B, 2]
```

### 时序模块选项

| 模块 | 说明 | 适用场景 |
|-----|------|---------|
| `transformer` | Transformer Encoder | 推荐，性能最佳 |
| `lstm` | 双向 LSTM | 经典时序建模 |
| `gru` | 双向 GRU | 比 LSTM 快 |
| `simple` | 拼接 + MLP | 只有2个时间点时 |

## 配置文件

完整的配置选项见 `configs/default_config.py`：

```python
from nnunetv2_temporal_classification.configs.default_config import get_default_config

config = get_default_config()

# 修改配置
config.data.patch_size = (64, 64, 64)
config.model.temporal_module = "lstm"
config.training.num_epochs = 500
```

## 依赖

- torch >= 2.0
- numpy
- SimpleITK
- scikit-learn
- tqdm
- scipy

## License

Apache License 2.0


模型结构

```
TemporalCTClassifier(
  (encoder): ResidualEncoder(
    (initial_conv): ConvBlock3D(
      (conv): Conv3d(1, 32, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
      (norm): InstanceNorm3d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
      (activation): LeakyReLU(negative_slope=0.01, inplace=True)
      (dropout): Identity()
    )
    (stages): ModuleList(
      (0): Sequential(
        (0): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(64, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Sequential(
            (0): Conv3d(32, 64, kernel_size=(1, 1, 1), stride=(2, 2, 2), bias=False)
            (1): InstanceNorm3d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          )
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (1): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(64, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(64, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
      )
      (1): Sequential(
        (0): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(128, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Sequential(
            (0): Conv3d(64, 128, kernel_size=(1, 1, 1), stride=(2, 2, 2), bias=False)
            (1): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          )
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (1): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(128, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(128, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (2): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(128, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(128, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
      )
      (2): Sequential(
        (0): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Sequential(
            (0): Conv3d(128, 256, kernel_size=(1, 1, 1), stride=(2, 2, 2), bias=False)
            (1): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          )
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (1): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (2): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (3): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
      )
      (3): Sequential(
        (0): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(256, 512, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Sequential(
            (0): Conv3d(256, 512, kernel_size=(1, 1, 1), stride=(2, 2, 2), bias=False)
            (1): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          )
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (1): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (2): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
        (3): ResidualBlock3D(
          (conv1): ConvBlock3D(
            (conv): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
            (norm): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
            (activation): LeakyReLU(negative_slope=0.01, inplace=True)
            (dropout): Identity()
          )
          (conv2): Conv3d(512, 512, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), bias=False)
          (norm2): InstanceNorm3d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)
          (skip): Identity()
          (activation): LeakyReLU(negative_slope=0.01, inplace=True)
          (dropout): Identity()
        )
      )
    )
  )
  (global_pool): AdaptiveAvgPool3d(output_size=1)
  (temporal_module): TransformerTemporalModule(
    (transformer): TransformerEncoder(
      (layers): ModuleList(
        (0-3): 4 x TransformerEncoderLayer(
          (self_attn): MultiheadAttention(
            (out_proj): NonDynamicallyQuantizableLinear(in_features=512, out_features=512, bias=True)
          )
          (linear1): Linear(in_features=512, out_features=1024, bias=True)
          (dropout): Dropout(p=0.1, inplace=False)
          (linear2): Linear(in_features=1024, out_features=512, bias=True)
          (norm1): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
          (norm2): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
          (dropout1): Dropout(p=0.1, inplace=False)
          (dropout2): Dropout(p=0.1, inplace=False)
        )
      )
    )
    (layer_norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
  )
  (classifier): Sequential(
    (0): Linear(in_features=512, out_features=256, bias=True)
    (1): LayerNorm((256,), eps=1e-05, elementwise_affine=True)
    (2): GELU(approximate='none')
    (3): Dropout(p=0.5, inplace=False)
    (4): Linear(in_features=256, out_features=2, bias=True)
  )
)
```