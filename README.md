# Qwen3 MoE - PyTorch Implementation

这是一个纯 PyTorch 实现的 Qwen3 Mixture of Experts (MoE) 模型训练代码。

## 文件结构

```
qwen3_moe/
├── model.py          # 模型架构定义
├── train.py          # 训练脚本
├── data.py           # 数据加载模块
├── requirements.txt  # 依赖包
└── README.md         # 使用说明
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行训练

> ⚠️ **注意**：默认使用 `DummyDataset`（随机生成的数据），仅用于验证模型和训练代码是否正常工作，不具备实际训练意义。

```bash
python train.py --batch_size 4 --num_train_epochs 3 --seq_length 512
```

### 3. 使用自定义数据训练

准备文本数据（每行一个样本）或 JSONL 格式数据（每行一个 JSON 对象，包含 text 字段），然后：

```python
from train import Trainer
from data import create_dataloaders, load_tokenizer
from model import Qwen3ForCausalLM, Qwen3Config

# 配置模型
config = Qwen3Config(
    vocab_size=151936,
    hidden_size=2048,
    intermediate_size=5632,
    num_hidden_layers=24,
    num_attention_heads=16,
    num_local_experts=8,
    num_experts_per_tok=2,
)

# 加载数据
tokenizer = load_tokenizer("path/to/tokenizer")  # 可选
train_dataloader, val_dataloader = create_dataloaders(
    train_path="path/to/train.txt",
    val_path="path/to/val.txt",
    tokenizer=tokenizer,
    batch_size=4,
    max_length=512
)

# 初始化训练器
model = Qwen3ForCausalLM(config)
trainer = Trainer(
    model=model,
    config=config,
    train_dataloader=train_dataloader,
    val_dataloader=val_dataloader
)

# 训练
trainer.setup_optimizers(learning_rate=2e-5)
trainer.train()
```

## 模型架构

- **Qwen3Config**: 模型配置类
- **Qwen3Attention**: 多头自注意力
- **Qwen3MLP**: 单专家 MLP
- **Qwen3MoE**: 混合专家层（Top-K 路由）
- **Qwen3DecoderLayer**: 解码器层
- **Qwen3Model**: 主干模型
- **Qwen3ForCausalLM**: 因果语言模型

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --hidden_size | 隐藏层维度 | 2048 |
| --num_hidden_layers | 层数 | 24 |
| --num_attention_heads | 注意力头数 | 16 |
| --intermediate_size | MLP 中间维度 | 5632 |
| --num_local_experts | 专家总数 | 8 |
| --num_experts_per_tok | 每 token 使用的专家数 | 2 |
| --batch_size | 批次大小 | 4 |
| --seq_length | 序列长度 | 512 |
| --num_train_epochs | 训练轮数 | 3 |
| --learning_rate | 学习率 | 2e-5 |
| --save_steps | 保存检查点步数 | 100 |
| --output_dir | 输出目录 | ./checkpoints |

## 注意事项

1. 当前实现使用随机数据进行测试，训练时请替换为真实数据
2. 可以根据需求调整模型大小和专家数量
3. 建议在有足够显存的 GPU 上训练
