# APT Model (自生成变换器)

<div align="center">

**一个功能完整的PyTorch Transformer训练平台**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[特性](#特性) • [快速开始](#快速开始) • [文档](docs/kernel/APT_MODEL_HANDBOOK.md) • [示例](#使用示例)

</div>

---

## 简介

APT Model 是一个生产就绪的Transformer训练平台，提供完整的训练、推理、评估和部署工具链。支持中英文多语言，具备丰富的插件生态系统和分布式训练能力。

---

## 🚀 多种入口方式（选择你喜欢的）

APT 提供三种互补的入口方式，就像 chkdsk/dism 或 find/grep 一样，根据场景选择：

### 1. 快速开始 CLI（推荐新手）

```bash
# Profile 配置驱动，最简单
python quickstart.py --list-profiles
python quickstart.py --profile lite --demo
python quickstart.py --profile lite
```

**适合场景**：快速原型、入门学习、配置实验

### 2. 传统 CLI（推荐脚本）

```bash
# 传统命令行风格
python -m apt_model chat
python -m apt_model train --epochs 20
python -m apt_model.webui.app --checkpoint-dir ./checkpoints
```

**适合场景**：命令行脚本、CI/CD、熟悉传统 CLI 的用户

### 3. Python API（推荐开发）

```python
# 编程式接口，最灵活
from apt.core.config import load_profile
from apt.trainops.engine import Trainer

config = load_profile('standard')
trainer = Trainer(config)
trainer.train()
```

**适合场景**：集成到项目、自定义流程、高级控制

---

**🎉 APT 2.0 架构** - 全新的领域驱动设计（DDD），清晰分离 Model（模型）、TrainOps（训练）、vGPU（虚拟化）、APX（打包）四大领域，配置驱动的 Profile 系统。

## 特性

### 🎯 APT 2.0 架构
- **领域驱动设计（DDD）** - Model（模型定义）、TrainOps（训练操作）、vGPU（GPU虚拟化）、APX（模型打包）四大领域清晰分离
- **配置驱动** - YAML Profile 系统（lite/standard/pro/full），一键切换配置
- **Virtual Blackwell** - GPU 虚拟化技术栈，支持极限规模训练（100K+ GPUs）
- **多种入口** - CLI、Python API、快速开始脚本，选择你喜欢的方式

### 🚀 核心功能
- **完整的训练流程** - 从数据处理到模型部署的完整pipeline
- **多语言支持** - 原生支持中文和英文，自动语言检测
- **分布式训练** - 多GPU和多节点训练支持（PyTorch DDP）
- **模型压缩** - 5种压缩方法，包括DBC训练加速（20-30%提升）

### 🔌 插件系统
- **26+生产插件** - BeamSearch、Self-Consistency、Multi-Modal等
- **可扩展架构** - 事件驱动的插件系统，易于开发自定义插件
- **热插拔支持** - 动态加载和卸载插件

### 🌐 Web服务
- **WebUI界面** - 基于Gradio的交互式界面，4个功能Tab
- **REST API** - 完整的FastAPI服务，10+端点，自动生成文档
- **实时监控** - 训练进度、梯度流、资源使用的实时可视化

### 🛡️ 生产特性
- **Checkpoint保护** - 原子性保存机制，防止训练中断损坏
- **依赖容错** - 离线友好，可选依赖优雅降级
- **Debug模式** - 持久化配置系统，完整的CLI命令

---

## 快速开始

### ⚡ 超快速上手（30秒）

```bash
# 0. 克隆仓库
git clone https://github.com/chen0430tw/APT-Transformer.git
cd APT-Transformer

# 1. 安装
pip install -r requirements.txt
pip install -e .

# 2. 使用 CLI 快速开始（最简单！）
python quickstart.py --list-profiles  # 查看所有配置
python quickstart.py --profile lite --demo  # 查看配置详情
python quickstart.py --profile lite  # 开始训练（开发中）
```

**✅ CLI 命令选项：**
- `--list-profiles` - 列出所有可用 profiles (lite/standard/pro/full)
- `--profile <name>` - 选择配置 profile（默认：lite）
- `--demo` - 仅查看配置，不训练
- `--epochs <N>` - 设置训练轮数（默认：10）

**✅ Python 代码方式：**
```python
from apt.core.config import load_profile
from apt.trainops.engine import Trainer

# 加载配置 profile（lite/standard/pro/full）
config = load_profile('lite')  # 快速开始用 lite

# 一键启动训练
trainer = Trainer(config)
trainer.train()
```

**💡 三种方式任选** - quickstart.py（最简单）、apt_model CLI（传统）、apt.* API（编程）

<details>
<summary><b>📋 查看完整安装步骤</b></summary>

### 完整安装指南

#### 1. 克隆仓库
```bash
git clone https://github.com/chen0430tw/APT-Transformer.git
cd APT-Transformer
```

#### 2. 安装 PyTorch

**重要：** 根据您的硬件选择正确的PyTorch版本：

<details>
<summary><b>🖥️ CPU版本（无NVIDIA显卡）</b></summary>

适用于没有NVIDIA显卡或仅用于推理的环境：

```bash
# CPU版本 - 体积较小，无需CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**特点：**
- ✅ 体积小（约100MB）
- ✅ 无需CUDA环境
- ✅ 适合CPU推理和小规模训练
- ⚠️ 训练速度较慢（约为GPU的1/10-1/50）

</details>

<details>
<summary><b>⚡ CUDA版本（有NVIDIA显卡）- 推荐</b></summary>

适用于拥有NVIDIA显卡的环境，提供显著加速：

```bash
# CUDA 11.8版本（兼容性好）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1版本（推荐，兼容CUDA 12.2和12.3）
# 注意：PyTorch跳过了cu122和cu123，使用cu121即可
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.6版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# CUDA 13.0版本（最新）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

**如何查看CUDA版本：**
```bash
nvidia-smi  # 查看"CUDA Version"
```

**特点：**
- ✅ 训练速度快10-50倍
- ✅ 支持大batch size
- ✅ 支持混合精度训练（FP16）
- ⚠️ 体积较大（约2GB）
- ⚠️ 需要NVIDIA显卡和对应的CUDA驱动

**显卡要求：**
- 最低：GTX 1060 (6GB VRAM)
- 推荐：RTX 3060+ (12GB+ VRAM)
- 最佳：RTX 4090 / A100 (24GB+ VRAM)

</details>

#### 3. 安装项目依赖

```bash
# 安装其他依赖
pip install -r requirements.txt

# 安装 apt_model 包（开发模式，重要！）
pip install -e .
```

#### 4. 验证安装

```bash
# 检查PyTorch版本和CUDA可用性
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# 验证apt_model安装
python -m apt_model --help
```

**期望输出：**
- CPU版本：`CUDA available: False`
- GPU版本：`CUDA available: True`

---

**📌 安装故障排除**

如果遇到问题，请参考：
- **模块导入错误**：[INSTALLATION.md](INSTALLATION.md)
- **CUDA问题**：确认显卡驱动已正确安装
- **依赖冲突**：建议使用虚拟环境（`python -m venv venv`）

</details>

### 5分钟上手

选择你喜欢的方式开始：

## 方式 1：快速开始 CLI（最简单）

```bash
# 查看所有配置选项
python quickstart.py --list-profiles

# 查看配置详情
python quickstart.py --profile lite --demo

# 开始训练
python quickstart.py --profile lite --epochs 20
```

**优点**：Profile 配置驱动、一键启动、最适合入门

---

## 方式 2：传统 CLI（最灵活）

```bash
# 交互式对话
python -m apt_model chat

# 训练模型
python -m apt_model train --epochs 20 --batch-size 16

# 启动 WebUI
python -m apt_model.webui.app --checkpoint-dir ./checkpoints

# 启动 API 服务
python -m apt_model.api.server --checkpoint-dir ./checkpoints
```

**优点**：传统命令行风格、脚本友好、熟悉的接口

---

## 方式 3：Python API（最强大）

```python
from apt.core.config import load_profile
from apt.trainops.engine import Trainer

# 加载配置 profile（lite/standard/pro/full）
config = load_profile('standard')

# 查看配置
print(f"Model: {config.model.architecture}")
print(f"Hidden size: {config.model.hidden_size}")
print(f"Batch size: {config.training.batch_size}")

# 自定义配置（可选）
config.training.batch_size = 32
config.training.learning_rate = 1e-4

# 开始训练
trainer = Trainer(config)
trainer.train()
```

**优点**：编程式控制、集成友好、最灵活定制

---

## 使用示例

### ✅ APT 2.0 训练（推荐）

```python
from apt.core.config import load_profile
from apt.trainops.engine import Trainer

# 加载配置
config = load_profile('standard')  # lite/standard/pro/full

# 自定义配置（可选）
config.training.batch_size = 16
config.training.learning_rate = 3e-4
config.model.hidden_size = 512

# 启动训练
trainer = Trainer(config)
trainer.train(
    train_data="./data/train.txt",
    eval_data="./data/eval.txt",
    num_epochs=20
)
```

### ✅ APT 2.0 微调（推荐）

```python
from apt.core.config import load_profile
from apt.trainops.engine import Finetuner

# 加载预训练配置
config = load_profile('standard')

# 微调
finetuner = Finetuner(config)
finetuner.finetune(
    pretrained_path="./checkpoints/base_model",
    train_data="./data/finetune.txt",
    method="lora",  # 或 "full"
    num_epochs=5
)
```

---

### ⚠️ Legacy WebUI/API（仅兼容期）

<details>
<summary><b>⚠️ 点击展开 Legacy 服务（不推荐）</b></summary>

#### Legacy: WebUI服务

```bash
# ⚠️ Legacy toolchain - 仅兼容期使用
python -m apt_model.webui.app \
  --checkpoint-dir ./checkpoints \
  --username admin \
  --password your_password \
  --port 7860
```

WebUI提供4个功能Tab：
- **训练监控** - 实时loss和学习率曲线
- **梯度监控** - 梯度流分析和异常检测
- **Checkpoint管理** - 加载和管理模型检查点
- **推理测试** - 交互式文本生成

#### Legacy: REST API服务

```bash
# ⚠️ Legacy toolchain - 仅兼容期使用
python -m apt_model.api.server --checkpoint-dir ./checkpoints

# 使用API生成文本
curl -X POST http://localhost:8000/api/generate \
  -H "X-API-Key: YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "你好", "max_length": 50}'
```

API文档自动生成：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

</details>

### ✅ 分布式训练（APT 2.0 推荐）

```python
from apt.core.config import load_profile
from apt.trainops.distributed import DistributedTrainer

# 加载配置
config = load_profile('pro')  # pro/full 配置支持分布式

# 配置分布式参数
config.training.distributed = True
config.training.num_gpus = 4
config.training.backend = 'nccl'  # 或 'gloo'

# 启动分布式训练
trainer = DistributedTrainer(config)
trainer.train()
```

**Virtual Blackwell 极限规模训练**（100K+ GPUs）：
```python
from apt.core.config import load_profile

# 加载 full profile（包含 vGPU 支持）
config = load_profile('full')

# 启用 Virtual Blackwell
config.vgpu.enabled = True
config.vgpu.virtual_gpus = 100000  # 虚拟 GPU 数量
config.vgpu.scheduler = 'elastic'  # 弹性调度

# 训练会自动使用 vGPU 技术栈
trainer = DistributedTrainer(config)
trainer.train()
```

**📖 完整文档**:
- [Virtual Blackwell 完整指南](docs/performance/VIRTUAL_BLACKWELL_COMPLETE_GUIDE.md)
- [APT 2.0 架构文档](docs/ARCHITECTURE_2.0.md)

---

### ⚠️ Legacy 训练后端（仅兼容期）

<details>
<summary><b>⚠️ 点击展开 Legacy 后端（不推荐）</b></summary>

APT 1.0 支持多种训练后端（仅兼容期）：

| 后端 | 特点 | 适用场景 |
|------|------|---------|
| **Playground** | Cosine重启学习率 | HLBD数据集训练 |
| **DeepSpeed** | ZeRO-2/3优化 | 多GPU分布式训练 |
| **Azure ML** | MLflow跟踪 | 云端大规模训练 |
| **HuggingFace** | W&B集成 | 生态系统集成 |

```bash
# ⚠️ Legacy - 仅兼容期使用
python training/train.py --backend playground --epochs 100
python training/train.py --backend deepspeed --num-gpus 4 --zero-stage 2
bash scripts/launch_distributed.sh --num-gpus 4
```

**📖 完整文档**: [训练后端使用指南](docs/performance/TRAINING_BACKENDS.md)

</details>

### ✅ 模型压缩（APT 2.0 推荐）

```python
from apt.core.config import load_profile
from apt.trainops.engine import Trainer

# 加载配置
config = load_profile('standard')

# 启用 DBC 训练加速（20-30% 速度提升）
config.training.compression.enabled = True
config.training.compression.method = 'dbc'
config.training.compression.rank_ratio = 0.5

# 训练会自动应用压缩
trainer = Trainer(config)
trainer.train()
```

支持的压缩方法（通过 Profile 配置）：
- `dbc` - DBC训练加速 ⭐（20-30%提升）
- `quantization` - 量化压缩
- `pruning` - 剪枝
- `distillation` - 知识蒸馏
- `low_rank` - 低秩分解

---

### ⚠️ Legacy 压缩插件（仅兼容期）

<details>
<summary><b>⚠️ 点击展开 Legacy 代码（不推荐）</b></summary>

```python
# ⚠️ Legacy toolchain - 仅兼容期使用
from apt_model.plugins.compression_plugin import CompressionPlugin

plugin = CompressionPlugin()
model, optimizer = plugin.enable_dbc_training(
    model=model,
    rank_ratio=0.5,
    apply_to_gradients=True
)
trainer.train(model, optimizer)
```

</details>

---

## 项目结构

### APT 2.0 架构（新）

```
APT-Transformer/
├── apt/                    # APT 2.0 核心架构
│   ├── model/              # 【Model Domain】模型定义（what）
│   │   ├── architectures/  # APT、GPT-5、Claude-4、Multimodal等
│   │   ├── layers/         # Embeddings、RoPE、MoE、LeftSpin等
│   │   ├── tokenization/   # 中文分词、多语言支持
│   │   └── extensions/     # RAG、KG、MCP集成
│   ├── trainops/           # 【TrainOps Domain】训练操作（how）
│   │   ├── engine/         # Trainer、Finetuner、混合精度
│   │   ├── data/           # DataLoader、数据处理
│   │   ├── checkpoints/    # Checkpoint管理
│   │   ├── eval/           # 训练监控、梯度监控
│   │   └── distributed/    # 分布式训练、极限规模训练
│   ├── vgpu/               # 【vGPU Domain】GPU虚拟化（where）
│   │   ├── runtime/        # Virtual Blackwell、VGPU Stack
│   │   └── scheduler/      # 资源估算、调度
│   ├── apx/                # 【APX Domain】模型打包（package）
│   ├── compat/             # 向后兼容层（6个月迁移期）
│   └── core/               # 核心基础设施
│       └── config/         # Profile配置系统
├── profiles/               # ✅ 配置文件（lite/standard/pro/full）
├── apt_model/              # ⚠️ Legacy 工具链（仅兼容期，至 2026-07-22）
├── archived/               # 归档目录
│   └── apt_model/          # 已废弃的旧代码
├── docs/                   # 完整文档
│   └── ARCHITECTURE_2.0.md # APT 2.0 架构文档
├── examples/               # 使用示例
│   └── use_profiles.py     # Profile系统使用示例
├── tests/                  # 单元测试和集成测试
├── scripts/                # 工具脚本
└── requirements.txt        # 依赖列表
```

**核心设计原则：**
- **Domain Driven Design（DDD）** - 按业务领域分离，而非技术层次
- **Single Responsibility（SRP）** - 每个领域职责单一明确
- **Configuration Over Code** - YAML配置替代代码重复
- **Backward Compatible** - 完整的兼容层支持平滑迁移

---

## 文档

### 📖 文档中心
**[完整文档中心](docs/README.md)** - 所有文档的导航和索引

### 📚 核心文档

#### APT 2.0 架构（必读）
- **[APT 2.0 架构文档](docs/ARCHITECTURE_2.0.md)** - 完整的 APT 2.0 架构设计、迁移指南
- **[Profile 配置系统](examples/use_profiles.py)** - YAML 配置系统使用示例
- **[Virtual Blackwell 指南](docs/performance/VIRTUAL_BLACKWELL_COMPLETE_GUIDE.md)** - GPU 虚拟化技术栈

#### 入门必读
- **[APT Model 使用手册](docs/kernel/APT_MODEL_HANDBOOK.md)** - 完整的模型使用手册
- **[启动器使用指南](docs/product/LAUNCHER_README.md)** - GUI启动器使用说明
- **[微调指南](docs/kernel/FINE_TUNING_GUIDE.md)** - 基于 quickcook 的续训 / 对话 SFT / 纯文本混合

#### 知识蒸馏与迁移学习
- **[知识蒸馏原理](docs/product/DISTILLATION_PRINCIPLE.md)** - 理论基础和损失函数设计
- **[Teacher API指南](docs/product/TEACHER_API_GUIDE.md)** - 使用大模型API做教师模型
- **[视觉蒸馏指南](docs/product/VISUAL_DISTILLATION_GUIDE.md)** - 多模态知识蒸馏
- **[API Provider统一接口](docs/product/API_PROVIDERS_GUIDE.md)** - OpenAI/Anthropic/SiliconFlow等

#### 强化学习与预训练
- **[RL与预训练完整指南](docs/product/RL_PRETRAINING_GUIDE.md)** - RLHF/DPO/GRPO/对比学习/MLM
- **[自监督学习能力检查](archived/reports/SELF_SUPERVISED_RL_CHECK_REPORT.md)** - 现有能力分析

#### 知识图谱与RAG
- **[知识图谱使用指南](docs/memory/KNOWLEDGE_GRAPH_GUIDE.md)** - GraphRAG集成和使用
- **[GraphRAG模块文档](apt/core/graph_rag)** - Hodge-Laplacian光谱分析、Graph Brain

#### 训练优化
- **[Optuna超参数优化](docs/product/OPTUNA_GUIDE.md)** - 自动超参数搜索
- **[SOSA训练监控](apt/trainops/engine)** - 实时监控和异常检测

#### HLBD数据集训练
- **[HLBD模块化训练指南](docs/hlbd/HLBD_MODULAR_TRAINING.md)** - 多数据集联合训练（10,000+样本）
- **[快速开始指南](docs/hlbd/MODULAR_TRAINING_QUICKSTART.md)** - 30秒快速上手
- **[数据集完成总结](docs/hlbd/DATASETS_COMPLETION_SUMMARY.md)** - HLBD Full & Hardcore数据集详解
- **[HLBD Hardcore训练](docs/hlbd/HLBD_HARDCORE_TRAINING.md)** - 严格逻辑训练（5,042样本）
- **[HLBD V2总结](docs/hlbd/HLBD_V2_SUMMARY.md)** - Hardcore V2完整报告
- **[实现细节](docs/hlbd/MODULAR_TRAINING_IMPLEMENTATION.md)** - 技术实现说明

#### 架构与集成
- **[模块集成方案](archived/plans/MODULE_INTEGRATION_PLAN.md)** - 插件架构和零侵入集成
- **[插件开发指南](apt/apps/cli/PLUGIN_GUIDE.md)** - 自定义插件开发

### 🔧 API文档
- [API文档](http://localhost:8000/docs) （启动API服务后访问）

---

## 系统要求

### 最低要求
- Python 3.8+
- 4GB RAM
- 2GB 磁盘空间

### 推荐配置
- Python 3.10+
- 8GB+ RAM
- NVIDIA GPU（用于加速训练）
- 10GB+ 磁盘空间

### 依赖
#### 核心依赖
- PyTorch 1.10+
- NumPy
- tqdm

#### 可选依赖
```bash
# Web服务
pip install gradio fastapi uvicorn

# 分布式训练
pip install torch.distributed

# NLP工具
pip install transformers scikit-learn

# 可视化
pip install tensorboard matplotlib
```

**离线支持**：项目支持完全离线运行，会自动降级到本地资源。

---

## 常用命令

### ✅ APT 2.0 推荐命令

```bash
# 使用 Profile 配置训练
python -c "
from apt.core.config import load_profile
from apt.trainops.engine import Trainer
config = load_profile('lite')  # lite/standard/pro/full
trainer = Trainer(config)
trainer.train()
"

# 或者使用 Python 脚本（推荐）
# 创建 train.py:
cat > train.py << 'EOF'
from apt.core.config import load_profile
from apt.trainops.engine import Trainer

config = load_profile('standard')
trainer = Trainer(config)
trainer.train()
EOF

python train.py
```

### 查看可用 Profiles
```bash
ls profiles/
# 输出: lite.yaml  standard.yaml  pro.yaml  full.yaml
```

---

### ⚠️ Legacy 命令（仅兼容期）

<details>
<summary><b>⚠️ 点击展开 Legacy 命令（不推荐）</b></summary>

```bash
# ⚠️ Legacy toolchain - 仅兼容期使用

# 训练相关
python -m apt_model train
python -m apt_model train --epochs 20 --batch-size 8
bash scripts/launch_distributed.sh --num-gpus 4

# 服务相关
python -m apt_model.webui.app --checkpoint-dir ./checkpoints
python -m apt_model.api.server --checkpoint-dir ./checkpoints
python -m apt_model chat

# 工具命令
python -m apt_model debug
python -m apt_model config
python -m apt_model --help
```

</details>

---

## 测试

运行测试套件：
```bash
# 运行所有测试
pytest tests/

# 快速smoke test
pytest tests/l0_kernel/test_smoke.py -v

# 测试特定模块
pytest tests/l1_performance/test_compression_plugin.py -v
```

---

## 性能

### 训练速度
- **DBC加速**: 20-30%训练速度提升
- **混合精度**: 支持FP16训练
- **梯度累积**: 支持大batch训练

### 推理速度
- **Beam Search**: 高质量生成
- **批量推理**: API支持批量处理
- **模型压缩**: 量化后推理加速

### 资源使用
- **内存优化**: 梯度checkpoint支持
- **离线运行**: 无需网络连接
- **依赖容错**: 可选依赖不影响核心功能

---

## 贡献

欢迎贡献！请遵循以下步骤：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

### 开发指南
- 遵循PEP 8代码规范
- 添加单元测试
- 更新相关文档

---

## 常见问题

### Q: 如何离线使用？
A: 项目支持完全离线运行，tokenizer会自动降级到内置中文词表。可选运行：
```bash
python scripts/download_optional_assets.py  # 提前下载资源
```

### Q: 训练时内存不足怎么办？
A:
- 减小batch size
- 启用梯度累积
- 使用混合精度训练
- 启用梯度checkpoint

### Q: API密钥在哪里？
A: 启动API服务时会在控制台显示自动生成的64字符密钥，或使用 `--api-key` 参数自定义。

### Q: 支持哪些语言？
A: 原生支持中文和英文，支持多语言混合训练，可自动检测语言。

---

## 更新日志

### v1.0.0 (2024)
- ✅ 完整的Transformer训练平台
- ✅ WebUI和REST API服务
- ✅ 26+插件生态系统
- ✅ 分布式训练支持
- ✅ 模型压缩和DBC加速
- ✅ Checkpoint原子性保护
- ✅ Debug模式和CLI工具

---

## 致谢

感谢所有贡献者和使用者！

---

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给一个Star！**

[问题反馈](https://github.com/chen0430tw/APT-Transformer/issues) • [功能建议](https://github.com/chen0430tw/APT-Transformer/issues)

</div>
