# 基于 CNN 的 MNIST 手写数字识别

[English](README.md) | 简体中文

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-f37626.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

一个用于识别 MNIST 手写数字的轻量卷积神经网络。模型训练 12 轮即可达到 **99.41%** 的测试准确率，完整跑完 50 轮后最终准确率为 **99.38%**。全部代码放在一个 Jupyter Notebook 里，直接运行所有单元格就能复现整个流程。

## 项目介绍

MNIST 包含 60000 张训练图片和 10000 张测试图片，内容为 0 到 9 的手写数字，每张图片为 28×28 的灰度图。它规模不大，单卡几分钟就能训练完，但完整覆盖了一个图像分类项目的主要环节：数据下载、标准化、模型设计、训练、评估和误差分析。

Notebook 按照下面的顺序展开：

```mermaid
flowchart LR
    A[下载 MNIST] --> B[标准化<br/>均值 0.1307，标准差 0.3081]
    B --> C[DataLoader<br/>批次大小 2048]
    C --> D[CNN<br/>3 个卷积块]
    D --> E[训练 50 轮<br/>Adam + StepLR]
    E --> F[评估<br/>准确率、混淆矩阵]
    F --> G[保存权重<br/>最佳与最终]
    G --> H[单张图片预测]
```

### 数据集

| 划分 | 图片数量 | 用途 |
| --- | --- | --- |
| 训练集 | 60000 | 更新参数 |
| 测试集 | 10000 | 仅用于评估 |

图片先转换为张量，再用 MNIST 的通道统计值做标准化：

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

首次运行时，数据集会自动下载到 `./data`。

### 模型结构

三个卷积块负责提取特征，后面接两层全连接得到分类结果。批归一化让模型在较高的学习率下也能稳定训练，Dropout 则用来抑制分类器过拟合。

| 阶段 | 配置 | 输出尺寸 |
| --- | --- | --- |
| 卷积 1 | 1 → 32，3×3，padding 1 | 32×28×28 |
| BN + ReLU + 最大池化 | 2×2，步长 2 | 32×14×14 |
| 卷积 2 | 32 → 64，3×3，padding 1 | 64×14×14 |
| BN + ReLU + 最大池化 | 2×2，步长 2 | 64×7×7 |
| 卷积 3 | 64 → 128，3×3，padding 1 | 128×7×7 |
| BN + ReLU + 最大池化 | 2×2，步长 2 | 128×3×3 |
| 展平 + Dropout | 0.3 | 1152 |
| 全连接 1 + ReLU | 1152 → 256 | 256 |
| Dropout | 0.3 | 256 |
| 全连接 2 | 256 → 10 | 10 |

可训练参数约 0.39 M。

### 训练配置

| 项目 | 取值 |
| --- | --- |
| 损失函数 | 交叉熵 |
| 优化器 | Adam，学习率 0.001 |
| 学习率调度 | StepLR，每 10 轮乘以 0.1 |
| 批次大小 | 2048 |
| 训练轮数 | 50 |
| 混合精度 | 检测到 CUDA 时启用 |
| 多卡训练 | 存在多张 GPU 时使用 `nn.DataParallel` |

每轮会打印训练损失、训练准确率、测试损失、测试准确率和耗时。测试准确率刷新时，权重会保存到 `mnist_cnn_best.pth`。

### 训练结果

以下数据来自 Tesla T4 上的参考运行：

| 指标 | 数值 |
| --- | --- |
| 最佳测试准确率 | 99.41%（第 12 轮） |
| 最终测试准确率 | 99.38%（第 50 轮） |
| 最终测试损失 | 0.0188 |
| 训练耗时 | 50 轮共 5 分 11 秒 |

测试集上各类别的精确率和召回率都在 0.99 以上，剩余的错误比较均匀地分散在不同数字对之间。

Notebook 还会绘制损失曲线、准确率曲线和 10×10 的混淆矩阵，方便直接看出哪些数字对容易被混淆。

## 依赖说明

| 依赖 | 用途 |
| --- | --- |
| Python 3.11+ | 运行环境 |
| PyTorch | 模型定义、训练、混合精度 |
| torchvision | MNIST 下载与图像变换 |
| NumPy | 数组操作与 top-k 排序 |
| Matplotlib | 样本展示、曲线、混淆矩阵 |
| scikit-learn | 混淆矩阵与分类报告 |
| Jupyter Notebook | 执行环境 |

使用 pip 安装：

```bash
pip install torch torchvision numpy matplotlib scikit-learn notebook
```

需要用 GPU 训练时，请安装与本地 CUDA 版本匹配的 PyTorch，参考 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)。

## 项目结构

```
CNN-MNIST/
├── CNN_mnist.ipynb    # 完整流程：数据、模型、训练、评估
├── README.md          # 英文文档（主文档）
├── README.zh-CN.md    # 中文文档
└── LICENSE            # MIT 许可证
```

运行时生成、不纳入版本控制的文件：

```
data/                  # torchvision 下载的 MNIST 数据
mnist_cnn_best.pth     # 测试准确率最高的权重
mnist_cnn_model.pth    # 最后一轮训练结束时的权重
```

## 使用说明

### 1. 克隆仓库

```bash
git clone https://github.com/anjuxi/CNN-MNIST.git
cd CNN-MNIST
```

### 2. 安装依赖

```bash
pip install torch torchvision numpy matplotlib scikit-learn notebook
```

### 3. 运行 Notebook

```bash
jupyter notebook CNN_mnist.ipynb
```

选择“全部运行”。首次运行会把 MNIST 下载到 `./data`，随后训练 50 轮、保存权重，并生成曲线图和分类报告。用 CPU 训练会比 GPU 慢不少，但同样可以跑完。

关于绘图有一点需要注意：Notebook 里把 Matplotlib 字体设成了 `SimHei`，这样中文标签才能正常显示。如果系统里没有这个字体，请在配置单元格中换成其他中文字体或先安装字体，否则图上的文字会显示成方块。

### 4. 单张图片预测

Notebook 定义了 `predict_single_image`，返回预测标签、置信度和完整的概率向量：

```python
pred_label, confidence, probs = predict_single_image(model, image, device)
```

其中 `image` 是形状为 `1×28×28` 的单张图片张量，例如 `test_dataset[0][0]`。函数内部会切换到评估模式，并在 `torch.no_grad()` 下推理。最后几个单元格会随机抽取 5 张测试图片做演示，并打印每张图片的 top-10 概率。

### 5. 加载已保存的权重

```python
model = CNN()
model.load_state_dict(torch.load('mnist_cnn_best.pth', map_location=device))
model.to(device)
model.eval()
```

使用 `DataParallel` 时保存的是 `model.module` 的状态字典，因此键名与单独的 `CNN` 实例兼容，可以直接加载。

## 贡献指南

欢迎提交 Issue 和 Pull Request。反馈问题时请附上 Python、PyTorch、CUDA 版本和完整报错信息。如果改动涉及训练行为，请同时给出改动前后的结果，方便复现和对比。项目刻意保持单 Notebook 的组织方式，提交时请沿用这一结构。

## 联系作者

谙弆悕博士（Ailan Anjuxi）

- 邮箱：[anjuxi.ME@outlook.com](mailto:anjuxi.ME@outlook.com)
- SIP 电话：[sip:anjuxi@sip.linphone.org](sip:anjuxi@sip.linphone.org)

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。
