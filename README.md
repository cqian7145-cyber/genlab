# GenLab — Generative AI Laboratory

**Explore · Experiment · Generate**

GenLab 是一个面向生成式人工智能学习者与开发者的交互式实验平台。它希望把生成模型、神经网络、训练优化和多模态生成整合到同一个工作台中，让用户不仅能够阅读原理，还能通过可视化实验、参数调整、模型训练与结果对比，真正理解生成式 AI 的工作机制。

> 从理解数学原理，到运行模型实验，再到构建自己的生成式 AI 系统。

---

## 目录

- [项目愿景](#项目愿景)
- [核心模块](#核心模块)
- [实验方向](#实验方向)
- [设计原则](#设计原则)
- [技术方向](#技术方向)
- [项目状态](#项目状态)
- [路线图](#路线图)
- [参与贡献](#参与贡献)

## 项目愿景

生成式 AI 的学习往往分散在论文、课程、代码仓库和不同的实验工具之间。GenLab 希望提供一个统一的实验环境，将以下学习过程连接起来：

1. **Understand**：理解模型背后的数学原理与核心思想。
2. **Experiment**：调整参数、运行实验，观察模型行为。
3. **Visualize**：通过图表、动画和中间结果理解训练与生成过程。
4. **Compare**：比较不同模型、算法和训练策略的差异。
5. **Build**：将学到的知识应用到真实的生成式 AI 项目中。

GenLab 不只是一个模型演示网站，而是一个逐步扩展的 Generative AI Laboratory。

## 核心模块

### 1. Unified Workspace — 智能工作台

统一管理学习与实验流程：

- 实验项目与实验记录
- 学习路径和进度
- 模型、数据集与运行配置
- 实验结果与历史对比

### 2. Generative Models Lab — 生成机制实验室

围绕主流生成模型建立可交互实验：

| 模型 | 核心学习内容 |
|---|---|
| Autoencoder (AE) | 编码、解码与潜在表示 |
| Variational Autoencoder (VAE) | 概率潜变量、KL 散度与重参数化 |
| GAN | 生成器、判别器与对抗训练 |
| Diffusion Models | 前向加噪、反向去噪与采样 |
| Flow Matching | 概率路径、向量场与流匹配 |

### 3. Neural Networks Lab — 神经网络实验室

从基础网络逐步深入现代生成模型架构：

- MLP：前馈神经网络
- CNN：卷积神经网络
- Transformer：注意力机制与序列建模
- MMDiT：多模态扩散 Transformer

### 4. Training & Optimization Lab — 训练优化实验室

探索模型训练、微调与策略优化：

- SFT（Supervised Fine-Tuning）
- LoRA（Low-Rank Adaptation）
- PPO（Proximal Policy Optimization）
- GRPO（Group Relative Policy Optimization）

### 5. Multimodal Generation Center — 多模态生成中心

围绕不同模态组织生成任务：

- Text Generation
- Image Generation
- Audio Generation
- Video Generation

### 6. AI Tutor — 智能导师

为实验过程提供学习支持：

- 概念讲解与知识关联
- 数学公式和关键推导
- 实验步骤与参数说明
- 基于实验结果的分析
- 知识检查与练习

AI Tutor 的目标不是替代实验，而是帮助用户理解实验为什么这样设计、结果意味着什么。

### 7. Model & Experiment Management — 模型与实验管理

统一管理实验所需的资源：

- PyTorch 模型与训练配置
- Hugging Face 模型和数据集
- 本地 GPU 运行环境
- 外部模型 API
- 实验指标、日志与生成结果

## 实验方向

GenLab 优先采用“可运行、可观察、可比较”的实验设计，而不是只提供静态知识介绍。

典型实验流程：

1. 选择模型与实验任务。
2. 阅读原理、关键公式和实验目标。
3. 调整模型参数与训练配置。
4. 启动实验并观察中间过程。
5. 查看损失曲线、生成样本和评估指标。
6. 保存实验结果，与其他配置进行比较。

例如，在 Diffusion 实验中，用户应能够逐步理解前向加噪和反向去噪的过程，并观察采样步数、噪声调度等参数对生成结果的影响。

## 设计原则

- **Learning by Doing**：以动手实验为核心，而不是堆叠概念页面。
- **Visual First**：尽可能把抽象机制转化为可视化过程。
- **Reproducible Experiments**：记录配置、随机种子、指标和实验结果，提升可复现性。
- **Progressive Complexity**：从基础模型逐步过渡到复杂架构和训练方法。
- **Modular Architecture**：各实验室相对独立，同时共享模型、数据和实验管理能力。
- **Local-first Friendly**：优先考虑本地运行与 GPU 资源，同时为云端和 API 扩展预留空间。

## 技术方向

GenLab 面向 Python 与 PyTorch 生态构建，重点考虑以下技术：

| 领域 | 技术方向 |
|---|---|
| Deep Learning | PyTorch |
| Model Ecosystem | Hugging Face |
| Computer Vision | OpenCV、相关视觉模型 |
| Local Compute | CUDA、NVIDIA GPU |
| Experiment Management | 配置、日志、指标与结果管理 |
| Deployment | Web 部署与云端计算能力 |

具体依赖、版本要求、启动方式和部署流程以仓库后续提交的配置文件及文档为准。

## 项目状态

**项目正在持续开发中。**

本文档描述 GenLab 的产品定位、目标模块和规划方向。各模块的实际完成情况以代码仓库为准；规划中的能力不代表已经全部实现。

当前优先事项：

- 建立清晰、可扩展的项目结构
- 完成核心实验室的基础交互
- 优先打磨 AE、VAE、GAN、Diffusion 与 Flow Matching 实验
- 建立实验记录和结果可视化能力
- 逐步接入 AI Tutor 与更多模型

## 路线图

- [ ] 统一工作台与实验管理
- [ ] AE / VAE 实验
- [ ] GAN 实验
- [ ] Diffusion 实验
- [ ] Flow Matching 实验
- [ ] MLP / CNN / Transformer 实验
- [ ] SFT / LoRA / PPO / GRPO 学习与实验模块
- [ ] 文本、图像、音频、视频多模态生成
- [ ] AI Tutor 智能导师
- [ ] 模型、数据集与实验资产管理
- [ ] 完善部署、文档与测试

## 参与贡献

欢迎提交 Issue、功能建议和 Pull Request。

如果你对生成模型、深度学习可视化、实验平台或 AI 教育工具感兴趣，欢迎参与 GenLab 的建设。

在提交较大改动前，建议先通过 Issue 讨论目标、实现方案与模块边界。

---

## License

License information will be added when the project license is selected.
