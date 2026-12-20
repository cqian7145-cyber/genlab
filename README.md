# GenLab — Generative AI Laboratory

**Explore · Experiment · Generate**

GenLab 是一个面向生成式 AI 学习者与开发者的本地交互式实验平台。项目将 PyTorch 模型训练、实时实验监控、生成结果可视化和实验记录整合到一个 Web 工作台中。

它的核心目标不是简单展示模型结果，而是让学习者能够调整参数、运行训练、观察模型变化，并通过可复现的实验理解生成模型的工作机制。

> Learn the mechanism. Run the experiment. Understand the result.

[项目仓库](https://github.com/cqian7145-cyber/genlab)

---

## 当前实现

以下内容以仓库当前代码为准。GenLab 仍在持续开发中，规划中的模块不代表已经实现。

| 实验 | 当前实现 | 主要内容 |
|---|---|---|
| Flow Matching | 已实现 | 二维分布与图像数据上的速度场学习、Euler / Heun 采样 |
| DDPM | 已实现 | 前向加噪、噪声预测、反向去噪与采样调度 |
| VAE | 已实现 | MNIST / 七段数字、潜变量表示、重建与插值 |
| GAN | 已实现 | 生成器与判别器对抗训练、二维分布生成 |
| RealNVP | 已实现 | Normalizing Flow、可逆变换、Log-Determinant 与逆变换检查 |
| Autoregressive Model | 已实现 | 字符级 GPT、文本生成、预训练与微调流程 |
| LoRA | 已实现基础实验 | 字符级 GPT 的低秩适配器微调 |
| MLP | 已实现 | XOR 分类与网络中间激活观察 |

### 数据集与实验输入

- **二维合成分布**：Moons、Spiral、Checker、Gaussian、Ring。
- **自定义分布**：在画布上绘制点集并用于训练。
- **图像数据**：MNIST；也提供无需下载的七段数字数据。
- **文本数据**：内置中英文示例语料，并支持输入自定义语料。

MNIST 数据首次使用时需要从公开数据源下载；若网络不可用，可以先使用七段数字数据进行离线实验。

## 功能特性

### 交互式实验

- 选择模型、数据集与训练配置。
- 调整训练步数、Batch Size、学习率、随机种子等参数。
- 选择自动设备、CUDA 或 CPU（具体取决于本机 PyTorch 环境）。
- 实时查看训练状态、Loss、指标和生成预览。
- 对支持的任务执行暂停、继续、取消和重试。
- 使用训练完成的权重进行再次采样。

### 可视化与实验分析

- 查看生成样本及采样过程。
- 观察 Flow Matching 的向量场变化。
- 查看 VAE 潜空间表示、重建结果与插值结果。
- 检查 RealNVP 的变换过程、Log-Determinant 与逆变换误差。
- 观察字符模型的注意力、Token 预测与生成结果。
- 导出单次实验的 Markdown 报告，包含配置、指标和训练曲线数据。

### 本地实验管理

- 使用 SQLite 保存实验记录。
- 将模型权重保存在本地检查点目录。
- 通过 WebSocket 推送实验状态和训练进度。
- 单个训练 / 推理计算任务串行执行，避免多个任务同时争用设备。

## 技术栈

| 层级 | 技术 |
|---|---|
| Frontend | 原生 JavaScript、HTML、CSS、React 18 |
| Backend | Python、FastAPI、Uvicorn |
| Deep Learning | PyTorch |
| Validation | Pydantic |
| Persistence | SQLite |
| Realtime | WebSocket |
| Testing | Python unittest、Node.js |

前端通过仓库内的 JavaScript 和 CSS 文件实现；React 使用 npm 安装的 UMD 构建文件。当前项目不是 Vite / Next.js 工程。

## 系统要求

- Windows 10 / 11
- Python 3.10 或更高版本（建议使用稳定的 Python 3.10–3.12 环境）
- Node.js 与 npm（用于安装前端 React 依赖及运行前端测试）
- 可用磁盘空间，用于 Python 依赖、数据集、实验数据库和模型权重
- 可选：NVIDIA GPU、兼容的 NVIDIA 驱动与 CUDA 版 PyTorch

CPU 可以运行小规模实验。GPU 是否可用由当前安装的 PyTorch 环境决定；安装了 NVIDIA 显卡并不意味着 PyTorch 一定能够调用 CUDA。

## 快速开始（Windows）

### 1. 克隆仓库

~~~powershell
git clone https://github.com/cqian7145-cyber/genlab.git
cd genlab
~~~

如果已经有本地仓库，进入项目目录并同步代码：

~~~powershell
git pull origin main
~~~

### 2. 一键启动

~~~powershell
.\start.cmd
~~~

启动脚本会尝试：

1. 检查 Python 是否可用。
2. 创建 .venv 虚拟环境（使用系统 site-packages）。
3. 检查 FastAPI、Uvicorn、PyTorch 等依赖，缺失时安装 requirements.txt。
4. 检查 React UMD 文件，必要时尝试通过 npm 安装依赖。
5. 启动本地服务，并尝试自动打开浏览器。

服务默认绑定到本机回环地址：

**http://127.0.0.1:8765**

如果浏览器没有自动打开，请手动访问该地址。关闭运行服务的终端即可停止服务。

### 3. 手动启动（排错备用）

在项目根目录执行：

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
npm install

python -m genlab
~~~

然后访问：

http://127.0.0.1:8765

如果 PowerShell 禁止激活脚本，也可以不激活虚拟环境，直接调用：

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m genlab
~~~

## 测试

运行项目测试入口：

~~~powershell
.\start.cmd --test
~~~

该命令会运行 Python unittest 测试，并在 Node.js 可用时运行前端数学测试。

也可以单独运行：

~~~powershell
python -m unittest discover -s tests -v
npm test
~~~

## 目录结构

~~~text
genlab/
├─ genlab/
│  ├─ __init__.py
│  ├─ __main__.py       # 本地服务启动入口
│  ├─ main.py           # FastAPI、实验任务与 API
│  ├─ models.py         # PyTorch 模型定义
│  ├─ engine.py         # 训练目标与采样逻辑
│  ├─ data.py           # 数据集与数据生成
│  └─ store.py          # SQLite 实验记录
├─ web/
│  ├─ app.js            # 前端应用入口
│  ├─ ui.js             # UI 组件与交互
│  ├─ extras.js         # 扩展实验界面
│  ├─ lessons.js        # 学习内容
│  ├─ math.js           # 数学与实验计算
│  ├─ plots.js          # 可视化绘图
│  └─ style.css         # 样式
├─ tests/
│  ├─ test_lab.py
│  └─ math.test.cjs
├─ .gitignore
├─ index.html
├─ package.json
├─ package-lock.json
├─ requirements.txt
└─ start.cmd
~~~

## 本地数据与文件

默认情况下，运行数据保存在项目根目录下的 .genlab/：

~~~text
.genlab/
├─ runs.sqlite3       # 实验记录数据库
├─ datasets/          # 下载或缓存的数据集
└─ checkpoints/       # 训练模型权重
~~~

可以通过环境变量 GENLAB_HOME 指定其他数据目录。请注意：实验数据库、数据集和模型权重属于运行时数据，不应随意提交到 Git 仓库。

## API 概览

后端提供以下主要接口：

| Endpoint | Method | 用途 |
|---|---|---|
| /api/system | GET | 查询 PyTorch、GPU 与设备状态 |
| /api/runs | GET | 获取实验列表 |
| /api/runs | POST | 创建训练任务 |
| /api/runs/{id} | GET | 获取实验详情 |
| /api/runs/{id}/weights | GET | 下载模型权重 |
| /api/runs/{id}/sample | POST | 使用已训练权重再次采样 |
| /api/runs/{id}/pause | POST | 暂停训练 |
| /api/runs/{id}/resume | POST | 恢复训练 |
| /api/runs/{id}/cancel | POST | 取消任务 |
| /api/runs/{id}/retry | POST | 按原配置重试 |
| /api/runs/{id}/report | GET | 导出 Markdown 实验报告 |
| /ws/{id} | WebSocket | 订阅实验状态与进度 |

## 设备选择与性能说明

- **auto**：有 CUDA 时优先使用 CUDA，否则使用 CPU。
- **cuda**：要求当前 PyTorch 检测到可用 CUDA；否则任务会报错。
- **cpu**：强制使用 CPU。

可在启动后通过 /api/system 查看 PyTorch 版本、GPU 名称、可用显存和 CPU 核心数。

建议先使用较小的训练步数验证流程，再逐步提高训练规模。图像模型训练和采样的资源占用会明显高于二维合成数据实验。

## 当前限制

- 当前定位是本地学习与实验工作台，不是多用户云端训练平台。
- 后端训练 / 推理计算采用单任务锁与单个工作线程，不支持并行 GPU 任务调度。
- MNIST 首次使用需要网络下载；离线环境可选择七段数字数据。
- 当前字符级 GPT 和 LoRA 是用于理解机制的小型教学实现，不等同于对大型预训练语言模型进行生产级微调。
- 项目尚未提供账号系统、云端模型托管、分布式训练或完整的多模态生成流水线。
- 本地服务仅绑定 127.0.0.1，不应直接暴露到公网。

## Roadmap

- [x] 本地 Web 工作台与 FastAPI 服务
- [x] 实验记录、模型权重保存与报告导出
- [x] Flow Matching 二维分布实验
- [x] DDPM、VAE、GAN 与 RealNVP 基础实验
- [x] 字符级自回归模型与基础 LoRA 实验
- [x] 实时训练状态与任务控制
- [ ] 补充更多模型原理交互与可视化讲解
- [ ] 扩展实验评估指标与可复现性工具
- [ ] 完善跨平台安装与部署文档
- [ ] 扩展 Transformer、SFT、PPO、GRPO 等实验模块
- [ ] 研究安全的远程计算与云端部署方案

## Contributing

欢迎通过 GitHub Issues 反馈 Bug、提出实验设计建议，或提交 Pull Request。

建议在提交较大改动前先创建 Issue，说明希望解决的问题、相关模型或实验原理、预期交互与结果，以及可能影响的模块。

## License

当前仓库尚未声明开源许可证。在正式添加 LICENSE 文件之前，代码的公开可见不等于授予他人任意使用、修改或分发的许可。
