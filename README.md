# 实时物体识别系统

基于YOLO11和PyQt5的实时物体识别桌面应用程序

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15%2B-green.svg)
![YOLO](https://img.shields.io/badge/YOLO-11-orange.svg)

## 🎆 项目简介

这是一个功能完整的实时物体识别桌面应用程序，使用最新的YOLO11模型进行物体检测，通过PyQt5提供友好的图形用户界面。应用程序能够调用摄像头进行实时视频流处理，并在界面上实时显示检测结果。

### ✨ 核心特性

- **实时物体识别**: 使用YOLO11模型对摄像头视频流进行实时物体检测
- **可视化界面**: 基于PyQt5的现代化GUI，实时显示棆测结果和边界框
- **智能标签定位**: 自适应标签位置，避免识别框遮挡
- **模型管理**: 支持自定义模型上传、验证和管理
- **模块化架构**: 清晰的代码结构，各功能模块职责分明
- **高性能处理**: 多线程架构，支持视频显示与识别频率分离
- **灵活配置**: 支持检测阈值、模型参数等运行时调整
- **持久化显示**: 识别框保持显示直到下一次识别结果到达

## 🛠️ 技术栈

| 类别 | 技术 | 版本 | 说明 |
|------|-----|------|------|
| **编程语言** | Python | 3.8+ | 主要开发语言 |
| **深度学习** | PyTorch | 2.0+ | 深度学习框架 |
| **目标检测** | YOLO11 | 8.0+ | Ultralytics官方模型 |
| **GUI框架** | PyQt5 | 5.15+ | 桌面应用界面 |
| **计算机视觉** | OpenCV | 4.8+ | 图像处理与视频捕获 |
| **包管理** | Poetry | 1.4+ | 依赖管理和虚拟环境 |
| **开发环境** | Qoder IDE | 0.2+ | 专业开发环境 |
| **测试框架** | Pytest | 7.0+ | 单元测试和集成测试 |
| **代码质量** | Black/Flake8 | - | 代码格式化和检查 |

## 💯 项目结构

```
real-time-detect/
├── main.py                     # 主程序入口
├── pyproject.toml              # Poetry项目配置
├── requirements.txt            # 传统依赖文件
├── README.md                   # 项目说明
├── .gitignore                  # Git忽略规则
├── .qoder/
│   └── config.json            # Qoder开发环境配置
├── config/                     # 配置文件目录
│   └── models.json            # 模型配置文件
├── gui/                       # GUI模块
│   ├── __init__.py
│   ├── main_window.py         # 主窗口类
│   └── components.py          # 界面组件
├── yolo_engine/               # YOLO推理模块
│   ├── __init__.py
│   ├── detector.py            # 模型加载与推理
│   └── models.py              # 模型定义
├── video_engine/              # 视频处理模块
│   ├── __init__.py
│   ├── camera_stream.py       # 摄像头控制与帧处理
│   └── video_processor.py     # 视频流处理
├── utils/                     # 通用工具模块
│   ├── model_manager.py       # 模型管理器
│   └── model_validator.py     # 模型验证器
└── tests/                     # 测试目录
    ├── __init__.py
    ├── config.py              # 测试配置
    ├── run_tests.py           # 测试运行器
    ├── unit_tests/            # 单元测试
    │   ├── test_detector.py
    │   ├── test_camera_stream.py
    │   └── test_main_window.py
    ├── integration_tests/     # 集成测试
    │   ├── test_gui_integration.py
    │   └── test_system_flow.py
    └── functional_tests/      # 功能测试
        └── test_end_to_end.py
```

## 模块说明

### 1. YOLO推理模块 (`yolo_engine/`)
- **detector.py**: YOLO11模型的加载、推理和结果后处理
- 支持自动模型下载和加载
- 提供检测结果可视化功能
- 支持置信度和IoU阈值调整

### 2. 视频处理模块 (`video_engine/`)
- **camera_stream.py**: 摄像头控制和视频流处理
- 支持多种摄像头设备
- 提供帧预处理和尺寸调整
- 线程安全的视频流管理

### 3. GUI模块 (`gui/`)
- **main_window.py**: 基于PyQt5的主窗口界面
- 实时视频显示区域
- 检测结果展示面板
- 系统控制和配置界面

## 📝 快速开始

### 1. 环境要求

| 项目 | 最低要求 | 推荐配置 |
|------|----------|----------|
| **Python** | 3.8+ | 3.10+ |
| **内存** | 8GB RAM | 16GB RAM |
| **存储** | 2GB 可用空间 | 5GB 可用空间 |
| **GPU** | 可选 | NVIDIA GTX 1060+ |
| **摄像头** | USB 2.0 | USB 3.0 HD |
| **操作系统** | Windows 10+ | Windows 11 |

### 2. ⚙️ 自动环境设置（推荐）

项目提供了自动化设置脚本，一键完成环境配置：

```bash
# 运行自动设置脚本
python setup_environment.py
```

该脚本会自动完成以下操作：
- ✅ 检查并安装 Poetry（如果需要）
- ✅ 创建名为 'detect' 的 Conda 虚拟环境
- ✅ 在虚拟环境中安装所有项目依赖
- ✅ 创建环境激活脚本

### 3. 🔧 手动环境设置

如果自动设置失败，可以手动执行以下步骤：

#### 3.1 创建 Conda 虚拟环境
```bash
# 创建虚拟环境
conda create -n detect python=3.10 -y

# 激活环境
conda activate detect
```

#### 3.2 安装 Poetry（如果未安装）
```bash
# Windows
powershell -Command "(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -"

# Linux/Mac
curl -sSL https://install.python-poetry.org | python3 -
```

#### 3.3 安装项目依赖
```bash
# 安装所有依赖（包括开发依赖）
poetry install --with dev

# 或者只安装生产依赖
poetry install
```

### 4. 🎆 运行应用

```bash
# 确保激活了 detect 环境
conda activate detect

# 运行主程序
poetry run python main.py

# 或者进入 Poetry shell 后运行
poetry shell
python main.py
```

### 5. ✨ 测试安装

```bash
# 运行完整测试套件
poetry run python tests/run_tests.py

# 运行单元测试
poetry run pytest tests/unit_tests/ -v

# 测试YOLO检测器
poetry run python yolo_engine/detector.py

# 测试摄像头功能
poetry run python video_engine/camera_stream.py
```

## 📚 开发指南

### 🚀 开发环境配置

项目已经为 **Qoder IDE** 配置了完整的开发环境，包括：

- ⚙️ **一键运行和调试**: 内置多种启动配置
- 🎨 **代码格式化**: Black + isort 自动格式化
- 🔍 **代码检查**: Flake8 + Pylint + MyPy 质量检查
- 🧪 **模块化测试**: 分类测试和构建命令
- 💻 **智能提示**: Python + PyQt5 + YOLO 代码补全

### 📦 包管理优势

本项目使用 **Poetry** 进行依赖管理，具有以下优势：

- 🔒 **自动依赖解析和锁定**: 确保环境一致性
- 🌐 **虚拟环境管理**: 隔离项目依赖
- 🚀 **简化的包发布流程**: 现代化项目管理
- 📝 **现代化配置文件**: pyproject.toml 统一配置

### 💻 常用 Poetry 命令

| 功能 | 命令 | 说明 |
|------|------|------|
| **添加依赖** | `poetry add package_name` | 添加生产依赖 |
| **添加开发依赖** | `poetry add --group dev package_name` | 添加开发依赖 |
| **移除依赖** | `poetry remove package_name` | 移除指定包 |
| **更新依赖** | `poetry update` | 更新所有依赖 |
| **查看依赖树** | `poetry show --tree` | 显示依赖关系 |
| **导出 requirements** | `poetry export -f requirements.txt --output requirements.txt` | 传统格式导出 |

### 🌐 虚拟环境管理

```bash
# 激活 Conda 环境
conda activate detect

# 进入 Poetry shell
poetry shell

# 查看虚拟环境信息
poetry env info

# 查看虚拟环境路径
poetry env list
```

### 🎨 代码质量保障

项目集成了多种代码质量工具：

#### 代码格式化
- **Black**: 自动代码格式化（行长度 88）
- **isort**: import语句排序和分组

#### 代码检查
- **Flake8**: 代码风格检查
- **Pylint**: 代码质量分析
- **MyPy**: 静态类型检查

#### 测试框架
- **Pytest**: 单元测试框架
- **Coverage**: 测试覆盖率分析### 🛠️ 可用的开发命令

项目配置了丰富的开发命令，可通过 Qoder 或命令行使用：

| 类别 | 命令 | 说明 |
|------|------|------|
| **运行** | `run` | 启动实时物体识别应用 |
| **测试** | `test` | 运行完整测试套件 |
| **测试** | `test-unit` | 运行单元测试 |
| **测试** | `test-integration` | 运行集成测试 |
| **测试** | `test-coverage` | 运行测试并生成覆盖率报告 |
| **代码质量** | `lint` | 代码风格检查 |
| **代码质量** | `format` | 代码格式化 |
| **代码质量** | `type-check` | 类型检查 |
| **工具** | `clean` | 清理缓存和构建文件 |

### 📝 配置说明

#### YOLO模型配置
- **默认模型**: YOLO11n（轻量级版本，~6MB）
- **支持自定义模型**: 支持.pt格式模型上传
- **置信度阈值**: 0.5（可调整）
- **IoU阈值**: 0.45（可调整）
- **最大检测数**: 300

#### 显示配置
- **窗口尺寸**: 1400x900
- **视频显示区域**: 800x600
- **视频显示帧率**: 30 FPS（可保持流畅）
- **AI识别频率**: 1 FPS（可调整，节省计算资源）
- **边界框颜色**: 绿色
- **文字颜色**: 白色

## 系统要求

### 最低配置
- CPU: Intel i5 或 AMD Ryzen 5
- 内存: 8GB RAM
- 存储: 2GB可用空间
- 摄像头: USB 2.0或更高

### 推荐配置
- CPU: Intel i7 或 AMD Ryzen 7
- 内存: 16GB RAM
- GPU: NVIDIA GTX 1060 或更高（支持CUDA）
- 存储: 5GB可用空间（包含模型文件）
- 摄像头: USB 3.0高清摄像头

## 贡献指南

1. Fork本项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 许可证

本项目采用MIT许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 🎆 更新日志

### v1.0.0 (2025-09-19)
- 🎉 **项目初始化**
  - ✨ 基础项目结构搭建
  - 🚀 YOLO11模型集成
  - 💻 PyQt5 GUI界面实现
  - 📹 摄像头实时流处理
  - 🔧 Qoder开发环境配置

### v1.1.0 (当前版本)
- ✨ **新增特性**
  - 🎨 智能标签定位：自适应标签位置，避免识别框遮挡
  - 📎 持久化显示：识别框保持显示直到下次识别更新
  - 🚀 性能优化：视频显示与AI识别频率分离
  - 📦 模型管理：支持自定义模型上传和验证
  - ⚡ 窗口优先启动：模型延迟加载，提升启动体验

- 🔧 **技术改进**
  - 🧪 多线程优化：视频处理与界面更新分离
  - 📝 模块化设计：增加utils和config模块
  - 🧹 代码质量：集成Black, Flake8, MyPy等工具
  - 🧪 测试体系：完整的单元/集成/功能测试

## ❓ 常见问题

### Q: 摄像头无法启动怎么办？
A: 请检查以下项目：
- 🔒 摄像头权限设置
- 🚫 确保没有其他应用占用摄像头
- 🔌 检查USB连接和驱动
- 🔄 尝试重新插拔摄像头

### Q: 检测速度很慢怎么办？
A: 可以尝试以下方法：
- 💪 使用支持CUDA的GPU
- 📉 降低识别频率（默认1FPS）
- 📏 降低视频输入分辨率
- 🎢 关闭不必要的后台程序

### Q: 如何更换其他YOLO模型？
A: 支持以下方式：
- 📦 直接上传.pt格式的自定义模型
- ⚙️ 修改`config/models.json`文件
- 🔄 重启应用程序自动加载新模型

### Q: 识别框为什么会闪烁？
A: 新版本已修复该问题：
- ✨ 实现了持久化显示逻辑
- 📏 识别框保持显示直到下次识别更新
- 🎨 智能标签定位避免遮挡置，确保没有其他应用占用摄像头。

### Q: 检测速度很慢怎么办？
A: 建议使用支持CUDA的GPU，或者降低输入分辨率。

### Q: 如何更换其他YOLO模型？
A: 修改配置文件中的`defaultModel`参数，支持YOLOv8、YOLO11等。

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交Issue
- 发送邮件
- 参与讨论

---

**享受实时物体识别的乐趣！** 🚀