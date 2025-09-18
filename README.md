# 实时物体识别系统

基于YOLO11和PyQt5的实时物体识别桌面应用程序

## 项目简介

这是一个功能完整的实时物体识别桌面应用程序，使用最新的YOLO11模型进行物体检测，通过PyQt5提供友好的图形用户界面。应用程序能够调用摄像头进行实时视频流处理，并在界面上实时显示检测结果。

## 核心功能

- **实时物体识别**: 使用YOLO11模型对摄像头视频流进行实时物体检测
- **可视化界面**: 基于PyQt5的现代化GUI，实时显示检测结果和边界框
- **模块化架构**: 清晰的代码结构，各功能模块职责分明
- **高性能处理**: 多线程架构，支持30FPS实时检测
- **灵活配置**: 支持检测阈值、模型参数等运行时调整

## 技术栈

- **编程语言**: Python 3.8+
- **深度学习框架**: PyTorch
- **物体识别模型**: YOLO11 (Ultralytics)
- **GUI框架**: PyQt5
- **计算机视觉**: OpenCV
- **开发环境**: Qoder IDE

## 项目结构

```
real-time-detect/
├── main.py                     # 主程序入口
├── requirements.txt            # 项目依赖
├── README.md                   # 项目说明
├── .qoder/
│   └── config.json            # Qoder开发环境配置
├── gui/                       # GUI模块
│   ├── __init__.py
│   └── main_window.py         # 主窗口类
├── yolo_engine/               # YOLO推理模块
│   ├── __init__.py
│   └── detector.py            # 模型加载与推理
└── video_engine/              # 视频处理模块
    ├── __init__.py
    └── camera_stream.py       # 摄像头控制与帧处理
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

## 快速开始

### 1. 环境要求
- Python 3.8 或更高版本
- 支持CUDA的GPU（可选，提升性能）
- 摄像头设备

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 运行应用
```bash
python main.py
```

### 4. 使用说明
1. 点击"开始检测"启动摄像头
2. 系统将自动下载YOLO11模型（首次运行）
3. 在视频窗口中查看实时检测结果
4. 在右侧面板查看详细检测信息
5. 点击"停止检测"结束检测

## 开发指南

### 使用Qoder开发环境
项目已配置Qoder开发环境，支持以下功能：
- 一键运行和调试
- 代码格式化和质量检查
- 模块化测试和构建
- 预训练模型下载

### 可用的开发命令
- `run`: 启动实时物体识别应用
- `test-models`: 测试YOLO模型模块
- `test-video`: 测试视频处理模块
- `download-model`: 下载YOLO预训练模型
- `format`: 代码格式化
- `lint`: 代码质量检查

## 配置说明

### YOLO模型配置
- 默认模型: YOLO11n（轻量级版本）
- 置信度阈值: 0.5
- IoU阈值: 0.45
- 最大检测数: 300

### 显示配置
- 窗口尺寸: 1280x720
- 目标帧率: 30 FPS
- 边界框颜色: 绿色
- 文字颜色: 白色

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

## 更新日志

### v1.0.0 (2025-09-18)
- 🎉 项目初始化
- ✨ 基础项目结构搭建
- 🚀 YOLO11模型集成
- 💻 PyQt5 GUI界面实现
- 📹 摄像头实时流处理
- 🔧 Qoder开发环境配置

## 常见问题

### Q: 摄像头无法启动怎么办？
A: 请检查摄像头权限设置，确保没有其他应用占用摄像头。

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