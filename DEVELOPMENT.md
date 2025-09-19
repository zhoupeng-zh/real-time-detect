# 开发指南

## 🏗️ 项目架构

### 目录结构详解

```
real-time-detect/
├── 📁 gui/                    # GUI模块
│   ├── main_window.py         # 主窗口(1200+ 行)
│   ├── components.py          # 界面组件
│   └── __init__.py
├── 📁 yolo_engine/           # YOLO推理引擎
│   ├── detector.py           # 核心检测器(900+ 行)
│   ├── models.py             # 模型定义
│   └── __init__.py
├── 📁 video_engine/          # 视频处理引擎
│   ├── camera_stream.py      # 摄像头流处理
│   ├── video_processor.py    # 视频帧处理
│   └── __init__.py
├── 📁 utils/                 # 工具模块
│   ├── model_manager.py      # 模型管理器(500+ 行)
│   ├── model_validator.py    # 模型验证器(400+ 行)
│   └── __init__.py
├── 📁 config/                # 配置模块
│   └── models.json           # 模型配置文件
├── 📁 tests/                 # 测试模块
│   ├── unit_tests/           # 单元测试
│   ├── integration_tests/    # 集成测试
│   ├── functional_tests/     # 功能测试
│   ├── config.py            # 测试配置
│   └── run_tests.py         # 测试运行器
└── 📁 .qoder/               # 开发环境配置
    └── config.json          # Qoder IDE配置
```

### 核心组件交互图

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   MainWindow    │◄──►│VideoProcessing  │◄──►│  YOLODetector   │
│   (GUI Layer)   │    │    Thread       │    │  (AI Layer)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   ModelManager  │    │  CameraStream   │    │  ModelValidator │
│    (Utils)      │    │ (Video Layer)   │    │    (Utils)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🔧 开发环境配置

### 1. Qoder IDE 配置

项目已预配置Qoder IDE环境，包含：

#### 任务配置 (Tasks)
- `run`: 启动应用程序
- `test-*`: 各类测试命令
- `format`: 代码格式化
- `lint`: 代码检查
- `clean`: 清理缓存

#### 调试配置 (Launch)
- Python调试器配置
- 多模块独立调试
- 环境变量设置

#### 代码质量工具
- **Black**: 代码格式化 (88字符行长)
- **isort**: import排序
- **Flake8**: 代码风格检查
- **Pylint**: 代码质量分析
- **MyPy**: 静态类型检查

### 2. Poetry 依赖管理

#### 生产依赖
```toml
ultralytics = "^8.0.0"      # YOLO11模型
opencv-python = "^4.8.0"    # 计算机视觉
PyQt5 = "^5.15.0"          # GUI框架
torch = ">=2.0.0"          # 深度学习框架
numpy = "^1.21.0"          # 数值计算
```

#### 开发依赖
```toml
pytest = "^7.0.0"          # 测试框架
black = "^22.0.0"          # 代码格式化
flake8 = "^5.0.0"          # 代码检查
mypy = "^1.0.0"            # 类型检查
```

### 3. 测试框架

#### 测试结构
```
tests/
├── unit_tests/           # 单元测试
│   ├── test_detector.py
│   ├── test_camera_stream.py
│   └── test_main_window.py
├── integration_tests/    # 集成测试
│   ├── test_gui_integration.py
│   └── test_system_flow.py
└── functional_tests/     # 功能测试
    └── test_end_to_end.py
```

#### 测试配置
```python
# tests/config.py
TEST_CONFIG = {
    "test_model": "yolo11n.pt",
    "test_image_path": "test_data/sample.jpg",
    "mock_camera": True,
    "timeout": 30
}
```

## 🚀 开发工作流

### 1. 新功能开发

#### 步骤流程
```bash
# 1. 创建功能分支
git checkout -b feature/new-feature

# 2. 激活开发环境
conda activate detect
poetry shell

# 3. 开发过程中持续测试
poetry run pytest tests/unit_tests/ -v

# 4. 代码质量检查
poetry run black .
poetry run flake8
poetry run mypy yolo_engine/ video_engine/ gui/

# 5. 完整测试
poetry run pytest --cov

# 6. 提交代码
git add .
git commit -m "feat: 添加新功能"
git push origin feature/new-feature
```

### 2. 模块开发规范

#### GUI模块开发
```python
# gui/new_component.py
from PyQt5.QtWidgets import QWidget, QVBoxLayout
from PyQt5.QtCore import pyqtSignal

class NewComponent(QWidget):
    """新组件类
    
    Args:
        parent: 父组件
        
    Signals:
        data_changed: 数据变化信号
    """
    data_changed = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
        
    def setup_ui(self):
        """设置用户界面"""
        layout = QVBoxLayout()
        self.setLayout(layout)
```

#### YOLO模块开发
```python
# yolo_engine/new_detector.py
from typing import List, Dict, Optional
import numpy as np

class NewDetector:
    """新检测器类
    
    Args:
        model_path: 模型文件路径
        config: 检测器配置
    """
    
    def __init__(self, model_path: str, config: Optional[Dict] = None):
        self.model_path = model_path
        self.config = config or {}
        
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """执行检测
        
        Args:
            frame: 输入图像帧
            
        Returns:
            检测结果列表
        """
        # 检测逻辑实现
        pass
```

### 3. 测试编写规范

#### 单元测试
```python
# tests/unit_tests/test_new_feature.py
import pytest
from unittest.mock import Mock, patch
from your_module import NewFeature

class TestNewFeature:
    """新功能单元测试"""
    
    @pytest.fixture
    def new_feature(self):
        """测试fixture"""
        return NewFeature()
    
    def test_basic_functionality(self, new_feature):
        """测试基本功能"""
        result = new_feature.process()
        assert result is not None
        
    @patch('your_module.external_dependency')
    def test_with_mock(self, mock_dependency, new_feature):
        """使用mock的测试"""
        mock_dependency.return_value = "mocked_result"
        result = new_feature.process_with_dependency()
        assert result == "expected_result"
```

#### 集成测试
```python
# tests/integration_tests/test_system_integration.py
import pytest
from gui.main_window import MainWindow
from yolo_engine.detector import YOLODetector

class TestSystemIntegration:
    """系统集成测试"""
    
    def test_gui_detector_integration(self):
        """测试GUI与检测器集成"""
        # 创建组件
        detector = YOLODetector("yolo11n.pt")
        window = MainWindow()
        
        # 集成测试逻辑
        assert detector.is_loaded
        assert window.video_thread is not None
```

## 📋 代码规范

### 1. Python代码风格

#### 命名规范
```python
# 类名：PascalCase
class VideoProcessor:
    pass

# 函数名和变量：snake_case
def process_video_frame():
    frame_count = 0

# 常量：UPPER_SNAKE_CASE
MAX_DETECTION_COUNT = 300

# 私有方法：下划线前缀
def _internal_method(self):
    pass
```

#### 类型注解
```python
from typing import List, Dict, Optional, Union

def detect_objects(
    frame: np.ndarray,
    confidence: float = 0.5,
    model_path: Optional[str] = None
) -> List[Dict[str, Union[int, str, float]]]:
    """检测图像中的物体
    
    Args:
        frame: 输入图像帧
        confidence: 置信度阈值
        model_path: 模型文件路径
        
    Returns:
        检测结果列表，包含类别、置信度、边界框等信息
    """
    pass
```

### 2. 文档字符串规范

#### 类文档
```python
class YOLODetector:
    """YOLO物体检测器
    
    该类封装了YOLO模型的加载、推理和结果处理功能。
    支持多种YOLO版本，提供简洁的API接口。
    
    Attributes:
        model_path (str): 模型文件路径
        confidence_threshold (float): 置信度阈值
        is_loaded (bool): 模型是否已加载
        
    Example:
        >>> detector = YOLODetector("yolo11n.pt")
        >>> results = detector.detect(frame)
        >>> print(f"检测到 {len(results)} 个物体")
    """
```

#### 方法文档
```python
def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """在图像上绘制检测结果
    
    该方法实现了智能标签定位和扩展边界框绘制，
    确保检测结果清晰可见且不被遮挡。
    
    Args:
        frame: 原始图像帧，BGR格式
        detections: 检测结果列表，每个元素包含：
            - class_id (int): 类别ID
            - class (str): 类别名称
            - confidence (float): 置信度
            - bbox (List[int]): 边界框坐标 [x1, y1, x2, y2]
            
    Returns:
        绘制了检测结果的图像，与输入格式相同
        
    Raises:
        ValueError: 当输入参数无效时
        
    Example:
        >>> annotated = detector.draw_detections(frame, detections)
        >>> cv2.imshow("Result", annotated)
    """
```

### 3. 错误处理规范

#### 异常处理
```python
def load_model(self, model_path: str) -> bool:
    """加载YOLO模型
    
    Args:
        model_path: 模型文件路径
        
    Returns:
        是否加载成功
        
    Raises:
        FileNotFoundError: 模型文件不存在
        ValueError: 模型格式不正确
        RuntimeError: 模型加载失败
    """
    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
            
        self.model = YOLO(model_path)
        logger.info(f"模型加载成功: {model_path}")
        return True
        
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        raise RuntimeError(f"无法加载模型: {e}") from e
```

## 🔍 调试技巧

### 1. 日志配置
```python
import logging
from loguru import logger

# 配置日志级别
logging.basicConfig(level=logging.INFO)

# 使用loguru进行结构化日志
logger.add("logs/app_{time}.log", rotation="1 day", retention="7 days")
logger.add("logs/error_{time}.log", level="ERROR", rotation="1 day")
```

### 2. 性能分析
```python
import time
import psutil
from functools import wraps

def performance_monitor(func):
    """性能监控装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        result = func(*args, **kwargs)
        
        end_time = time.time()
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        logger.info(f"{func.__name__} 执行时间: {end_time - start_time:.3f}s")
        logger.info(f"{func.__name__} 内存变化: {end_memory - start_memory:.1f}MB")
        
        return result
    return wrapper
```

### 3. GPU调试
```python
import torch

def check_gpu_status():
    """检查GPU状态"""
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(current_device)
        gpu_memory = torch.cuda.get_device_properties(current_device).total_memory
        
        logger.info(f"GPU可用: {gpu_count}个设备")
        logger.info(f"当前设备: {gpu_name}")
        logger.info(f"显存大小: {gpu_memory / 1024**3:.1f}GB")
    else:
        logger.warning("GPU不可用，使用CPU模式")
```

## 📦 构建和部署

### 1. 构建配置
```bash
# 安装构建依赖
poetry install --with dev

# 运行完整测试
poetry run pytest --cov --cov-report=html

# 代码质量检查
poetry run black --check .
poetry run flake8
poetry run mypy .

# 生成文档
poetry run sphinx-build -b html docs/ docs/_build/
```

### 2. 打包分发
```bash
# 使用Poetry构建
poetry build

# 生成requirements.txt
poetry export -f requirements.txt --output requirements.txt

# PyInstaller打包(可选)
poetry run pyinstaller --onefile --windowed main.py
```

### 3. 部署检查
```bash
# 依赖检查
poetry check

# 安全扫描
poetry run safety check

# 许可证检查
poetry run licensecheck
```

## 🤝 贡献指南

### 1. 提交规范
```
feat: 添加新功能
fix: 修复bug
docs: 更新文档
style: 代码格式调整
refactor: 代码重构
test: 添加测试
chore: 构建配置更新
```

### 2. Pull Request流程
1. Fork项目仓库
2. 创建功能分支
3. 提交代码变更
4. 编写测试用例
5. 更新相关文档
6. 创建Pull Request
7. 代码审查和合并

### 3. 问题报告
- 使用Issue模板
- 提供详细的复现步骤
- 包含系统环境信息
- 添加相关日志和截图