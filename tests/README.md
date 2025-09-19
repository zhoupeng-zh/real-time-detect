# 测试目录说明

本目录包含real-time-detect项目的所有测试文件，按照测试类型进行了分类整理。

## 目录结构

```
tests/
├── __init__.py                 # 测试包初始化文件
├── config.py                   # 测试配置文件
├── run_tests.py               # 测试运行器
├── README.md                  # 本说明文件
├── unit_tests/                # 单元测试
│   ├── __init__.py
│   ├── test_simple_detector.py   # 简单检测器测试
│   ├── test_detector.py          # YOLO检测器完整测试
│   └── test_video.py             # 视频处理模块测试
├── integration_tests/         # 集成测试
│   ├── __init__.py
│   ├── test_model_switching.py   # 模型切换功能测试
│   └── test_custom_model_upload.py # 自定义模型上传测试
├── functional_tests/          # 功能测试
│   ├── __init__.py
│   └── test_model_info_fix.py    # 模型信息显示功能测试
├── resources/                 # 测试资源（自动创建）
│   ├── images/               # 测试图片
│   └── models/               # 测试模型
└── output/                   # 测试输出（自动创建）
    ├── results/              # 测试结果
    └── reports/              # 测试报告
```

## 测试分类

### 单元测试 (unit_tests/)
测试各个独立模块的功能，不依赖其他模块：
- `test_simple_detector.py`: 基础YOLO检测器功能测试
- `test_detector.py`: 完整的检测器功能测试，包括错误处理和性能测试
- `test_video.py`: 摄像头和视频流处理测试

### 集成测试 (integration_tests/)
测试多个模块协同工作的功能：
- `test_model_switching.py`: 模型切换功能的完整流程测试
- `test_custom_model_upload.py`: 自定义模型上传和管理功能测试

### 功能测试 (functional_tests/)
测试完整的业务功能流程：
- `test_model_info_fix.py`: 系统信息显示功能的端到端测试

## 运行测试

### 运行所有测试
```bash
cd tests
python run_tests.py
```

### 运行特定类型的测试
```bash
# 只运行单元测试
python run_tests.py unit

# 只运行集成测试
python run_tests.py integration

# 只运行功能测试
python run_tests.py functional
```

### 运行单个测试文件
```bash
# 运行单个单元测试
python unit_tests/test_simple_detector.py

# 运行单个集成测试
python integration_tests/test_model_switching.py
```

## 测试配置

测试配置在 `config.py` 中定义，包括：
- 测试路径配置
- 测试环境设置
- 测试模式配置（quick/standard/full）
- 测试报告配置

### 测试模式
- **quick**: 快速测试，只运行核心功能
- **standard**: 标准测试，运行所有单元测试和集成测试（默认）
- **full**: 完整测试，包括功能测试和性能测试

## 环境要求

在运行测试之前，请确保：
1. 已安装所有项目依赖 (`pip install -r requirements.txt`)
2. 项目的核心模块 (yolo_engine, video_engine, gui, utils) 存在
3. Python路径包含项目根目录

## 测试最佳实践

1. **单元测试**: 每个测试应该独立，不依赖外部状态
2. **集成测试**: 测试模块间的交互，确保接口正确
3. **功能测试**: 从用户角度测试完整的业务流程
4. **测试命名**: 使用描述性的测试函数名
5. **清理资源**: 测试后清理临时文件和资源

## 添加新测试

当添加新功能时，请：
1. 为新模块创建对应的单元测试
2. 如果涉及多模块交互，添加集成测试
3. 对用户可见的功能，添加功能测试
4. 更新本README文件

## 故障排除

### 常见问题

1. **导入错误**: 检查Python路径是否包含项目根目录
2. **模型加载失败**: 确保models目录存在且包含所需模型文件
3. **摄像头测试失败**: 某些测试需要摄像头硬件，无摄像头时会跳过
4. **GPU相关错误**: 如无GPU，系统会自动使用CPU模式

### 调试测试

要调试特定测试，可以：
1. 直接运行单个测试文件查看详细输出
2. 在测试代码中添加print语句
3. 使用Python调试器 (pdb) 设置断点

## 贡献指南

提交代码时请：
1. 确保所有相关测试通过
2. 为新功能添加相应测试
3. 更新测试文档