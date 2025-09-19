# -*- coding: utf-8 -*-
"""
测试配置文件
定义项目测试的配置和设置
"""

import os
from pathlib import Path

# 项目路径配置
PROJECT_ROOT = Path(__file__).parent.parent
TEST_ROOT = Path(__file__).parent

# 测试目录配置
UNIT_TEST_DIR = TEST_ROOT / "unit_tests"
INTEGRATION_TEST_DIR = TEST_ROOT / "integration_tests"
FUNCTIONAL_TEST_DIR = TEST_ROOT / "functional_tests"

# 测试资源配置
TEST_RESOURCES_DIR = TEST_ROOT / "resources"
TEST_IMAGES_DIR = TEST_RESOURCES_DIR / "images"
TEST_MODELS_DIR = TEST_RESOURCES_DIR / "models"

# 测试输出配置
TEST_OUTPUT_DIR = TEST_ROOT / "output"
TEST_RESULTS_DIR = TEST_OUTPUT_DIR / "results"
TEST_REPORTS_DIR = TEST_OUTPUT_DIR / "reports"

# 确保测试目录存在
for directory in [TEST_RESOURCES_DIR, TEST_IMAGES_DIR, TEST_MODELS_DIR, 
                  TEST_OUTPUT_DIR, TEST_RESULTS_DIR, TEST_REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# 测试环境配置
TEST_CONFIG = {
    "default_model": "yolo11n.pt",
    "test_image_size": (640, 640),
    "test_timeout": 30,  # 秒
    "camera_test_enabled": True,
    "gpu_test_enabled": True,
    "performance_test_enabled": False,
    "cleanup_after_test": True
}

# 测试模式配置
TEST_MODES = {
    "quick": {
        "description": "快速测试，只运行核心功能",
        "includes": ["unit_tests/test_simple_detector.py"],
        "timeout": 10
    },
    "standard": {
        "description": "标准测试，运行所有单元测试和集成测试",
        "includes": ["unit_tests/*", "integration_tests/*"],
        "timeout": 30
    },
    "full": {
        "description": "完整测试，包括功能测试和性能测试",
        "includes": ["unit_tests/*", "integration_tests/*", "functional_tests/*"],
        "timeout": 60
    }
}

# 测试报告配置
REPORT_CONFIG = {
    "generate_html": True,
    "generate_json": True,
    "include_coverage": False,
    "include_performance": False,
    "output_dir": TEST_REPORTS_DIR
}

def get_test_config():
    """获取测试配置"""
    return TEST_CONFIG.copy()

def get_test_mode_config(mode="standard"):
    """获取指定模式的测试配置"""
    return TEST_MODES.get(mode, TEST_MODES["standard"]).copy()

def get_report_config():
    """获取报告配置"""
    return REPORT_CONFIG.copy()

# 环境检查函数
def check_test_environment():
    """检查测试环境是否就绪"""
    issues = []
    
    # 检查项目根目录
    if not PROJECT_ROOT.exists():
        issues.append(f"项目根目录不存在: {PROJECT_ROOT}")
    
    # 检查核心模块
    core_modules = ["yolo_engine", "video_engine", "gui", "utils"]
    for module in core_modules:
        module_path = PROJECT_ROOT / module
        if not module_path.exists():
            issues.append(f"核心模块不存在: {module}")
    
    # 检查Python路径
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    
    return len(issues) == 0, issues

if __name__ == "__main__":
    print("测试配置信息:")
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"测试根目录: {TEST_ROOT}")
    print(f"测试模式: {list(TEST_MODES.keys())}")
    
    # 环境检查
    is_ready, issues = check_test_environment()
    if is_ready:
        print("✅ 测试环境检查通过")
    else:
        print("❌ 测试环境检查失败:")
        for issue in issues:
            print(f"  - {issue}")