# -*- coding: utf-8 -*-
"""
自定义模型上传功能测试脚本
测试模型管理器和验证器的完整功能
"""

import os
import sys
import shutil
from pathlib import Path

# 添加项目根目录到sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from utils.model_manager import ModelManager
from utils.model_validator import ModelValidator


def test_model_manager():
    """测试模型管理器功能"""
    print("=== 模型管理器功能测试 ===\n")
    
    try:
        # 创建模型管理器
        manager = ModelManager()
        
        print("1. 显示当前自定义模型:")
        custom_models = manager.get_custom_models()
        print(f"   当前自定义模型数量: {len(custom_models)}")
        
        for model in custom_models:
            print(f"   - {model['key']}: {model['name']} ({model['size']})")
        
        # 测试文件验证
        print("\n2. 测试文件验证:")
        
        # 测试不存在的文件
        print("   测试不存在的文件:")
        result = manager.validate_model_file("nonexistent_model.pt")
        print(f"   验证结果: {result['valid']}")
        if not result['valid']:
            print(f"   错误信息: {result['error']}")
        
        # 查找现有的模型文件进行测试
        test_files = [
            "yolo11n.pt",
            os.path.join("models", "yolo11n.pt"),
            "simple_test.py"  # 错误格式文件测试
        ]
        
        for test_file in test_files:
            if os.path.exists(test_file):
                print(f"\n   测试文件: {test_file}")
                result = manager.validate_model_file(test_file)
                print(f"   验证结果: {result['valid']}")
                if result['valid']:
                    print(f"   文件信息: {result['file_info']}")
                else:
                    print(f"   错误信息: {result['error']}")
        
        # 测试模型上传（使用现有的yolo11n.pt）
        yolo_model_path = None
        for path in ["yolo11n.pt", os.path.join("models", "yolo11n.pt")]:
            if os.path.exists(path):
                yolo_model_path = path
                break
        
        if yolo_model_path:
            print(f"\n3. 测试模型上传功能（使用 {yolo_model_path}）:")
            
            # 创建测试副本
            test_model_path = "test_upload_model.pt"
            shutil.copy2(yolo_model_path, test_model_path)
            
            try:
                upload_result = manager.upload_model(
                    test_model_path,
                    "测试上传模型",
                    "这是一个测试上传的YOLO11模型"
                )
                
                print(f"   上传结果: {upload_result['success']}")
                print(f"   消息: {upload_result['message']}")
                
                if upload_result['success']:
                    print(f"   模型键: {upload_result['model_key']}")
                    print(f"   模型信息: {upload_result['model_info']}")
                    
                    # 测试删除功能
                    print(f"\n4. 测试模型删除功能:")
                    delete_result = manager.delete_custom_model(upload_result['model_key'])
                    print(f"   删除结果: {delete_result['success']}")
                    print(f"   消息: {delete_result['message']}")
                
            finally:
                # 清理测试文件
                if os.path.exists(test_model_path):
                    os.remove(test_model_path)
        else:
            print("\n3. 跳过上传测试（未找到yolo11n.pt文件）")
        
        print("\n=== 模型管理器测试完成 ===")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


def test_model_validator():
    """测试模型验证器功能"""
    print("\n=== 模型验证器功能测试 ===\n")
    
    try:
        validator = ModelValidator()
        
        print("1. 测试深度验证功能:")
        
        # 查找模型文件进行测试
        test_models = [
            "yolo11n.pt",
            os.path.join("models", "yolo11n.pt"),
            "nonexistent_model.pt"  # 不存在的文件
        ]
        
        for model_path in test_models:
            print(f"\n   测试模型: {model_path}")
            result = validator.validate_model_deep(model_path)
            
            print(f"   验证结果: {result['valid']}")
            
            if result['model_info']:
                print(f"   模型信息:")
                for key, value in result['model_info'].items():
                    if key == 'class_names' and isinstance(value, list):
                        print(f"     {key}: {len(value)} 个类别")
                    else:
                        print(f"     {key}: {value}")
            
            if result['compatibility']:
                print(f"   兼容性:")
                for key, value in result['compatibility'].items():
                    print(f"     {key}: {value}")
            
            if result['warnings']:
                print(f"   警告: {result['warnings']}")
            
            if result['errors']:
                print(f"   错误: {result['errors']}")
            
            # 性能估算
            if result['valid'] and result['model_info']:
                performance = validator.estimate_model_performance(result['model_info'])
                print(f"   性能估算:")
                for key, value in performance.items():
                    print(f"     {key}: {value}")
        
        print("\n=== 模型验证器测试完成 ===")
        
    except Exception as e:
        print(f"验证器测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


def test_integration():
    """集成测试"""
    print("\n=== 集成测试 ===\n")
    
    try:
        # 测试目录结构
        print("1. 检查目录结构:")
        required_dirs = ["models", "models/custom", "config", "utils"]
        
        for dir_path in required_dirs:
            if os.path.exists(dir_path):
                print(f"   ✓ {dir_path} 存在")
            else:
                print(f"   ✗ {dir_path} 不存在")
                os.makedirs(dir_path, exist_ok=True)
                print(f"   已创建目录: {dir_path}")
        
        # 测试配置文件
        print("\n2. 检查配置文件:")
        config_files = ["config/models.json"]
        
        for config_file in config_files:
            if os.path.exists(config_file):
                print(f"   ✓ {config_file} 存在")
                try:
                    import json
                    with open(config_file, 'r', encoding='utf-8') as f:
                        config = json.load(f)
                    print(f"   配置文件格式正确，包含 {len(config.get('yolo_models', {}))} 个模型")
                except Exception as e:
                    print(f"   ✗ 配置文件格式错误: {e}")
            else:
                print(f"   ✗ {config_file} 不存在")
        
        print("\n=== 集成测试完成 ===")
        
    except Exception as e:
        print(f"集成测试过程中出现错误: {e}")


def main():
    """主测试函数"""
    print("自定义模型上传功能完整测试")
    print("=" * 50)
    
    # 运行所有测试
    test_model_manager()
    test_model_validator()
    test_integration()
    
    print("\n" + "=" * 50)
    print("所有测试完成!")
    
    print("\n使用说明:")
    print("1. 在GUI中点击'模型上传'标签页")
    print("2. 点击'上传模型文件'按钮选择.pt/.onnx等模型文件")
    print("3. 填写模型名称和描述（可选）")
    print("4. 点击'上传'完成上传")
    print("5. 在'模型选择'标签页中可以看到上传的模型")
    print("6. 使用'管理自定义模型'按钮可以删除不需要的模型")


if __name__ == "__main__":
    main()