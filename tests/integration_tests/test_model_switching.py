# -*- coding: utf-8 -*-
"""
模型切换功能测试脚本
测试YOLO检测器的模型切换功能
"""

import os
import sys
import numpy as np

# 添加项目根目录到sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from yolo_engine.detector import YOLODetector


def test_model_switching():
    """测试模型切换功能"""
    print("=== YOLO模型切换功能测试 ===\n")
    
    try:
        # 创建检测器
        print("1. 初始化YOLO检测器...")
        detector = YOLODetector(model_path="yolo11n.pt")
        
        # 显示初始模型信息
        print("2. 初始模型信息:")
        current_info = detector.get_current_model_info()
        print(f"   模型键: {current_info['key']}")
        print(f"   模型路径: {current_info['path']}")
        print(f"   模型名称: {current_info['name']}")
        print(f"   加载状态: {current_info['is_loaded']}")
        
        # 显示可用模型
        print("\n3. 可用模型列表:")
        available_models = detector.get_available_models()
        for key, config in available_models.items():
            print(f"   {key}: {config['name']} - {config.get('description', '')}")
        
        # 创建测试图像
        print("\n4. 创建测试图像并进行初始检测...")
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # 初始检测
        detections1 = detector.detect(test_image)
        print(f"   初始检测结果: {len(detections1)} 个物体")
        
        # 测试模型切换
        print("\n5. 测试模型切换功能...")
        
        # 切换到不同的模型
        test_models = ['yolo11s', 'yolo11m'] 
        
        for model_key in test_models:
            if model_key in available_models:
                print(f"\n   尝试切换到模型: {model_key}")
                success = detector.switch_model(model_key)
                
                if success:
                    print(f"   ✓ 切换成功!")
                    
                    # 验证模型信息
                    new_info = detector.get_current_model_info()
                    print(f"   新模型键: {new_info['key']}")
                    print(f"   新模型路径: {new_info['path']}")
                    print(f"   新模型名称: {new_info['name']}")
                    
                    # 用新模型进行检测
                    detections2 = detector.detect(test_image)
                    print(f"   新模型检测结果: {len(detections2)} 个物体")
                    
                else:
                    print(f"   ✗ 切换失败!")
            else:
                print(f"   跳过不可用的模型: {model_key}")
        
        # 切换回原始模型
        print(f"\n6. 切换回原始模型: yolo11n")
        success = detector.switch_model('yolo11n')
        if success:
            print("   ✓ 成功切换回原始模型")
            final_info = detector.get_current_model_info()
            print(f"   最终模型: {final_info['name']}")
        else:
            print("   ✗ 切换回原始模型失败")
        
        # 测试无效模型切换
        print(f"\n7. 测试无效模型切换...")
        invalid_success = detector.switch_model('invalid_model')
        if not invalid_success:
            print("   ✓ 正确拒绝了无效模型")
        else:
            print("   ✗ 错误接受了无效模型")
        
        print("\n=== 模型切换功能测试完成 ===")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


def test_model_config_loading():
    """测试模型配置加载"""
    print("\n=== 模型配置加载测试 ===\n")
    
    try:
        # 测试默认配置路径
        print("1. 测试默认配置路径...")
        detector1 = YOLODetector()
        models1 = detector1.get_available_models()
        print(f"   加载的模型数量: {len(models1)}")
        
        # 测试指定配置路径
        config_path = "config/models.json"
        if os.path.exists(config_path):
            print(f"2. 测试指定配置路径: {config_path}")
            detector2 = YOLODetector(config_path=config_path)
            models2 = detector2.get_available_models()
            print(f"   加载的模型数量: {len(models2)}")
            
            # 比较两种方式加载的模型
            if models1.keys() == models2.keys():
                print("   ✓ 两种方式加载的模型一致")
            else:
                print("   ✗ 两种方式加载的模型不一致")
        else:
            print(f"2. 配置文件不存在: {config_path}")
        
        # 测试不存在的配置路径
        print("3. 测试不存在的配置路径...")
        detector3 = YOLODetector(config_path="nonexistent/config.json")
        models3 = detector3.get_available_models()
        print(f"   使用默认配置加载的模型数量: {len(models3)}")
        
        print("\n=== 模型配置加载测试完成 ===")
        
    except Exception as e:
        print(f"配置测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 运行模型切换测试
    test_model_switching()
    
    # 运行配置加载测试
    test_model_config_loading()
    
    print("\n所有测试完成!")