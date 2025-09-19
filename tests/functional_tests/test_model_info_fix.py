# -*- coding: utf-8 -*-
"""
系统信息显示功能测试脚本
测试修复后的get_current_model_info方法
"""

import os
import sys

# 添加项目根目录到sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from yolo_engine.detector import YOLODetector


def test_model_info():
    """测试模型信息获取功能"""
    print("=== 模型信息获取测试 ===\n")
    
    try:
        # 创建检测器
        print("1. 初始化YOLO检测器...")
        detector = YOLODetector(model_path="yolo11n.pt")
        
        # 测试get_current_model_info方法
        print("2. 测试get_current_model_info方法:")
        model_info = detector.get_current_model_info()
        
        print(f"   返回类型: {type(model_info)}")
        if model_info:
            print("   模型信息:")
            for key, value in model_info.items():
                print(f"     {key}: {value}")
        else:
            print("   ⚠️ 返回了None值")
        
        # 测试get_model_info方法
        print("\n3. 测试get_model_info方法:")
        model_info2 = detector.get_model_info()
        print(f"   返回类型: {type(model_info2)}")
        if model_info2:
            print("   模型详细信息:")
            for key, value in model_info2.items():
                if key == 'class_names':
                    print(f"     {key}: {len(value)} 个类别 (前3个: {value[:3]}...)")
                else:
                    print(f"     {key}: {value}")
        
        # 测试模型切换后的信息获取
        print("\n4. 测试模型切换后的信息获取:")
        available_models = detector.get_available_models()
        
        # 找一个不同的模型进行切换测试
        test_model = None
        for key in available_models.keys():
            if key != 'yolo11n':
                test_model = key
                break
        
        if test_model:
            print(f"   尝试切换到模型: {test_model}")
            switch_success = detector.switch_model(test_model)
            
            if switch_success:
                print("   ✓ 模型切换成功")
                new_model_info = detector.get_current_model_info()
                print(f"   新模型信息: {new_model_info}")
            else:
                print("   ✗ 模型切换失败")
        else:
            print("   跳过切换测试（只有一个可用模型）")
        
        print("\n=== 测试完成 ===")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_model_info()