#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的YOLO检测器测试
"""

import sys
import os
import cv2
import numpy as np

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

try:
    from yolo_engine.detector import YOLODetector
    print("✅ 成功导入YOLODetector")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

def simple_test():
    """简单测试"""
    print("\n开始简单测试...")
    
    try:
        # 创建检测器（使用较小的模型）
        print("1. 创建YOLO检测器...")
        detector = YOLODetector(model_path="yolo11n.pt", confidence_threshold=0.5)
        print("   ✅ 检测器创建成功")
        
        # 获取模型信息
        print("2. 获取模型信息...")
        info = detector.get_model_info()
        print(f"   模型路径: {info['model_path']}")
        print(f"   设备: {info['device']}")
        print(f"   已加载: {info['is_loaded']}")
        print(f"   类别数: {info['total_classes']}")
        
        # 创建测试图像
        print("3. 创建测试图像...")
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        print(f"   图像尺寸: {test_image.shape}")
        
        # 执行检测
        print("4. 执行检测...")
        detections = detector.detect(test_image)
        print(f"   检测到 {len(detections)} 个物体")
        
        # 如果有检测结果，显示详情
        if detections:
            print("   检测详情:")
            for i, det in enumerate(detections[:3]):  # 只显示前3个
                print(f"     {i+1}. {det['class']} (置信度: {det['confidence']:.3f})")
        
        print("✅ 简单测试完成！")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("YOLO检测器简单测试")
    print("=" * 40)
    
    success = simple_test()
    
    if success:
        print("\n🎉 所有测试通过！检测器工作正常。")
    else:
        print("\n💥 测试失败，请检查问题。")