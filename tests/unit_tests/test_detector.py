#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO检测器测试脚本
独立测试YOLO推理模块的功能
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from yolo_engine.detector import YOLODetector


def create_test_image(width=640, height=480, save_path="test_sample.jpg"):
    """
    创建一个测试图片，包含一些几何形状
    
    Args:
        width: 图片宽度
        height: 图片高度
        save_path: 保存路径
    
    Returns:
        创建的图片路径
    """
    # 创建白色背景
    image = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # 绘制一些几何形状，模拟可能被检测的物体
    # 绘制矩形（模拟书本、电脑等）
    cv2.rectangle(image, (50, 50), (200, 150), (0, 0, 255), -1)  # 红色矩形
    cv2.rectangle(image, (250, 100), (400, 200), (0, 255, 0), -1)  # 绿色矩形
    
    # 绘制圆形（模拟球类、盘子等）
    cv2.circle(image, (500, 300), 80, (255, 0, 0), -1)  # 蓝色圆形
    cv2.circle(image, (150, 350), 50, (0, 255, 255), -1)  # 黄色圆形
    
    # 添加一些噪声和纹理
    noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
    image = cv2.addWeighted(image, 0.9, noise, 0.1, 0)
    
    # 保存图片
    cv2.imwrite(save_path, image)
    print(f"已创建测试图片: {save_path}")
    return save_path


def test_basic_functionality():
    """测试基本功能"""
    print("=" * 60)
    print("测试1: 基本功能测试")
    print("=" * 60)
    
    try:
        # 创建检测器
        print("1. 初始化YOLO检测器...")
        detector = YOLODetector(model_path="yolo11n.pt", confidence_threshold=0.25)
        
        # 检查模型信息
        print("2. 获取模型信息...")
        info = detector.get_model_info()
        print(f"   模型路径: {info['model_path']}")
        print(f"   使用设备: {info['device']}")
        print(f"   模型已加载: {info['is_loaded']}")
        print(f"   支持类别数: {info['total_classes']}")
        print(f"   置信度阈值: {info['confidence_threshold']}")
        
        # 创建测试图像
        print("3. 创建测试图像...")
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # 执行检测
        print("4. 执行检测...")
        detections = detector.detect(test_image)
        print(f"   检测结果: 发现 {len(detections)} 个物体")
        
        # 测试阈值更新
        print("5. 测试阈值更新...")
        detector.update_thresholds(confidence=0.5, iou=0.45)
        print("   阈值更新成功")
        
        print("✅ 基本功能测试通过！\n")
        return True
        
    except Exception as e:
        print(f"❌ 基本功能测试失败: {e}")
        return False


def test_image_detection(image_path=None):
    """测试图像检测功能"""
    print("=" * 60)
    print("测试2: 图像检测测试")
    print("=" * 60)
    
    try:
        # 如果没有提供图片路径，创建一个测试图片
        if image_path is None or not os.path.exists(image_path):
            print("1. 创建测试图片...")
            image_path = create_test_image()
        
        # 读取图像
        print(f"2. 读取图像: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        print(f"   图像尺寸: {image.shape}")
        
        # 创建检测器
        print("3. 初始化检测器...")
        detector = YOLODetector(model_path="yolo11n.pt", confidence_threshold=0.25)
        
        # 执行检测
        print("4. 执行检测...")
        detections = detector.detect(image)
        
        # 显示检测结果
        print(f"5. 检测结果: 发现 {len(detections)} 个物体")
        for i, detection in enumerate(detections):
            print(f"   物体 {i+1}:")
            print(f"     类别: {detection['class']} (置信度: {detection['confidence']:.3f})")
            print(f"     边界框: {detection['bbox']}")
            print(f"     面积: {detection['area']}")
        
        # 绘制并保存结果
        if detections:
            print("6. 绘制检测结果...")
            annotated_image = detector.draw_detections(image, detections)
            output_path = "detection_result.jpg"
            cv2.imwrite(output_path, annotated_image)
            print(f"   结果已保存到: {output_path}")
        
        print("✅ 图像检测测试通过！\n")
        return True
        
    except Exception as e:
        print(f"❌ 图像检测测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_error_handling():
    """测试错误处理"""
    print("=" * 60)
    print("测试3: 错误处理测试")
    print("=" * 60)
    
    try:
        detector = YOLODetector()
        
        # 测试空图像
        print("1. 测试空图像输入...")
        try:
            detector.detect(None)
            print("   ❌ 应该抛出异常")
            return False
        except ValueError:
            print("   ✅ 正确处理空图像")
        
        # 测试无效阈值
        print("2. 测试无效阈值...")
        try:
            detector.update_thresholds(confidence=1.5)
            print("   ❌ 应该抛出异常")
            return False
        except ValueError:
            print("   ✅ 正确处理无效阈值")
        
        # 测试无效图像数据
        print("3. 测试无效图像数据...")
        try:
            invalid_image = np.array([])
            detector.detect(invalid_image)
            print("   ❌ 应该抛出异常")
            return False
        except ValueError:
            print("   ✅ 正确处理无效图像")
        
        print("✅ 错误处理测试通过！\n")
        return True
        
    except Exception as e:
        print(f"❌ 错误处理测试失败: {e}")
        return False


def test_performance():
    """测试性能"""
    print("=" * 60)
    print("测试4: 性能测试")
    print("=" * 60)
    
    try:
        import time
        
        # 创建检测器
        print("1. 初始化检测器...")
        detector = YOLODetector()
        
        # 预热
        print("2. 模型预热...")
        detector.warmup()
        
        # 性能测试
        print("3. 性能测试...")
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # 多次检测计算平均时间
        num_tests = 5
        total_time = 0
        
        for i in range(num_tests):
            start_time = time.time()
            detections = detector.detect(test_image)
            end_time = time.time()
            
            detection_time = end_time - start_time
            total_time += detection_time
            
            print(f"   第 {i+1} 次检测: {detection_time:.3f}s, 检测到 {len(detections)} 个物体")
        
        avg_time = total_time / num_tests
        fps = 1.0 / avg_time
        
        print(f"4. 性能统计:")
        print(f"   平均检测时间: {avg_time:.3f}s")
        print(f"   平均FPS: {fps:.1f}")
        
        print("✅ 性能测试完成！\n")
        return True
        
    except Exception as e:
        print(f"❌ 性能测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("YOLO检测器完整测试程序")
    print("=" * 60)
    
    # 检查参数
    image_path = None
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"使用提供的图片: {image_path}")
    
    # 运行所有测试
    test_results = []
    
    test_results.append(test_basic_functionality())
    test_results.append(test_image_detection(image_path))
    test_results.append(test_error_handling())
    test_results.append(test_performance())
    
    # 汇总结果
    print("=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    test_names = ["基本功能", "图像检测", "错误处理", "性能测试"]
    passed = sum(test_results)
    total = len(test_results)
    
    for i, (name, result) in enumerate(zip(test_names, test_results)):
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{i+1}. {name}: {status}")
    
    print(f"\n总计: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("🎉 所有测试通过！YOLO检测器工作正常。")
        return 0
    else:
        print("⚠️  部分测试失败，请检查问题。")
        return 1


if __name__ == "__main__":
    sys.exit(main())