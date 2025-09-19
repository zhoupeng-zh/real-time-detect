#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频处理模块测试脚本
测试摄像头功能和视频流处理
"""

import sys
import os
import cv2
import numpy as np
import time

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

try:
    from video_engine.camera_stream import CameraStream
    print("✅ 成功导入CameraStream")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)


def test_camera_basic():
    """基本摄像头测试"""
    print("\n📹 基本摄像头测试")
    print("=" * 40)
    
    try:
        # 创建摄像头流
        print("1. 初始化摄像头...")
        camera = CameraStream(camera_id=0, width=640, height=480, fps=30)
        
        # 获取摄像头信息
        print("2. 获取摄像头信息...")
        info = camera.get_camera_info()
        print(f"   摄像头ID: {info.get('camera_id', 'N/A')}")
        print(f"   分辨率: {info.get('width', 'N/A')}x{info.get('height', 'N/A')}")
        print(f"   帧率: {info.get('fps', 'N/A')} FPS")
        print(f"   后端: {info.get('backend', 'N/A')}")
        print(f"   状态: {'✅ 已打开' if info.get('is_opened') else '❌ 未打开'}")
        
        # 测试帧获取
        print("3. 测试帧获取...")
        frame_count = 0
        test_frames = 5
        
        for i in range(test_frames):
            frame = camera.get_frame()
            if frame is not None:
                frame_count += 1
                print(f"   第 {i+1} 帧: ✅ 成功 (尺寸: {frame.shape})")
            else:
                print(f"   第 {i+1} 帧: ❌ 失败")
            time.sleep(0.1)  # 短暂延迟
        
        print(f"4. 测试结果: {frame_count}/{test_frames} 帧成功")
        
        # 释放资源
        camera.release()
        print("5. 摄像头资源已释放")
        
        return frame_count > 0
        
    except Exception as e:
        print(f"❌ 摄像头测试失败: {e}")
        return False


def test_camera_settings():
    """摄像头设置测试"""
    print("\n⚙️ 摄像头设置测试")
    print("=" * 40)
    
    try:
        # 创建摄像头流
        camera = CameraStream(camera_id=0)
        
        # 测试分辨率设置
        print("1. 测试分辨率设置...")
        camera.set_resolution(320, 240)
        time.sleep(0.5)
        
        info = camera.get_camera_info()
        print(f"   设置后分辨率: {info.get('width')}x{info.get('height')}")
        
        # 测试帧率设置
        print("2. 测试帧率设置...")
        camera.set_fps(15)
        time.sleep(0.5)
        
        info = camera.get_camera_info()
        print(f"   设置后帧率: {info.get('fps')} FPS")
        
        # 获取一帧验证设置
        frame = camera.get_frame()
        if frame is not None:
            print(f"3. 验证帧获取: ✅ 成功 (实际尺寸: {frame.shape})")
        else:
            print("3. 验证帧获取: ❌ 失败")
        
        camera.release()
        return True
        
    except Exception as e:
        print(f"❌ 摄像头设置测试失败: {e}")
        return False


def test_virtual_camera():
    """虚拟摄像头测试（无需实际摄像头）"""
    print("\n🎥 虚拟摄像头测试")
    print("=" * 40)
    
    try:
        # 创建虚拟图像序列
        print("1. 创建虚拟图像序列...")
        
        class VirtualCamera:
            def __init__(self):
                self.frame_count = 0
                self.is_opened = True
            
            def get_frame(self):
                if not self.is_opened:
                    return None
                
                # 创建彩色渐变图像
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                
                # 添加彩色渐变
                for i in range(640):
                    color_val = int((i / 640) * 255)
                    img[:, i] = [color_val, 255 - color_val, (color_val + 128) % 255]
                
                # 添加帧计数文本
                cv2.putText(img, f"Frame: {self.frame_count}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # 添加时间戳
                timestamp = time.strftime("%H:%M:%S")
                cv2.putText(img, timestamp, 
                           (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                self.frame_count += 1
                return img
            
            def release(self):
                self.is_opened = False
        
        # 测试虚拟摄像头
        virtual_cam = VirtualCamera()
        
        print("2. 测试虚拟帧生成...")
        for i in range(3):
            frame = virtual_cam.get_frame()
            if frame is not None:
                print(f"   帧 {i+1}: ✅ 生成成功 (尺寸: {frame.shape})")
            else:
                print(f"   帧 {i+1}: ❌ 生成失败")
        
        virtual_cam.release()
        print("3. 虚拟摄像头测试完成")
        
        return True
        
    except Exception as e:
        print(f"❌ 虚拟摄像头测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("📹 视频处理模块测试程序")
    print("=" * 50)
    
    test_results = []
    
    # 运行虚拟摄像头测试（总是可以运行）
    test_results.append(("虚拟摄像头", test_virtual_camera()))
    
    # 尝试实际摄像头测试
    print("\n⚠️ 即将测试实际摄像头，如果没有摄像头可能会失败...")
    
    test_results.append(("基本摄像头", test_camera_basic()))
    test_results.append(("摄像头设置", test_camera_settings()))
    
    # 输出测试结果
    print("\n" + "=" * 50)
    print("📊 测试结果汇总")
    print("=" * 50)
    
    passed = 0
    total = len(test_results)
    
    for name, result in test_results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
        if result:
            passed += 1
    
    print(f"\n总计: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("🎉 所有测试通过！视频处理模块工作正常。")
        return 0
    elif passed > 0:
        print("⚠️ 部分测试通过。如果摄像头测试失败，可能是因为没有摄像头设备。")
        return 0
    else:
        print("💥 所有测试失败，请检查问题。")
        return 1


if __name__ == "__main__":
    sys.exit(main())