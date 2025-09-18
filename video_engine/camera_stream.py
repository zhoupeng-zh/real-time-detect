# -*- coding: utf-8 -*-
"""
摄像头控制与帧处理模块
负责摄像头的初始化、视频帧的捕获和基础预处理
"""

import cv2
import numpy as np
from typing import Optional, Tuple
import threading
import time


class CameraStream:
    """
    摄像头流处理类
    封装OpenCV摄像头操作，提供稳定的视频帧获取功能
    """
    
    def __init__(self, camera_id: int = 0, 
                 width: int = 640, 
                 height: int = 480, 
                 fps: int = 30):
        """
        初始化摄像头流
        
        Args:
            camera_id: 摄像头设备ID（默认0为主摄像头）
            width: 视频宽度
            height: 视频高度
            fps: 目标帧率
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        
        self.cap = None
        self.is_opened = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        
        self._initialize_camera()
    
    def _initialize_camera(self):
        """初始化摄像头"""
        try:
            print(f"正在初始化摄像头 {self.camera_id}...")
            
            # 创建VideoCapture对象
            self.cap = cv2.VideoCapture(self.camera_id)
            
            if not self.cap.isOpened():
                raise Exception(f"无法打开摄像头 {self.camera_id}")
            
            # 设置摄像头属性
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # 设置缓冲区大小（减少延迟）
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # 验证设置是否生效
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            print(f"摄像头初始化成功:")
            print(f"  分辨率: {actual_width}x{actual_height}")
            print(f"  帧率: {actual_fps} FPS")
            
            self.is_opened = True
            
        except Exception as e:
            print(f"摄像头初始化失败: {e}")
            self.is_opened = False
            raise
    
    def get_frame(self) -> Optional[np.ndarray]:
        """
        获取当前帧
        
        Returns:
            视频帧（BGR格式）或None（如果获取失败）
        """
        if not self.is_opened or self.cap is None:
            return None
        
        try:
            ret, frame = self.cap.read()
            
            if not ret or frame is None:
                print("警告: 无法从摄像头读取帧")
                return None
            
            # 预处理帧
            processed_frame = self._preprocess_frame(frame)
            
            # 线程安全地更新当前帧
            with self.frame_lock:
                self.current_frame = processed_frame.copy()
            
            return processed_frame
            
        except Exception as e:
            print(f"获取帧时出错: {e}")
            return None
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        预处理视频帧
        
        Args:
            frame: 原始帧
            
        Returns:
            预处理后的帧
        """
        # 可以在这里添加各种预处理操作
        # 例如：去噪、亮度调整、颜色空间转换等
        
        # 目前只进行基本的尺寸调整（如果需要）
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))
        
        return frame
    
    def get_camera_info(self) -> dict:
        """获取摄像头信息"""
        if not self.is_opened or self.cap is None:
            return {}
        
        return {
            'camera_id': self.camera_id,
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
            'is_opened': self.is_opened,
            'backend': self.cap.getBackendName() if hasattr(self.cap, 'getBackendName') else 'unknown'
        }
    
    def set_resolution(self, width: int, height: int):
        """
        设置分辨率
        
        Args:
            width: 新的宽度
            height: 新的高度
        """
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.width = width
            self.height = height
    
    def set_fps(self, fps: int):
        """
        设置帧率
        
        Args:
            fps: 新的帧率
        """
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.fps = fps
    
    def release(self):
        """释放摄像头资源"""
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
            print("摄像头资源已释放")
    
    def __del__(self):
        """析构函数，确保资源被释放"""
        self.release()


class VideoFileStream:
    """
    视频文件流处理类
    用于处理视频文件输入（测试用途）
    """
    
    def __init__(self, video_path: str):
        """
        初始化视频文件流
        
        Args:
            video_path: 视频文件路径
        """
        self.video_path = video_path
        self.cap = None
        self.is_opened = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        
        self._initialize_video()
    
    def _initialize_video(self):
        """初始化视频文件"""
        try:
            print(f"正在打开视频文件: {self.video_path}")
            
            self.cap = cv2.VideoCapture(self.video_path)
            
            if not self.cap.isOpened():
                raise Exception(f"无法打开视频文件: {self.video_path}")
            
            # 获取视频信息
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"视频文件信息:")
            print(f"  分辨率: {width}x{height}")
            print(f"  帧率: {fps} FPS")
            print(f"  总帧数: {frame_count}")
            
            self.is_opened = True
            
        except Exception as e:
            print(f"视频文件打开失败: {e}")
            self.is_opened = False
            raise
    
    def get_frame(self) -> Optional[np.ndarray]:
        """获取当前帧"""
        if not self.is_opened or self.cap is None:
            return None
        
        try:
            ret, frame = self.cap.read()
            
            if not ret or frame is None:
                # 到达视频末尾，重新开始
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    return None
            
            with self.frame_lock:
                self.current_frame = frame.copy()
            
            return frame
            
        except Exception as e:
            print(f"获取视频帧时出错: {e}")
            return None
    
    def release(self):
        """释放视频资源"""
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
            print("视频文件资源已释放")
    
    def __del__(self):
        """析构函数"""
        self.release()


# 示例使用
if __name__ == "__main__":
    # 测试摄像头流
    try:
        camera = CameraStream()
        print("摄像头信息:", camera.get_camera_info())
        
        # 获取几帧进行测试
        for i in range(5):
            frame = camera.get_frame()
            if frame is not None:
                print(f"获取第 {i+1} 帧，尺寸: {frame.shape}")
            else:
                print(f"第 {i+1} 帧获取失败")
            time.sleep(0.1)
        
        camera.release()
        
    except Exception as e:
        print(f"摄像头测试失败: {e}")