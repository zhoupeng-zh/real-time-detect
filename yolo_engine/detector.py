# -*- coding: utf-8 -*-
"""
YOLO检测器模块
负责YOLO11模型的加载、推理和结果后处理
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import torch
from ultralytics import YOLO


class YOLODetector:
    """
    YOLO11检测器类
    封装YOLO模型的加载、推理和结果处理功能
    """
    
    def __init__(self, model_path: str = "yolo11n.pt", 
                 confidence_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 max_detections: int = 300):
        """
        初始化YOLO检测器
        
        Args:
            model_path: YOLO模型文件路径
            confidence_threshold: 置信度阈值
            iou_threshold: IoU阈值
            max_detections: 最大检测数量
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        
        self.model = None
        self.class_names = []
        self.colors = []
        
        self._load_model()
        self._setup_colors()
    
    def _load_model(self):
        """加载YOLO模型"""
        try:
            print(f"正在加载YOLO11模型: {self.model_path}")
            
            # 检查模型文件是否存在
            if not os.path.exists(self.model_path):
                print(f"模型文件不存在，将下载 {self.model_path}")
            
            # 加载YOLO模型
            self.model = YOLO(self.model_path)
            
            # 获取类别名称
            if hasattr(self.model.model, 'names'):
                self.class_names = list(self.model.model.names.values())
            else:
                # COCO数据集的默认类别名称
                self.class_names = self._get_coco_class_names()
            
            print(f"模型加载成功，支持 {len(self.class_names)} 个类别")
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise Exception(f"无法加载YOLO模型: {e}")
    
    def _get_coco_class_names(self) -> List[str]:
        """获取COCO数据集类别名称"""
        return [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
            'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
            'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
            'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
            'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush'
        ]
    
    def _setup_colors(self):
        """设置类别颜色"""
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3), dtype=np.uint8)
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        执行物体检测
        
        Args:
            frame: 输入图像帧
            
        Returns:
            检测结果列表，每个结果包含类别、置信度、边界框等信息
        """
        if self.model is None:
            return []
        
        try:
            # 执行推理
            results = self.model(frame, 
                               conf=self.confidence_threshold,
                               iou=self.iou_threshold,
                               max_det=self.max_detections,
                               verbose=False)
            
            # 解析检测结果
            detections = []
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()  # 边界框坐标
                    confidences = result.boxes.conf.cpu().numpy()  # 置信度
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)  # 类别ID
                    
                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = boxes[i]
                        confidence = confidences[i]
                        class_id = class_ids[i]
                        class_name = self.class_names[class_id] if class_id < len(self.class_names) else "unknown"
                        
                        detection = {
                            'class_id': class_id,
                            'class': class_name,
                            'confidence': confidence,
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"检测过程中出现错误: {e}")
            return []
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        在图像上绘制检测结果
        
        Args:
            frame: 原始图像帧
            detections: 检测结果列表
            
        Returns:
            绘制了检测结果的图像
        """
        annotated_frame = frame.copy()
        
        for detection in detections:
            class_id = detection['class_id']
            class_name = detection['class']
            confidence = detection['confidence']
            bbox = detection['bbox']
            
            # 获取颜色
            color = tuple(map(int, self.colors[class_id % len(self.colors)]))
            
            # 绘制边界框
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # 绘制标签
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # 标签背景
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]),
                         color, -1)
            
            # 标签文字
            cv2.putText(annotated_frame, label,
                       (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_frame
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            'model_path': self.model_path,
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'max_detections': self.max_detections
        }
    
    def update_thresholds(self, confidence: float = None, iou: float = None):
        """更新检测阈值"""
        if confidence is not None:
            self.confidence_threshold = confidence
        if iou is not None:
            self.iou_threshold = iou


# 示例使用
if __name__ == "__main__":
    # 创建检测器实例
    detector = YOLODetector()
    
    # 测试图像检测
    test_image = np.zeros((640, 640, 3), dtype=np.uint8)
    detections = detector.detect(test_image)
    print(f"检测结果: {len(detections)} 个物体")
    
    # 打印模型信息
    info = detector.get_model_info()
    print(f"模型信息: {info}")