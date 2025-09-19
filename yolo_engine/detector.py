# -*- coding: utf-8 -*-
"""
YOLO检测器模块
负责YOLO11模型的加载、推理和结果后处理
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import torch
from ultralytics import YOLO
import logging
import json
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLODetector:
    """
    YOLO检测器类
    
    封装YOLO模型的加载、推理和结果处理功能。支持YOLO11/YOLOv8等ultralytics模型。
    该类可以独立使用，不依赖GUI或视频模块。
    
    Attributes:
        model_path (str): YOLO模型文件路径
        confidence_threshold (float): 置信度阈值，低于此值的检测将被过滤
        iou_threshold (float): IoU阈值，用于非极大值抑制
        max_detections (int): 单帧最大检测数量
        model: YOLO模型实例
        class_names (List[str]): 类别名称列表
        colors (np.ndarray): 用于可视化的颜色数组
    """
    
    def __init__(self, 
                 model_path: str = "yolo11n.pt", 
                 confidence_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 max_detections: int = 300,
                 device: Optional[str] = None,
                 config_path: str = "config/models.json") -> None:
        """
        初始化YOLO检测器
        
        Args:
            model_path: YOLO模型文件路径，支持本地文件或模型名称
            confidence_threshold: 置信度阈值 (0.0-1.0)
            iou_threshold: IoU阈值 (0.0-1.0)
            max_detections: 最大检测数量
            device: 推理设备 ('cpu', 'cuda', 'mps' 或 None表示自动选择)
        
        Raises:
            Exception: 当模型加载失败时抛出异常
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.device = device or self._get_device()
        self.config_path = config_path
        self.available_models = self._load_model_config()
        
        # 初始化属性
        self.model: Optional[YOLO] = None
        self.class_names: List[str] = []
        self.colors: np.ndarray = np.array([])
        self.is_loaded: bool = False
        
        # 加载模型和设置
        self._load_model()
        self._setup_colors()
        
        logger.info(f"YOLODetector初始化完成，使用设备: {self.device}")
        logger.info(f"可用模型: {list(self.available_models.keys())}")
    
    def _get_device(self) -> str:
        """
        自动选择最佳推理设备
        
        Returns:
            推理设备字符串
        """
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def _load_model_config(self) -> Dict:
        """
        加载模型配置文件
        
        Returns:
            模型配置字典
        """
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    return config.get('yolo_models', {})
            else:
                logger.warning(f"模型配置文件不存在: {self.config_path}，使用默认配置")
                return self._get_default_models()
        except Exception as e:
            logger.error(f"加载模型配置失败: {e}，使用默认配置")
            return self._get_default_models()
    
    def _get_default_models(self) -> Dict:
        """
        获取默认模型配置
        
        Returns:
            默认模型配置字典
        """
        return {
            "yolo11n": {
                "name": "YOLO11 Nano",
                "file": "yolo11n.pt",
                "description": "最轻量级的YOLO11模型",
                "recommended": True
            },
            "yolo11s": {
                "name": "YOLO11 Small",
                "file": "yolo11s.pt",
                "description": "小型YOLO11模型"
            },
            "yolo11m": {
                "name": "YOLO11 Medium",
                "file": "yolo11m.pt",
                "description": "中型YOLO11模型"
            }
        }
    
    def _load_model(self) -> None:
        """
        加载YOLO模型
        
        Raises:
            Exception: 当模型加载失败时抛出异常
        """
        max_retries = 2
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                logger.info(f"正在加载YOLO模型: {self.model_path} (尝试 {retry_count + 1}/{max_retries})")
                
                # 确保 models 目录存在
                models_dir = Path("models")
                models_dir.mkdir(exist_ok=True)
                
                # 处理模型路径
                final_model_path = self._resolve_model_path(self.model_path)
                
                # 设置环境变量引导下载到正确位置
                if self._is_official_model(self.model_path):
                    self._set_yolo_cache_dir(models_dir)
                
                # 加载YOLO模型并设置设备
                self.model = YOLO(final_model_path)
                self.model.to(self.device)
                
                # 检查并移动可能下载到其他位置的模型文件
                self._post_process_downloaded_model()
                
                # 获取类别名称
                if hasattr(self.model.model, 'names') and self.model.model.names:
                    self.class_names = list(self.model.model.names.values())
                else:
                    # 使用COCO数据集的默认类别名称
                    self.class_names = self._get_coco_class_names()
                
                self.is_loaded = True
                logger.info(f"模型加载成功，支持 {len(self.class_names)} 个类别")
                logger.info(f"使用设备: {self.device}")
                return  # 成功加载，退出重试循环
                
            except Exception as e:
                retry_count += 1
                logger.error(f"模型加载失败 (尝试 {retry_count}/{max_retries}): {e}")
                
                # 如果是最后一次尝试，抛出异常
                if retry_count >= max_retries:
                    self.is_loaded = False
                    raise Exception(f"无法加载YOLO模型: {e}")
                
                # 在重试之前，尝试清理损坏的模型文件
                if 'PytorchStreamReader' in str(e) or 'zip archive' in str(e):
                    self._cleanup_corrupted_models()
                    
                # 等待一下再重试
                import time
                time.sleep(1)
    
    def _resolve_model_path(self, model_path: str) -> str:
        """
        解析模型路径，统一管理到models目录
        
        Args:
            model_path: 原始模型路径
            
        Returns:
            解析后的模型路径
        """
        # 如果是绝对路径，直接返回
        if os.path.isabs(model_path):
            return model_path
            
        # 检查是否为官方模型名称
        if self._is_official_model(model_path):
            return self._handle_official_model_download(model_path)
            
        # 检查自定义模型路径
        # 先尝试完整的模型名称（包含.pt后缀）
        model_with_ext = model_path if model_path.endswith('.pt') else f"{model_path}.pt"
        
        possible_paths = [
            model_path,  # 原始路径
            model_with_ext,  # 带.pt后缀的路径
            os.path.join("models", model_path),  # models目录
            os.path.join("models", model_with_ext),  # models目录带后缀
            os.path.join("models", "custom", model_path),  # 自定义模型目录
            os.path.join("models", "custom", model_with_ext),  # 自定义模型目录带后缀
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                logger.info(f"找到模型文件: {path}")
                return path
                
        # 如果都没找到，返回models目录下的路径（让YOLO自动下载）
        logger.warning(f"未找到模型文件: {model_path}，将尝试下载")
        return os.path.join("models", model_with_ext)
    
    def _is_official_model(self, model_name: str) -> bool:
        """
        判断是否为YOLO官方模型
        
        Args:
            model_name: 模型名称
            
        Returns:
            是否为官方模型
        """
        official_patterns = [
            'yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt', 'yolo11x.pt',
            'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt',
            'yolo11n-seg.pt', 'yolo11s-seg.pt', 'yolo11m-seg.pt', 'yolo11l-seg.pt', 'yolo11x-seg.pt',
            'yolo11n-cls.pt', 'yolo11s-cls.pt', 'yolo11m-cls.pt', 'yolo11l-cls.pt', 'yolo11x-cls.pt'
        ]
        
        model_lower = model_name.lower().strip()
        # 使用精确匹配，避免误判
        return model_lower in [pattern.lower() for pattern in official_patterns]
    
    def _handle_official_model_download(self, model_name: str) -> str:
        """
        处理官方模型下载到指定目录
        
        Args:
            model_name: 官方模型名称
            
        Returns:
            最终的模型路径
        """
        models_dir = Path("models")
        target_path = models_dir / model_name
        
        # 检查模型文件是否存在且有效
        if target_path.exists():
            if self._validate_model_file(target_path):
                logger.info(f"使用已存在的模型: {target_path}")
                return str(target_path)
            else:
                logger.warning(f"模型文件损坏，删除并重新下载: {target_path}")
                try:
                    target_path.unlink()
                except Exception as e:
                    logger.warning(f"删除损坏模型失败: {e}")
            
        # 检查根目录是否有已下载的模型
        root_path = Path(model_name)
        if root_path.exists():
            if self._validate_model_file(root_path):
                logger.info(f"发现根目录中的模型，移动到models目录: {root_path} -> {target_path}")
                try:
                    # 移动模型文件到models目录
                    import shutil
                    shutil.move(str(root_path), str(target_path))
                    return str(target_path)
                except Exception as e:
                    logger.warning(f"移动模型文件失败: {e}，使用原路径")
                    return str(root_path)
            else:
                logger.warning(f"根目录中的模型文件损坏，删除: {root_path}")
                try:
                    root_path.unlink()
                except Exception as e:
                    logger.warning(f"删除损坏模型失败: {e}")
        
        # 设置环境变量引导模型下载到models目录
        self._set_yolo_cache_dir(models_dir)
        
        # 返回原始模型名称，让YOLO处理下载
        # 下载后会自动检查是否需要移动
        logger.info(f"将自动下载模型: {model_name}")
        return model_name
    
    def _validate_model_file(self, model_path: Path) -> bool:
        """
        验证模型文件是否有效
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            模型文件是否有效
        """
        try:
            if not model_path.exists():
                return False
                
            # 检查文件大小
            file_size = model_path.stat().st_size
            if file_size < 1024:  # 小于1KB的文件肯定有问题
                logger.warning(f"模型文件太小: {file_size} bytes")
                return False
            
            # 尝试简单的torch加载验证
            import torch
            try:
                # 尝试加载模型文件头部，不加载完整模型
                with open(model_path, 'rb') as f:
                    # 检查文件头是否为zip格式
                    header = f.read(4)
                    if header[:2] != b'PK':  # ZIP文件的魔数
                        logger.warning(f"模型文件格式不正确: {model_path}")
                        return False
                
                # 尝试简单加载检查
                torch.load(model_path, map_location='cpu', weights_only=True)
                return True
                
            except Exception as e:
                logger.warning(f"模型文件验证失败: {e}")
                return False
                
        except Exception as e:
            logger.warning(f"模型文件检查出错: {e}")
            return False
    
    def _set_yolo_cache_dir(self, cache_dir: Path) -> None:
        """
        设置ultralytics的缓存目录
        
        Args:
            cache_dir: 缓存目录路径
        """
        try:
            # 尝试设置多个可能的环境变量
            cache_path = str(cache_dir.absolute())
            
            # Ultralytics 相关的环境变量
            os.environ['ULTRALYTICS_CACHE_DIR'] = cache_path
            os.environ['YOLO_CONFIG_DIR'] = cache_path
            
            # 尝试修改ultralytics的内部设置
            try:
                from ultralytics.utils import USER_CONFIG_DIR
                if hasattr(USER_CONFIG_DIR, '__class__'):
                    # 如果是可修改的对象，尝试修改
                    pass
            except ImportError:
                pass
                
            logger.info(f"已设置模型缓存目录: {cache_path}")
            
        except Exception as e:
            logger.warning(f"设置模型缓存目录失败: {e}")
    
    def _post_process_downloaded_model(self) -> None:
        """
        后处理下载的模型，检查并移动可能下载到其他位置的模型文件
        """
        try:
            # 只处理官方模型
            if not self._is_official_model(self.model_path):
                return
                
            models_dir = Path("models")
            target_path = models_dir / self.model_path
            
            # 如果模型已经在正确位置，无需处理
            if target_path.exists():
                return
                
            # 检查可能的下载位置
            possible_locations = [
                Path(self.model_path),  # 根目录
                Path.home() / '.cache' / 'ultralytics' / self.model_path,  # 默认缓存目录
                Path.home() / '.ultralytics' / self.model_path,  # 旧版缓存目录
            ]
            
            # 尝试查找并移动模型文件
            for source_path in possible_locations:
                if source_path.exists():
                    logger.info(f"发现模型文件在: {source_path}，移动到: {target_path}")
                    try:
                        import shutil
                        shutil.move(str(source_path), str(target_path))
                        logger.info(f"模型移动成功: {target_path}")
                        break
                    except Exception as e:
                        logger.warning(f"移动模型失败: {e}")
                        
        except Exception as e:
            logger.warning(f"后处理模型时出错: {e}")
    
    def _cleanup_corrupted_models(self) -> None:
        """
        清理损坏的模型文件
        """
        try:
            logger.info("正在清理损坏的模型文件...")
            
            # 清理models目录中的损坏文件
            models_dir = Path("models")
            if models_dir.exists():
                for model_file in models_dir.glob("*.pt"):
                    if not self._validate_model_file(model_file):
                        logger.info(f"删除损坏的模型文件: {model_file}")
                        try:
                            model_file.unlink()
                        except Exception as e:
                            logger.warning(f"删除文件失败: {e}")
            
            # 清理根目录中的损坏文件
            for model_file in Path(".").glob("*.pt"):
                if not self._validate_model_file(model_file):
                    logger.info(f"删除根目录中损坏的模型文件: {model_file}")
                    try:
                        model_file.unlink()
                    except Exception as e:
                        logger.warning(f"删除文件失败: {e}")
                        
            # 清理用户缓存目录中可能的损坏文件
            cache_dirs = [
                Path.home() / '.cache' / 'ultralytics',
                Path.home() / '.ultralytics'
            ]
            
            for cache_dir in cache_dirs:
                if cache_dir.exists():
                    for model_file in cache_dir.glob("*.pt"):
                        if model_file.name == self.model_path and not self._validate_model_file(model_file):
                            logger.info(f"删除缓存中损坏的模型文件: {model_file}")
                            try:
                                model_file.unlink()
                            except Exception as e:
                                logger.warning(f"删除缓存文件失败: {e}")
                        
        except Exception as e:
            logger.warning(f"清理损坏模型时出错: {e}")
    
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
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Union[int, str, float, List[int]]]]:
        """
        执行物体检测
        
        Args:
            frame: 输入图像帧，格式为BGR的numpy数组
            
        Returns:
            检测结果列表，每个字典包含以下键：
            - 'class_id': 类别ID (int)
            - 'class': 类别名称 (str) 
            - 'confidence': 置信度 (float)
            - 'bbox': 边界框坐标 [x1, y1, x2, y2] (List[int])
            - 'center': 中心点坐标 [x, y] (List[int])
            - 'area': 边界框面积 (int)
            
        Raises:
            ValueError: 当输入帧无效时
            RuntimeError: 当模型未加载时
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("模型未加载，请先调用_load_model()")
            
        if frame is None or frame.size == 0:
            raise ValueError("输入帧为空或无效")
            
        try:
            # 执行推理
            results = self.model(frame, 
                               conf=self.confidence_threshold,
                               iou=self.iou_threshold,
                               max_det=self.max_detections,
                               verbose=False,
                               device=self.device)
            
            # 解析检测结果
            detections = []
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()  # 边界框坐标
                    confidences = result.boxes.conf.cpu().numpy()  # 置信度
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)  # 类别ID
                    
                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = boxes[i]
                        confidence = float(confidences[i])
                        class_id = int(class_ids[i])
                        
                        # 获取类别名称
                        class_name = self.class_names[class_id] if class_id < len(self.class_names) else "unknown"
                        
                        # 计算中心点和面积
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        area = int((x2 - x1) * (y2 - y1))
                        
                        detection = {
                            'class_id': class_id,
                            'class': class_name,
                            'confidence': confidence,
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'center': [center_x, center_y],
                            'area': area
                        }
                        detections.append(detection)
            
            logger.debug(f"检测完成，发现 {len(detections)} 个物体")
            return detections
            
        except Exception as e:
            logger.error(f"检测过程中出现错误: {e}")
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
        frame_height, frame_width = frame.shape[:2]
        
        for detection in detections:
            class_id = detection['class_id']
            class_name = detection['class']
            confidence = detection['confidence']
            bbox = detection['bbox']
            
            # 获取颜色
            color = tuple(map(int, self.colors[class_id % len(self.colors)]))
            
            # 扩展边界框范围，确保不超出画面边界
            margin = 5  # 边界框扩展像素
            extended_bbox = [
                max(0, bbox[0] - margin),  # x1
                max(0, bbox[1] - margin),  # y1
                min(frame_width, bbox[2] + margin),  # x2
                min(frame_height, bbox[3] + margin)  # y2
            ]
            
            # 绘制扩展后的边界框
            cv2.rectangle(annotated_frame, 
                         (extended_bbox[0], extended_bbox[1]), 
                         (extended_bbox[2], extended_bbox[3]), 
                         color, 2)
            
            # 绘制标签 - 智能定位避免遮挡
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_width, label_height = label_size
            
            # 计算标签位置，优先级：上方 > 下方 > 内部上方 > 内部下方
            padding = 5
            
            # 尝试在边界框上方显示标签
            if extended_bbox[1] - label_height - padding >= 0:
                # 上方有足够空间
                label_bg_y1 = extended_bbox[1] - label_height - padding
                label_bg_y2 = extended_bbox[1] - padding
                label_text_y = extended_bbox[1] - padding - 2
            elif extended_bbox[3] + label_height + padding <= frame_height:
                # 下方有足够空间
                label_bg_y1 = extended_bbox[3] + padding
                label_bg_y2 = extended_bbox[3] + label_height + padding
                label_text_y = extended_bbox[3] + label_height + padding - 2
            elif extended_bbox[3] - extended_bbox[1] >= label_height + 2 * padding:
                # 边界框内部上方
                label_bg_y1 = extended_bbox[1] + padding
                label_bg_y2 = extended_bbox[1] + label_height + padding
                label_text_y = extended_bbox[1] + label_height + padding - 2
            else:
                # 边界框内部下方
                label_bg_y1 = extended_bbox[3] - label_height - padding
                label_bg_y2 = extended_bbox[3] - padding
                label_text_y = extended_bbox[3] - padding - 2
            
            # 确保标签在水平方向不超出边界
            label_bg_x1 = max(0, min(extended_bbox[0], frame_width - label_width - padding))
            label_bg_x2 = min(frame_width, label_bg_x1 + label_width + padding)
            label_text_x = label_bg_x1 + 2
            
            # 绘制标签背景
            cv2.rectangle(annotated_frame, 
                         (label_bg_x1, label_bg_y1),
                         (label_bg_x2, label_bg_y2),
                         color, -1)
            
            # 绘制标签文字
            cv2.putText(annotated_frame, label,
                       (label_text_x, label_text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_frame
    
    def get_model_info(self) -> Dict[str, Union[str, int, float, List[str], bool]]:
        """
        获取模型信息
        
        Returns:
            包含模型配置和状态信息的字典
        """
        return {
            'model_path': self.model_path,
            'device': self.device,
            'is_loaded': self.is_loaded,
            'num_classes': len(self.class_names),
            'class_names': self.class_names[:10],  # 只显示前10个类别
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'max_detections': self.max_detections,
            'total_classes': len(self.class_names)
        }
    
    def switch_model(self, model_key: str) -> bool:
        """
        切换到新的YOLO模型
        
        Args:
            model_key: 模型键名（如 'yolo11n', 'yolo11s' 等）
        
        Returns:
            是否切换成功
        """
        try:
            if model_key not in self.available_models:
                logger.error(f"模型 '{model_key}' 不在可用模型列表中")
                return False
            
            # 获取模型文件路径
            model_config = self.available_models[model_key]
            new_model_path = model_config['file']
            
            # 如果是自定义模型，使用完整路径
            if model_config.get('custom', False):
                new_model_path = os.path.join("models", "custom", new_model_path)
            
            # 如果新模型路径与当前相同，无需切换
            if new_model_path == self.model_path:
                logger.info(f"已是当前模型: {new_model_path}")
                return True
            
            logger.info(f"切换模型: {self.model_path} -> {new_model_path}")
            
            # 保存旧模型路径以便失败时恢复
            old_model_path = self.model_path
            old_model = self.model
            old_is_loaded = self.is_loaded
            
            # 更新模型路径
            self.model_path = new_model_path
            
            # 重新加载模型
            self._load_model()
            
            if self.is_loaded:
                logger.info(f"模型切换成功: {new_model_path}")
                return True
            else:
                # 失败时恢复到旧模型
                logger.error(f"新模型加载失败，恢复到旧模型")
                self.model_path = old_model_path
                self.model = old_model
                self.is_loaded = old_is_loaded
                return False
                
        except Exception as e:
            logger.error(f"模型切换失败: {e}")
            return False
    
    def get_available_models(self) -> Dict[str, Dict]:
        """
        获取可用模型列表
        
        Returns:
            可用模型字典
        """
        return self.available_models.copy()
    
    def get_current_model_info(self) -> Dict:
        """
        获取当前模型信息
        
        Returns:
            当前模型信息字典
        """
        # 查找当前模型对应的配置
        current_model_key = None
        for key, config in self.available_models.items():
            if config['file'] == self.model_path:
                current_model_key = key
                break
        
        return {
            'key': current_model_key,
            'path': self.model_path,
            'name': self.available_models.get(current_model_key, {}).get('name', 'Unknown'),
            'description': self.available_models.get(current_model_key, {}).get('description', ''),
            'is_loaded': self.is_loaded
        }
        
    def update_thresholds(self, confidence: Optional[float] = None, iou: Optional[float] = None) -> None:
        """
        更新检测阈值
        
        Args:
            confidence: 新的置信度阈值 (0.0-1.0)
            iou: 新的IoU阈值 (0.0-1.0)
        
        Raises:
            ValueError: 当阈值超出有效范围时
        """
        if confidence is not None:
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(f"置信度阈值必须在0.0-1.0之间，当前值: {confidence}")
            self.confidence_threshold = confidence
            logger.info(f"置信度阈值已更新为: {confidence}")
            
        if iou is not None:
            if not 0.0 <= iou <= 1.0:
                raise ValueError(f"IoU阈值必须在0.0-1.0之间，当前值: {iou}")
            self.iou_threshold = iou
            logger.info(f"IoU阈值已更新为: {iou}")
    
    def warmup(self, input_size: Tuple[int, int] = (640, 640)) -> None:
        """
        模型预热，提高首次推理速度
        
        Args:
            input_size: 预热输入尺寸 (width, height)
        """
        if not self.is_loaded:
            logger.warning("模型未加载，跳过预热")
            return
            
        try:
            logger.info("开始模型预热...")
            dummy_input = np.random.randint(0, 255, (input_size[1], input_size[0], 3), dtype=np.uint8)
            self.detect(dummy_input)
            logger.info("模型预热完成")
        except Exception as e:
            logger.warning(f"模型预热失败: {e}")


def test_detector_with_image(image_path: str) -> None:
    """
    使用本地图片测试检测器
    
    Args:
        image_path: 测试图片路径
    """
    try:
        # 检查图片文件是否存在
        if not os.path.exists(image_path):
            print(f"图片文件不存在: {image_path}")
            print("创建测试图片...")
            # 创建一个简单的测试图片
            test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            cv2.imwrite("test_image.jpg", test_image)
            image_path = "test_image.jpg"
            print(f"已创建测试图片: {image_path}")
        
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")
            
        print(f"图片尺寸: {image.shape}")
        
        # 创建检测器
        print("\n初始化YOLO检测器...")
        detector = YOLODetector(model_path="yolo11n.pt")
        
        # 打印模型信息
        info = detector.get_model_info()
        print(f"\n模型信息:")
        for key, value in info.items():
            if key == 'class_names':
                print(f"  {key}: {value[:5]}... (显示前5个)")
            else:
                print(f"  {key}: {value}")
        
        # 执行检测
        print("\n开始检测...")
        detections = detector.detect(image)
        
        # 打印检测结果
        print(f"\n检测结果: 发现 {len(detections)} 个物体")
        for i, detection in enumerate(detections):
            print(f"物体 {i+1}:")
            print(f"  类别: {detection['class']} (ID: {detection['class_id']})")
            print(f"  置信度: {detection['confidence']:.3f}")
            print(f"  边界框: {detection['bbox']}")
            print(f"  中心点: {detection['center']}")
            print(f"  面积: {detection['area']}")
        
        # 绘制检测结果并保存
        if detections:
            annotated_image = detector.draw_detections(image, detections)
            output_path = "detection_result.jpg"
            cv2.imwrite(output_path, annotated_image)
            print(f"\n检测结果已保存到: {output_path}")
        
        # 测试阈值更新
        print("\n测试阈值更新...")
        detector.update_thresholds(confidence=0.3, iou=0.5)
        detections_updated = detector.detect(image)
        print(f"更新阈值后检测结果: {len(detections_updated)} 个物体")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


def run_simple_test() -> None:
    """
    运行简单的检测器测试
    """
    try:
        print("=== YOLO检测器简单测试 ===")
        
        # 创建检测器
        detector = YOLODetector()
        
        # 创建随机测试图像
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        print(f"测试图像尺寸: {test_image.shape}")
        
        # 执行检测
        detections = detector.detect(test_image)
        print(f"检测结果: {len(detections)} 个物体")
        
        # 打印模型信息
        info = detector.get_model_info()
        print(f"\n模型信息:")
        print(f"  模型路径: {info['model_path']}")
        print(f"  设备: {info['device']}")
        print(f"  是否已加载: {info['is_loaded']}")
        print(f"  类别总数: {info['total_classes']}")
        
        print("\n测试完成！")
        
    except Exception as e:
        print(f"简单测试失败: {e}")


# 示例使用和测试
if __name__ == "__main__":
    import sys
    
    print("YOLO11检测器测试程序")
    print("===" * 20)
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        # 使用提供的图片路径进行测试
        image_path = sys.argv[1]
        print(f"使用图片文件: {image_path}")
        test_detector_with_image(image_path)
    else:
        # 运行简单测试
        print("未提供图片路径，运行简单测试...")
        print("提示: 可以使用 'python detector.py <image_path>' 来测试具体图片\n")
        run_simple_test()
        
        # 如果用户想测试具体图片
        print("\n" + "="*50)
        print("如果您想测试具体图片，请提供图片路径:")
        try:
            image_path = input("请输入图片路径 (直接回车跳过): ").strip()
            if image_path:
                test_detector_with_image(image_path)
        except KeyboardInterrupt:
            print("\n测试结束。")