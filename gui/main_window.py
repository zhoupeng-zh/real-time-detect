# -*- coding: utf-8 -*-
"""
GUI主窗口模块
负责创建和管理PyQt5主窗口界面，整合YOLO检测和视频显示功能
"""

import sys
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, 
                             QTextEdit, QGroupBox, QGridLayout,
                             QMessageBox, QStatusBar, QComboBox,
                             QFrame, QSlider, QSpinBox, QCheckBox,
                             QFileDialog, QDialog, QLineEdit, QDialogButtonBox,
                             QProgressBar, QListWidget, QListWidgetItem,
                             QTabWidget, QPushButton, QApplication)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap, QImage, QFont
import cv2
import numpy as np
import datetime
import logging

from yolo_engine.detector import YOLODetector
from video_engine.camera_stream import CameraStream
from utils.model_manager import ModelManager

# 设置日志
logger = logging.getLogger(__name__)


class ModelDownloadDialog(QDialog):
    """模型下载进度对话框"""
    
    def __init__(self, model_name: str, parent=None):
        super().__init__(parent)
        self.model_name = model_name
        self.setup_ui()
        
    def setup_ui(self):
        self.setWindowTitle("模型初始化")
        self.setFixedSize(450, 200)
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # 下载信息
        info_label = QLabel(f"正在初始化模型: {self.model_name}")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setFont(QFont("", 10, QFont.Bold))
        layout.addWidget(info_label)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # 不定长进度条
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid grey;
                border-radius: 5px;
                text-align: center;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 3px;
            }
        """)
        layout.addWidget(self.progress_bar)
        
        # 状态文本
        self.status_label = QLabel("准备中...")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        
        # 取消按钮
        self.cancel_button = QPushButton("后台运行")
        self.cancel_button.clicked.connect(self.accept)
        button_layout.addWidget(self.cancel_button)
        
        layout.addLayout(button_layout)
        
    def update_status(self, message: str):
        """更新状态信息"""
        self.status_label.setText(message)
        
    def set_progress(self, value: int):
        """设置进度值"""
        if value >= 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(value)
            if value == 100:
                self.status_label.setText("初始化完成！")
                self.cancel_button.setText("关闭")
        else:
            self.progress_bar.setRange(0, 0)


class ModelInitThread(QThread):
    """模型初始化线程"""
    progress_updated = pyqtSignal(str)  # 进度更新信号
    download_progress = pyqtSignal(int)  # 下载进度信号 (0-100)
    model_loaded = pyqtSignal(bool, str, object)  # 模型加载完成信号：成功/失败，消息，检测器对象
    
    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        self.detector = None
        
    def run(self):
        try:
            self.progress_updated.emit("正在检查模型文件...")
            
            import time
            import os
            from pathlib import Path
            
            model_file = Path("models") / self.model_path
            root_model_file = Path(self.model_path)
            
            # 检查模型是否已存在且有效
            model_exists = False
            if model_file.exists():
                try:
                    # 简单检查文件大小
                    size = model_file.stat().st_size
                    if size > 1024 * 1024:  # 大于1MB认为可能有效
                        model_exists = True
                        self.progress_updated.emit("模型文件已存在，正在验证...")
                        self.download_progress.emit(90)
                except:
                    pass
            
            if not model_exists and root_model_file.exists():
                try:
                    size = root_model_file.stat().st_size
                    if size > 1024 * 1024:
                        model_exists = True
                        self.progress_updated.emit("模型文件已存在，正在验证...")
                        self.download_progress.emit(90)
                except:
                    pass
            
            if not model_exists:
                # 如果模型不存在，显示下载进度
                self.progress_updated.emit("正在下载模型，请稍候...")
                self.download_progress.emit(10)
                
                # 启动进度监控
                import threading
                self._stop_monitoring = False
                progress_thread = threading.Thread(target=self._monitor_download_progress)
                progress_thread.daemon = True
                progress_thread.start()
            
            # 实际创建检测器
            self.progress_updated.emit("正在初始化YOLO检测器...")
            self.detector = YOLODetector(model_path=self.model_path)
            
            # 停止监控
            self._stop_monitoring = True
            
            self.progress_updated.emit("模型初始化完成")
            self.download_progress.emit(100)
            self.model_loaded.emit(True, "模型初始化成功", self.detector)
            
        except Exception as e:
            # 停止监控
            self._stop_monitoring = True
            error_msg = f"模型初始化失败: {str(e)}"
            self.progress_updated.emit(error_msg)
            self.model_loaded.emit(False, error_msg, None)
            
    def _monitor_download_progress(self):
        """监控下载进度"""
        import time
        from pathlib import Path
        
        model_file = Path("models") / self.model_path
        root_model_file = Path(self.model_path)
        
        # 预期的模型文件大小（大概值）
        expected_sizes = {
            'yolo11n.pt': 5.4 * 1024 * 1024,  # 5.4MB
            'yolo11s.pt': 20 * 1024 * 1024,   # 20MB
            'yolo11m.pt': 50 * 1024 * 1024,   # 50MB
            'yolo11l.pt': 110 * 1024 * 1024,  # 110MB
            'yolo11x.pt': 220 * 1024 * 1024,  # 220MB
        }
        
        expected_size = expected_sizes.get(self.model_path, 10 * 1024 * 1024)  # 默认10MB
        
        start_time = time.time()
        last_progress = 10
        
        while not getattr(self, '_stop_monitoring', False):
            try:
                current_size = 0
                file_exists = False
                
                # 安全检查可能的文件位置
                for possible_file in [model_file, root_model_file]:
                    if possible_file.exists():
                        try:
                            current_size = possible_file.stat().st_size
                            file_exists = True
                            break
                        except (OSError, PermissionError):
                            # 文件可能正在被写入，继续等待
                            continue
                
                if file_exists and current_size > 0:
                    # 计算下载进度
                    progress = min(int((current_size / expected_size) * 80) + 10, 85)  # 10-85%范围
                    
                    if progress > last_progress:
                        last_progress = progress
                        self.download_progress.emit(progress)
                        
                        if progress >= 80:
                            self.progress_updated.emit("下载即将完成...")
                        elif progress >= 50:
                            self.progress_updated.emit(f"下载进度: {progress}%")
                    
                    # 如果文件大小接近预期，认为下载完成
                    if current_size >= expected_size * 0.95:
                        self.progress_updated.emit("下载完成，正在初始化...")
                        self.download_progress.emit(85)
                        break
                
                # 如果超过60秒还没有文件，可能下载失败
                if time.time() - start_time > 60:
                    self.progress_updated.emit("下载时间较长，请耐心等待...")
                    start_time = time.time()  # 重置计时器
                
                time.sleep(1.0)  # 每1秒检查一次，降低文件访问频率
                
            except Exception as e:
                # 忽略监控过程中的错误，继续监控
                time.sleep(1.0)


class VideoProcessingThread(QThread):
    """
    视频处理线程
    在独立线程中处理视频帧，避免阻塞UI
    """
    frame_processed = pyqtSignal(np.ndarray, list)  # 发送处理后的帧和检测结果
    model_switched = pyqtSignal(bool, str)  # 模型切换信号：成功/失败，消息
    
    def __init__(self):
        super().__init__()
        self.camera_stream = None
        self.yolo_detector = None
        self.is_running = False
        self.detection_fps = 1  # 识别频率
        self.display_fps = 30   # 视频显示频率
        self.frame_count = 0    # 帧计数器
        self.last_detections = []  # 保存最后一次识别结果，用于持久化显示
    
    def init_components(self, model_path: str = "yolo11n.pt"):
        """初始化摄像头和YOLO检测器"""
        try:
            # 如果已经有摄像头实例，先释放
            if self.camera_stream:
                self.camera_stream.release()
                self.camera_stream = None
            
            # 创建新的摄像头实例
            self.camera_stream = CameraStream()
            
            # 创建YOLO检测器，使用指定的模型
            print(f"🚀 正在初始化YOLO检测器，模型: {model_path}")
            self.yolo_detector = YOLODetector(model_path=model_path)
            print("✅ YOLO检测器初始化成功")
            
            return True
        except Exception as e:
            print(f"❌ 初始化组件失败: {e}")
            return False
    
    def run(self):
        """线程主循环 - 视频显示与识别处理分离"""
        while self.is_running:
            if self.camera_stream:
                frame = self.camera_stream.get_frame()
                if frame is not None:
                    # 计算是否需要执行识别
                    detection_interval = self.display_fps // self.detection_fps
                    should_detect = (self.frame_count % detection_interval == 0)
                    
                    if should_detect and self.yolo_detector:
                        # 执行识别并更新最后的检测结果
                        detections = self.yolo_detector.detect(frame)
                        self.last_detections = detections  # 保存最新的识别结果
                        annotated_frame = self.yolo_detector.draw_detections(frame, detections)
                        self.frame_processed.emit(annotated_frame, detections)
                    else:
                        # 继续显示上一次的识别结果，保持识别框持久化显示
                        if self.last_detections and self.yolo_detector:
                            # 在当前帧上绘制上一次的识别结果
                            annotated_frame = self.yolo_detector.draw_detections(frame, self.last_detections)
                            self.frame_processed.emit(annotated_frame, self.last_detections)
                        else:
                            # 如果没有历史识别结果，显示原始帧
                            self.frame_processed.emit(frame, [])
                    
                    self.frame_count += 1
            
            # 使用固定的显示帧率，保证视频流畅
            sleep_time = int(1000 / self.display_fps)
            self.msleep(sleep_time)
    
    def start_processing(self):
        """开始处理"""
        self.frame_count = 0  # 重置帧计数器
        self.last_detections = []  # 重置识别结果历史
        self.is_running = True
        self.start()
    
    def stop_processing(self):
        """停止处理"""
        self.is_running = False
        self.wait()  # 等待线程结束
        
        # 释放摄像头资源
        if self.camera_stream:
            self.camera_stream.release()
            self.camera_stream = None
            print("摄像头资源已释放")
    
    def switch_model(self, model_key: str):
        """切换模型（在线程中调用）"""
        if self.yolo_detector:
            success = self.yolo_detector.switch_model(model_key)
            if success:
                self.model_switched.emit(True, f"模型切换成功: {model_key}")
            else:
                self.model_switched.emit(False, f"模型切换失败: {model_key}")
    
    def update_detection_params(self, confidence: float, iou: float):
        """更新检测参数"""
        if self.yolo_detector:
            self.yolo_detector.update_thresholds(confidence=confidence, iou=iou)
    
    def update_fps(self, fps: int):
        """更新识别频率（不影响视频显示频率）"""
        self.detection_fps = max(1, min(fps, 30))  # 限制在1-30 FPS范围内
        print(f"识别频率已调整为: {self.detection_fps} FPS（视频显示保持 {self.display_fps} FPS）")
    
    def cleanup(self):
        """清理资源"""
        if self.is_running:
            self.stop_processing()
        
        if self.camera_stream:
            self.camera_stream.release()
            self.camera_stream = None
        
        self.yolo_detector = None
        print("视频处理线程资源已清理")


class MainWindow(QMainWindow):
    """
    主窗口类
    负责创建GUI界面，整合视频显示、控制按钮和检测结果显示
    """
    
    def __init__(self):
        super().__init__()
        self.video_thread = VideoProcessingThread()
        self.current_frame = None  # 保存当前帧用于截图
        self.model_manager = ModelManager()  # 模型管理器
        
        # 初始化界面和信号连接
        self.setup_ui()
        self.connect_signals()
        
        # 延迟加载模型列表，避免阻塞界面启动
        self.load_initial_model_list()
        
        # 初始化时不加载模型，等待用户操作
        
    def setup_ui(self):
        """设置用户界面"""
        self.setWindowTitle("实时物体识别系统 - YOLO11")
        self.setGeometry(100, 100, 1400, 900)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 创建主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧：视频显示区域
        self.setup_video_area(main_layout)
        
        # 右侧：控制面板
        self.setup_control_panel(main_layout)
        
        # 创建状态栏
        self.setup_status_bar()
        
    def load_initial_model_list(self):
        """加载初始模型列表"""
        try:
            # 从模型管理器获取模型列表，避免创建临时检测器
            default_models = {
                "yolo11n": {"name": "YOLO11 Nano", "size": "~6MB"}
            }
            
            # 获取自定义模型列表
            custom_models = self.model_manager.get_custom_models()
            available_models = default_models.copy()
            
            # 添加自定义模型
            for model in custom_models:
                available_models[model['key']] = {
                    'name': model['name'],
                    'size': model.get('size', 'Unknown')
                }
            
            # 填充模型选择下拉框
            self.model_combo.clear()
            for key, config in available_models.items():
                display_name = f"{config['name']} ({config.get('size', 'Unknown')})"
                self.model_combo.addItem(display_name, key)
                
            # 设置默认选中项
            default_index = 0
            for i in range(self.model_combo.count()):
                if self.model_combo.itemData(i) == 'yolo11n':
                    default_index = i
                    break
            self.model_combo.setCurrentIndex(default_index)
            
            print("✅ 模型列表加载成功")
            
        except Exception as e:
            print(f"❌ 加载模型列表失败: {e}")
            # 提供基本的备用模型列表
            self.model_combo.clear()
            self.model_combo.addItem("YOLO11 Nano (~6MB)", "yolo11n")
            
        # 刷新自定义模型列表
        self.refresh_custom_models_list()
        
    def setup_video_area(self, parent_layout):
        """设置视频显示区域"""
        video_group = QGroupBox("实时视频显示")
        video_layout = QVBoxLayout(video_group)
        
        # 视频显示标签
        self.video_label = QLabel()
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setStyleSheet("border: 2px solid gray; background-color: black;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("点击'开始检测'启动摄像头")
        
        video_layout.addWidget(self.video_label)
        parent_layout.addWidget(video_group, 2)
        
    def setup_control_panel(self, parent_layout):
        """设置控制面板"""
        control_group = QGroupBox("控制面板")
        control_layout = QVBoxLayout(control_group)
        
        # 模型选择区域
        self.setup_model_selection(control_layout)
        
        # 检测参数调节
        self.setup_detection_params(control_layout)
        
        # 控制按钮
        self.setup_control_buttons(control_layout)
        
        # 检测结果显示
        self.setup_detection_results(control_layout)
        
        # 系统信息显示
        self.setup_system_info(control_layout)
        
        parent_layout.addWidget(control_group, 1)
        
    def setup_model_selection(self, parent_layout):
        """设置模型选择区域"""
        model_group = QGroupBox("模型管理")
        model_layout = QVBoxLayout(model_group)
        
        # 创建标签页
        model_tabs = QTabWidget()
        
        # 模型选择标签页
        selection_tab = QWidget()
        selection_layout = QGridLayout(selection_tab)
        
        # 模型选择下拉框
        selection_layout.addWidget(QLabel("选择模型:"), 0, 0)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(200)
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        selection_layout.addWidget(self.model_combo, 0, 1)
        
        # 模型切换按钮
        self.switch_model_button = QPushButton("切换模型")
        self.switch_model_button.clicked.connect(self.switch_model)
        selection_layout.addWidget(self.switch_model_button, 0, 2)
        
        # 刷新模型列表按钮
        self.refresh_models_button = QPushButton("刷新列表")
        self.refresh_models_button.clicked.connect(self.refresh_model_list)
        selection_layout.addWidget(self.refresh_models_button, 1, 0)
        
        # 模型信息显示
        self.model_info_label = QLabel("当前模型: 未加载")
        self.model_info_label.setWordWrap(True)
        self.model_info_label.setStyleSheet("padding: 5px; background-color: #f0f0f0; border: 1px solid #ccc;")
        selection_layout.addWidget(self.model_info_label, 2, 0, 1, 3)
        
        model_tabs.addTab(selection_tab, "模型选择")
        
        # 模型上传标签页
        upload_tab = QWidget()
        upload_layout = QVBoxLayout(upload_tab)
        
        # 上传按钮区域
        upload_buttons_layout = QHBoxLayout()
        
        self.upload_model_button = QPushButton("上传模型文件")
        self.upload_model_button.clicked.connect(self.upload_model)
        upload_buttons_layout.addWidget(self.upload_model_button)
        
        self.manage_models_button = QPushButton("管理自定义模型")
        self.manage_models_button.clicked.connect(self.manage_custom_models)
        upload_buttons_layout.addWidget(self.manage_models_button)
        
        upload_layout.addLayout(upload_buttons_layout)
        
        # 上传进度显示
        self.upload_progress = QProgressBar()
        self.upload_progress.setVisible(False)
        upload_layout.addWidget(self.upload_progress)
        
        # 自定义模型列表
        upload_layout.addWidget(QLabel("已上传的自定义模型:"))
        self.custom_models_list = QListWidget()
        self.custom_models_list.setMaximumHeight(100)
        upload_layout.addWidget(self.custom_models_list)
        
        model_tabs.addTab(upload_tab, "模型上传")
        
        model_layout.addWidget(model_tabs)
        parent_layout.addWidget(model_group)
    
    def setup_detection_params(self, parent_layout):
        """设置检测参数调节"""
        params_group = QGroupBox("检测参数")
        params_layout = QGridLayout(params_group)
        
        # 置信度阈值
        params_layout.addWidget(QLabel("置信度阈值:"), 0, 0)
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(10, 95)  # 0.1 to 0.95
        self.confidence_slider.setValue(50)  # 0.5
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)
        params_layout.addWidget(self.confidence_slider, 0, 1)
        
        self.confidence_label = QLabel("0.50")
        self.confidence_label.setMinimumWidth(40)
        params_layout.addWidget(self.confidence_label, 0, 2)
        
        # IoU阈值
        params_layout.addWidget(QLabel("IoU阈值:"), 1, 0)
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(10, 90)  # 0.1 to 0.9
        self.iou_slider.setValue(45)  # 0.45
        self.iou_slider.valueChanged.connect(self.on_iou_changed)
        params_layout.addWidget(self.iou_slider, 1, 1)
        
        self.iou_label = QLabel("0.45")
        self.iou_label.setMinimumWidth(40)
        params_layout.addWidget(self.iou_label, 1, 2)
        
        # 识别频率
        params_layout.addWidget(QLabel("识别频率:"), 2, 0)
        self.fps_slider = QSlider(Qt.Horizontal)
        self.fps_slider.setRange(1, 30)  # 1 to 30 FPS
        self.fps_slider.setValue(1)  # 默认1 FPS
        self.fps_slider.valueChanged.connect(self.on_fps_changed)
        params_layout.addWidget(self.fps_slider, 2, 1)
        
        self.fps_label = QLabel("1 FPS")
        self.fps_label.setMinimumWidth(60)
        params_layout.addWidget(self.fps_label, 2, 2)
        
        parent_layout.addWidget(params_group)
        
    def setup_control_buttons(self, parent_layout):
        """设置控制按钮"""
        button_group = QGroupBox("操作控制")
        button_layout = QGridLayout(button_group)
        
        # 开始/停止检测按钮
        self.start_button = QPushButton("开始检测")
        self.start_button.setMinimumHeight(40)
        self.start_button.clicked.connect(self.start_detection)
        
        self.stop_button = QPushButton("停止检测")
        self.stop_button.setMinimumHeight(40)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_detection)
        
        # 截图按钮
        self.screenshot_button = QPushButton("截图保存")
        self.screenshot_button.setMinimumHeight(40)
        self.screenshot_button.setEnabled(False)
        self.screenshot_button.clicked.connect(self.take_screenshot)
        
        button_layout.addWidget(self.start_button, 0, 0)
        button_layout.addWidget(self.stop_button, 0, 1)
        button_layout.addWidget(self.screenshot_button, 1, 0, 1, 2)
        
        parent_layout.addWidget(button_group)
        
    def setup_detection_results(self, parent_layout):
        """设置检测结果显示区域"""
        results_group = QGroupBox("检测结果")
        results_layout = QVBoxLayout(results_group)
        
        self.results_text = QTextEdit()
        self.results_text.setMaximumHeight(200)
        self.results_text.setReadOnly(True)
        self.results_text.setPlainText("等待开始检测...")
        
        results_layout.addWidget(self.results_text)
        parent_layout.addWidget(results_group)
        
    def setup_system_info(self, parent_layout):
        """设置系统信息显示"""
        info_group = QGroupBox("系统信息")
        info_layout = QVBoxLayout(info_group)
        
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setText(
            "YOLO版本: YOLO11\\n"
            "框架: PyQt5 + OpenCV\\n"
            "状态: 就绪"
        )
        
        info_layout.addWidget(self.info_label)
        parent_layout.addWidget(info_group)
    
    def update_system_info(self):
        """更新系统信息显示"""
        try:
            if self.video_thread.yolo_detector:
                model_info = self.video_thread.yolo_detector.get_current_model_info()
                device_info = self.video_thread.yolo_detector.device
                
                # 安全获取模型名称
                model_name = "Unknown"
                if model_info and isinstance(model_info, dict):
                    model_name = model_info.get('name', 'Unknown')
                
                info_text = (
                    f"YOLO版本: YOLO11\n"
                    f"框架: PyQt5 + OpenCV\n"
                    f"当前模型: {model_name}\n"
                    f"设备: {device_info}\n"
                    f"状态: {'running' if self.video_thread.is_running else 'ready'}"
                )
            else:
                info_text = (
                    f"YOLO版本: YOLO11\n"
                    f"框架: PyQt5 + OpenCV\n"
                    f"状态: 就绪"
                )
            self.info_label.setText(info_text)
        except Exception as e:
            self.info_label.setText(f"系统信息获取失败: {str(e)}")
            import traceback
            print(f"系统信息更新错误: {traceback.format_exc()}")
        
    def setup_status_bar(self):
        """设置状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")
        
    def connect_signals(self):
        """连接信号和槽"""
        self.video_thread.frame_processed.connect(self.update_video_display)
        self.video_thread.model_switched.connect(self.on_model_switch_result)
        
    def start_detection(self):
        """开始检测"""
        # 获取当前选中的模型
        selected_model = self.model_combo.currentData() or 'yolo11n'
        print(f"🚀 开始检测，使用模型: {selected_model}")
        
        # 显示模型下载/初始化进度对话框
        self.download_dialog = ModelDownloadDialog(selected_model, self)
        self.download_dialog.show()
        
        # 创建模型初始化线程
        self.model_init_thread = ModelInitThread(selected_model)
        self.model_init_thread.progress_updated.connect(self.download_dialog.update_status)
        self.model_init_thread.download_progress.connect(self.download_dialog.set_progress)
        self.model_init_thread.model_loaded.connect(self.on_model_init_completed)
        self.model_init_thread.start()
        
        # 暂时禁用开始按钮
        self.start_button.setEnabled(False)
        self.status_bar.showMessage(f"正在初始化模型: {selected_model}...")
        
    def on_model_init_completed(self, success: bool, message: str, detector):
        """模型初始化完成处理"""
        # 关闭下载进度对话框
        if hasattr(self, 'download_dialog'):
            self.download_dialog.accept()
            
        if success:
            # 模型加载成功，将检测器传递给视频线程
            self.video_thread.yolo_detector = detector
            
            # 初始化摄像头
            try:
                if self.video_thread.camera_stream:
                    self.video_thread.camera_stream.release()
                    
                self.video_thread.camera_stream = CameraStream()
                
                # 设置初始检测参数
                confidence = self.confidence_slider.value() / 100.0
                iou = self.iou_slider.value() / 100.0
                self.video_thread.update_detection_params(confidence, iou)
                
                # 设置初始识别频率
                fps = self.fps_slider.value()
                self.video_thread.update_fps(fps)
                
                # 开始视频处理
                self.video_thread.start_processing()
                
                # 更新UI状态
                self.start_button.setEnabled(False)
                self.stop_button.setEnabled(True)
                self.screenshot_button.setEnabled(True)
                self.status_bar.showMessage("检测中...")
                self.results_text.clear()
                
                # 更新系统信息
                self.update_system_info()
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"初始化摄像头失败: {str(e)}")
                self.start_button.setEnabled(True)
                self.status_bar.showMessage("摄像头初始化失败")
                
        else:
            # 模型加载失败
            QMessageBox.critical(self, "错误", f"模型初始化失败: {message}")
            self.start_button.setEnabled(True)
            self.status_bar.showMessage("模型初始化失败")
        
    def stop_detection(self):
        """停止检测"""
        self.video_thread.stop_processing()
        
        # 更新UI状态
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.screenshot_button.setEnabled(False)
        self.status_bar.showMessage("已停止")
        self.video_label.setText("检测已停止")
        
    def take_screenshot(self):
        """截图功能"""
        if self.current_frame is not None:
            try:
                import datetime
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, self.current_frame)
                QMessageBox.information(self, "截图", f"截图已保存: {filename}")
                self.status_bar.showMessage(f"截图已保存: {filename}", 3000)
            except Exception as e:
                QMessageBox.warning(self, "错误", f"截图失败: {e}")
        else:
            QMessageBox.information(self, "截图", "请先开始检测")
    
    def on_model_changed(self):
        """模型选择变化事件"""
        current_data = self.model_combo.currentData()
        if current_data:
            # 更新模型信息显示（使用预定义的模型信息）
            try:
                # 选择预定义的模型信息，避免创建临时检测器
                model_info_map = {
                    'yolo11n': {'name': 'YOLO11 Nano', 'description': '最轻量级的YOLO11模型，适合实时推理', 'size': '~6MB'}
                }
                
                if current_data in model_info_map:
                    model_info = model_info_map[current_data]
                    info_text = f"模型: {model_info['name']}\n"
                    info_text += f"描述: {model_info['description']}\n"
                    info_text += f"大小: {model_info['size']}"
                    self.model_info_label.setText(info_text)
                else:
                    # 对于自定义模型，显示基本信息
                    self.model_info_label.setText(f"模型: {current_data}\n类型: 自定义模型")
                    
            except Exception as e:
                self.model_info_label.setText(f"获取模型信息失败: {e}")
    
    def switch_model(self):
        """切换模型"""
        current_data = self.model_combo.currentData()
        if current_data:
            if self.video_thread.is_running:
                # 如果正在运行，在线程中切换
                self.video_thread.switch_model(current_data)
                self.status_bar.showMessage(f"正在切换模型到: {current_data}...")
            else:
                # 如果没有运行，就显示信息
                QMessageBox.information(self, "模型切换", 
                                       f"将在下次开始检测时使用模型: {current_data}")
    
    def on_model_switch_result(self, success: bool, message: str):
        """模型切换结果处理"""
        if success:
            self.status_bar.showMessage(message, 3000)
            # 更新系统信息
            self.update_system_info()
        else:
            QMessageBox.warning(self, "模型切换失败", message)
            self.status_bar.showMessage("模型切换失败")
    
    def on_confidence_changed(self, value):
        """置信度阈值变化事件"""
        confidence = value / 100.0
        self.confidence_label.setText(f"{confidence:.2f}")
        
        # 实时更新检测参数
        if self.video_thread.is_running:
            iou = self.iou_slider.value() / 100.0
            self.video_thread.update_detection_params(confidence, iou)
    
    def on_iou_changed(self, value):
        """IoU阈值变化事件"""
        iou = value / 100.0
        self.iou_label.setText(f"{iou:.2f}")
        
        # 实时更新检测参数
        if self.video_thread.is_running:
            confidence = self.confidence_slider.value() / 100.0
            self.video_thread.update_detection_params(confidence, iou)
    
    def on_fps_changed(self, value):
        """识别频率变化事件"""
        self.fps_label.setText(f"{value} FPS")
        
        # 实时更新识别频率
        if self.video_thread.is_running:
            self.video_thread.update_fps(value)
    
    def upload_model(self):
        """上传模型文件"""
        # 打开文件选择对话框
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "YOLO模型文件 (*.pt *.onnx *.tflite *.engine);;All Files (*)"
        )
        
        if file_path:
            # 显示模型上传对话框
            dialog = ModelUploadDialog(file_path, self.model_manager, self)
            if dialog.exec_() == QDialog.Accepted:
                # 上传成功，刷新模型列表
                self.refresh_model_list()
                self.refresh_custom_models_list()
                QMessageBox.information(self, "成功", "模型上传成功！")
                # 自动选中新上传的模型
                if hasattr(dialog, 'uploaded_model_key') and dialog.uploaded_model_key:
                    for i in range(self.model_combo.count()):
                        if self.model_combo.itemData(i) == dialog.uploaded_model_key:
                            self.model_combo.setCurrentIndex(i)
                            break
    
    def manage_custom_models(self):
        """管理自定义模型"""
        dialog = CustomModelManagerDialog(self.model_manager, self)
        if dialog.exec_() == QDialog.Accepted:
            # 刷新模型列表
            self.refresh_model_list()
            self.refresh_custom_models_list()
    
    def refresh_model_list(self):
        """刷新模型列表"""
        try:
            # 保存当前选中的模型
            current_selection = self.model_combo.currentData()
            
            # 使用静态模型列表，避免创建临时检测器
            default_models = {
                "yolo11n": {"name": "YOLO11 Nano", "size": "~6MB"}
            }
            
            # 获取自定义模型列表
            try:
                custom_models = self.model_manager.get_custom_models()
                available_models = default_models.copy()
                
                # 添加自定义模型
                for model in custom_models:
                    available_models[model['key']] = {
                        'name': model['name'],
                        'size': model.get('size', 'Unknown'),
                        'custom': True
                    }
            except Exception as e:
                logger.warning(f"获取自定义模型失败: {e}")
                available_models = default_models
            
            # 清空并重新填充
            self.model_combo.clear()
            for key, config in available_models.items():
                if config.get('custom', False):
                    display_name = f"[自定义] {config['name']} ({config.get('size', 'Unknown')})"
                else:
                    display_name = f"{config['name']} ({config.get('size', 'Unknown')})"
                self.model_combo.addItem(display_name, key)
                
            # 恢复之前的选中项
            if current_selection:
                for i in range(self.model_combo.count()):
                    if self.model_combo.itemData(i) == current_selection:
                        self.model_combo.setCurrentIndex(i)
                        break
            
            self.status_bar.showMessage("模型列表已刷新", 2000)
            
        except Exception as e:
            QMessageBox.warning(self, "错误", f"刷新模型列表失败: {e}")
    
    def refresh_custom_models_list(self):
        """刷新自定义模型列表"""
        try:
            self.custom_models_list.clear()
            custom_models = self.model_manager.get_custom_models()
            
            for model in custom_models:
                item_text = f"{model['name']} ({model['size']})"
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, model['key'])
                self.custom_models_list.addItem(item)
                
        except Exception as e:
            logger.error(f"刷新自定义模型列表失败: {e}")
        
    def update_video_display(self, frame, detections):
        """更新视频显示"""
        # 保存当前帧用于截图
        self.current_frame = frame.copy()
        
        # 将OpenCV帧转换为QImage
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        
        # 缩放图像以适应显示区域
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled_pixmap)
        
        # 更新检测结果
        self.update_detection_results(detections)
        
    def update_detection_results(self, detections):
        """更新检测结果显示"""
        if not detections:
            self.results_text.setPlainText("未检测到物体")
            return
            
        results_text = f"检测到 {len(detections)} 个物体:\n\n"
        for i, detection in enumerate(detections):
            class_name = detection.get('class', '未知')
            confidence = detection.get('confidence', 0)
            results_text += f"{i+1}. {class_name} (置信度: {confidence:.2f})\n"
            
        self.results_text.setPlainText(results_text)
        
    def closeEvent(self, event):
        """窗口关闭事件"""
        if self.video_thread.is_running:
            self.stop_detection()
        
        # 确保清理所有资源
        self.video_thread.cleanup()
        event.accept()


class ModelUploadDialog(QDialog):
    """模型上传对话框"""
    
    def __init__(self, file_path: str, model_manager: ModelManager, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.model_manager = model_manager
        self.uploaded_model_key = None  # 保存上传成功的模型键名
        self.setup_ui()
        self.validate_file()
    
    def setup_ui(self):
        """设置对话框界面"""
        self.setWindowTitle("上传YOLO模型")
        self.setFixedSize(500, 400)
        
        layout = QVBoxLayout(self)
        
        # 文件信息区域
        file_group = QGroupBox("文件信息")
        file_layout = QGridLayout(file_group)
        
        file_layout.addWidget(QLabel("文件路径:"), 0, 0)
        self.file_path_label = QLabel(self.file_path)
        self.file_path_label.setWordWrap(True)
        file_layout.addWidget(self.file_path_label, 0, 1)
        
        file_layout.addWidget(QLabel("文件大小:"), 1, 0)
        self.file_size_label = QLabel("检测中...")
        file_layout.addWidget(self.file_size_label, 1, 1)
        
        file_layout.addWidget(QLabel("文件格式:"), 2, 0)
        self.file_format_label = QLabel("检测中...")
        file_layout.addWidget(self.file_format_label, 2, 1)
        
        layout.addWidget(file_group)
        
        # 模型信息输入区域
        model_group = QGroupBox("模型信息")
        model_layout = QGridLayout(model_group)
        
        model_layout.addWidget(QLabel("模型名称:"), 0, 0)
        self.model_name_edit = QLineEdit()
        self.model_name_edit.setPlaceholderText("请输入模型名称（可选）")
        model_layout.addWidget(self.model_name_edit, 0, 1)
        
        model_layout.addWidget(QLabel("模型描述:"), 1, 0)
        self.model_desc_edit = QLineEdit()
        self.model_desc_edit.setPlaceholderText("请输入模型描述（可选）")
        model_layout.addWidget(self.model_desc_edit, 1, 1)
        
        layout.addWidget(model_group)
        
        # 验证结果区域
        validation_group = QGroupBox("验证结果")
        validation_layout = QVBoxLayout(validation_group)
        
        self.validation_label = QLabel("正在验证文件...")
        self.validation_label.setWordWrap(True)
        validation_layout.addWidget(self.validation_label)
        
        layout.addWidget(validation_group)
        
        # 按钮区域
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_button = button_box.button(QDialogButtonBox.Ok)
        self.ok_button.setText("上传")
        self.ok_button.setEnabled(False)
        button_box.button(QDialogButtonBox.Cancel).setText("取消")
        
        button_box.accepted.connect(self.upload_model)
        button_box.rejected.connect(self.reject)
        
        layout.addWidget(button_box)
    
    def validate_file(self):
        """验证文件"""
        try:
            validation = self.model_manager.validate_model_file(self.file_path)
            
            if validation['valid']:
                file_info = validation['file_info']
                
                # 更新文件信息
                self.file_size_label.setText(f"{file_info['size_mb']} MB")
                self.file_format_label.setText(file_info['format'])
                
                # 设置默认模型名称
                if file_info['inferred_type']:
                    self.model_name_edit.setText(file_info['inferred_type'])
                
                self.validation_label.setText("✓ 文件验证通过，可以上传")
                self.validation_label.setStyleSheet("color: green;")
                self.ok_button.setEnabled(True)
                
            else:
                self.validation_label.setText(f"✗ 文件验证失败: {validation['error']}")
                self.validation_label.setStyleSheet("color: red;")
                self.ok_button.setEnabled(False)
                
        except Exception as e:
            self.validation_label.setText(f"✗ 验证过程出错: {str(e)}")
            self.validation_label.setStyleSheet("color: red;")
            self.ok_button.setEnabled(False)
    
    def upload_model(self):
        """上传模型"""
        try:
            model_name = self.model_name_edit.text().strip()
            model_desc = self.model_desc_edit.text().strip()
            
            result = self.model_manager.upload_model(
                self.file_path,
                model_name if model_name else None,
                model_desc if model_desc else None
            )
            
            if result['success']:
                self.uploaded_model_key = result['model_key']  # 保存模型键名
                self.accept()
            else:
                QMessageBox.warning(self, "上传失败", result['message'])
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"上传模型时出错: {str(e)}")


class CustomModelManagerDialog(QDialog):
    """自定义模型管理对话框"""
    
    def __init__(self, model_manager: ModelManager, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.setup_ui()
        self.load_custom_models()
    
    def setup_ui(self):
        """设置对话框界面"""
        self.setWindowTitle("管理自定义模型")
        self.setFixedSize(600, 400)
        
        layout = QVBoxLayout(self)
        
        # 模型列表
        layout.addWidget(QLabel("已上传的自定义模型:"))
        
        self.models_list = QListWidget()
        layout.addWidget(self.models_list)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        
        self.delete_button = QPushButton("删除选中模型")
        self.delete_button.clicked.connect(self.delete_model)
        self.delete_button.setEnabled(False)
        button_layout.addWidget(self.delete_button)
        
        button_layout.addStretch()
        
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        button_layout.addWidget(close_button)
        
        layout.addLayout(button_layout)
        
        # 连接信号
        self.models_list.itemSelectionChanged.connect(self.on_selection_changed)
    
    def load_custom_models(self):
        """加载自定义模型列表"""
        try:
            self.models_list.clear()
            custom_models = self.model_manager.get_custom_models()
            
            for model in custom_models:
                item_text = f"{model['name']}\n"
                item_text += f"大小: {model['size']} | 格式: {model.get('format', 'Unknown')}\n"
                item_text += f"上传时间: {model.get('upload_time', 'Unknown')}"
                
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, model['key'])
                self.models_list.addItem(item)
                
        except Exception as e:
            QMessageBox.warning(self, "错误", f"加载模型列表失败: {str(e)}")
    
    def on_selection_changed(self):
        """选中改变事件"""
        self.delete_button.setEnabled(len(self.models_list.selectedItems()) > 0)
    
    def delete_model(self):
        """删除选中的模型"""
        selected_items = self.models_list.selectedItems()
        if not selected_items:
            return
        
        item = selected_items[0]
        model_key = item.data(Qt.UserRole)
        
        # 确认删除
        reply = QMessageBox.question(
            self, 
            "确认删除", 
            f"确定要删除模型 '{model_key}' 吗？\n\n此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                result = self.model_manager.delete_custom_model(model_key)
                if result['success']:
                    QMessageBox.information(self, "成功", result['message'])
                    self.load_custom_models()  # 重新加载列表
                else:
                    QMessageBox.warning(self, "删除失败", result['message'])
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除模型时出错: {str(e)}")