# -*- coding: utf-8 -*-
"""
GUI主窗口模块
负责创建和管理PyQt5主窗口界面，整合YOLO检测和视频显示功能
"""

import sys
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, 
                             QTextEdit, QGroupBox, QGridLayout,
                             QMessageBox, QStatusBar)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap, QImage, QFont
import cv2
import numpy as np

from yolo_engine.detector import YOLODetector
from video_engine.camera_stream import CameraStream


class VideoProcessingThread(QThread):
    """
    视频处理线程
    在独立线程中处理视频帧，避免阻塞UI
    """
    frame_processed = pyqtSignal(np.ndarray, list)  # 发送处理后的帧和检测结果
    
    def __init__(self):
        super().__init__()
        self.camera_stream = None
        self.yolo_detector = None
        self.is_running = False
    
    def init_components(self):
        """初始化摄像头和YOLO检测器"""
        try:
            self.camera_stream = CameraStream()
            self.yolo_detector = YOLODetector()
            return True
        except Exception as e:
            print(f"初始化组件失败: {e}")
            return False
    
    def run(self):
        """线程主循环"""
        while self.is_running:
            if self.camera_stream and self.yolo_detector:
                frame = self.camera_stream.get_frame()
                if frame is not None:
                    detections = self.yolo_detector.detect(frame)
                    annotated_frame = self.yolo_detector.draw_detections(frame, detections)
                    self.frame_processed.emit(annotated_frame, detections)
            self.msleep(30)  # 控制帧率约30FPS
    
    def start_processing(self):
        """开始处理"""
        self.is_running = True
        self.start()
    
    def stop_processing(self):
        """停止处理"""
        self.is_running = False
        self.wait()


class MainWindow(QMainWindow):
    """
    主窗口类
    负责创建GUI界面，整合视频显示、控制按钮和检测结果显示
    """
    
    def __init__(self):
        super().__init__()
        self.video_thread = VideoProcessingThread()
        self.setup_ui()
        self.connect_signals()
        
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
        
        # 控制按钮
        self.setup_control_buttons(control_layout)
        
        # 检测结果显示
        self.setup_detection_results(control_layout)
        
        # 系统信息显示
        self.setup_system_info(control_layout)
        
        parent_layout.addWidget(control_group, 1)
        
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
        
    def setup_status_bar(self):
        """设置状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")
        
    def connect_signals(self):
        """连接信号和槽"""
        self.video_thread.frame_processed.connect(self.update_video_display)
        
    def start_detection(self):
        """开始检测"""
        if not self.video_thread.init_components():
            QMessageBox.critical(self, "错误", "初始化摄像头或YOLO模型失败！")
            return
            
        self.video_thread.start_processing()
        
        # 更新UI状态
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.screenshot_button.setEnabled(True)
        self.status_bar.showMessage("检测中...")
        self.results_text.clear()
        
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
        # TODO: 实现截图保存功能
        QMessageBox.information(self, "截图", "截图功能待实现")
        
    def update_video_display(self, frame, detections):
        """更新视频显示"""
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
            
        results_text = f"检测到 {len(detections)} 个物体:\\n\\n"
        for i, detection in enumerate(detections):
            class_name = detection.get('class', '未知')
            confidence = detection.get('confidence', 0)
            results_text += f"{i+1}. {class_name} (置信度: {confidence:.2f})\\n"
            
        self.results_text.setPlainText(results_text)
        
    def closeEvent(self, event):
        """窗口关闭事件"""
        if self.video_thread.is_running:
            self.stop_detection()
        event.accept()