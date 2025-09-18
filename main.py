#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时物体识别应用程序主入口
基于YOLO11和PyQt5的实时物体检测桌面应用
"""

import sys
import os
from PyQt5.QtWidgets import QApplication

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gui.main_window import MainWindow


def main():
    """
    主函数：初始化应用程序并启动GUI
    """
    # 创建QApplication实例
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("实时物体识别系统")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("YOLO Detection App")
    
    # 创建主窗口
    main_window = MainWindow()
    main_window.show()
    
    # 启动事件循环
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()