# -*- coding: utf-8 -*-
"""
模型文件管理器
负责自定义模型的上传、验证、管理和信息提取
"""

import os
import shutil
import json
import hashlib
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelManager:
    """
    模型文件管理器
    
    负责管理用户上传的自定义模型文件，包括文件验证、信息提取、
    配置更新等功能。
    """
    
    # 支持的模型文件格式
    SUPPORTED_FORMATS = ['.pt', '.onnx', '.tflite', '.engine']
    
    # 模型文件大小限制 (500MB)
    MAX_FILE_SIZE = 500 * 1024 * 1024
    
    def __init__(self, models_dir: str = "models", config_path: str = "config/models.json"):
        """
        初始化模型管理器
        
        Args:
            models_dir: 模型文件存储目录
            config_path: 模型配置文件路径
        """
        self.models_dir = Path(models_dir)
        self.config_path = Path(config_path)
        
        # 创建模型目录
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建自定义模型子目录
        self.custom_models_dir = self.models_dir / "custom"
        self.custom_models_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"模型管理器初始化完成，模型目录: {self.models_dir}")
        
        # 验证和清理无效的自定义模型配置
        self._validate_and_cleanup_models()
    
    def validate_model_file(self, file_path: str) -> Dict[str, any]:
        """
        验证模型文件
        
        Args:
            file_path: 模型文件路径
            
        Returns:
            验证结果字典，包含是否有效、错误信息等
        """
        result = {
            'valid': False,
            'error': None,
            'file_info': {}
        }
        
        try:
            file_path = Path(file_path)
            
            # 检查文件是否存在
            if not file_path.exists():
                result['error'] = "文件不存在"
                return result
            
            # 检查文件扩展名
            if file_path.suffix.lower() not in self.SUPPORTED_FORMATS:
                result['error'] = f"不支持的文件格式。支持的格式: {', '.join(self.SUPPORTED_FORMATS)}"
                return result
            
            # 检查文件大小
            file_size = file_path.stat().st_size
            if file_size > self.MAX_FILE_SIZE:
                result['error'] = f"文件过大。最大支持: {self.MAX_FILE_SIZE / (1024*1024):.0f}MB"
                return result
            
            # 获取文件信息
            file_info = {
                'name': file_path.name,
                'size': file_size,
                'format': file_path.suffix.lower(),
                'size_mb': round(file_size / (1024 * 1024), 2)
            }
            
            # 计算文件哈希值
            file_info['hash'] = self._calculate_file_hash(file_path)
            
            # 尝试从文件名推断模型类型
            file_info['inferred_type'] = self._infer_model_type(file_path.name)
            
            result['valid'] = True
            result['file_info'] = file_info
            
        except Exception as e:
            result['error'] = f"验证文件时出错: {str(e)}"
            logger.error(f"文件验证失败: {e}")
        
        return result
    
    def upload_model(self, source_path: str, model_name: Optional[str] = None, 
                    description: Optional[str] = None) -> Dict[str, any]:
        """
        上传模型文件到管理器
        
        Args:
            source_path: 源文件路径
            model_name: 自定义模型名称
            description: 模型描述
            
        Returns:
            上传结果字典
        """
        result = {
            'success': False,
            'model_key': None,
            'message': '',
            'model_info': {}
        }
        
        try:
            # 验证文件
            validation = self.validate_model_file(source_path)
            if not validation['valid']:
                result['message'] = validation['error']
                return result
            
            file_info = validation['file_info']
            source_path = Path(source_path)
            
            # 生成模型键名和文件名
            if model_name:
                model_key = self._sanitize_model_name(model_name)
            else:
                model_key = self._generate_model_key(source_path.stem)
            
            # 生成目标文件名
            target_filename = f"{model_key}{source_path.suffix}"
            target_path = self.custom_models_dir / target_filename
            
            # 检查是否已存在同名模型
            if target_path.exists():
                # 如果哈希值相同，跳过复制
                existing_hash = self._calculate_file_hash(target_path)
                if existing_hash == file_info['hash']:
                    result['success'] = True
                    result['model_key'] = model_key
                    result['message'] = "模型已存在（文件相同）"
                    return result
                else:
                    # 生成新的唯一文件名
                    counter = 1
                    while target_path.exists():
                        target_filename = f"{model_key}_{counter}{source_path.suffix}"
                        target_path = self.custom_models_dir / target_filename
                        counter += 1
                    model_key = f"{model_key}_{counter-1}"
            
            # 复制文件到目标位置
            shutil.copy2(source_path, target_path)
            logger.info(f"模型文件已复制到: {target_path}")
            
            # 创建模型配置信息
            model_info = {
                'name': model_name or f"自定义模型 {model_key}",
                'file': target_filename,
                'description': description or f"用户上传的{file_info['inferred_type']}模型",
                'size': f"{file_info['size_mb']}MB",
                'format': file_info['format'],
                'upload_time': datetime.now().isoformat(),
                'hash': file_info['hash'],
                'custom': True,
                'source_file': source_path.name
            }
            
            # 更新配置文件
            success = self._update_model_config(model_key, model_info)
            if success:
                result['success'] = True
                result['model_key'] = model_key
                result['model_info'] = model_info
                result['message'] = f"模型 '{model_name or model_key}' 上传成功"
                logger.info(f"模型上传成功: {model_key}")
            else:
                # 如果配置更新失败，删除已复制的文件
                target_path.unlink()
                result['message'] = "模型配置更新失败"
                
        except Exception as e:
            result['message'] = f"上传模型时出错: {str(e)}"
            logger.error(f"模型上传失败: {e}")
        
        return result
    
    def delete_custom_model(self, model_key: str) -> Dict[str, any]:
        """
        删除自定义模型
        
        Args:
            model_key: 模型键名
            
        Returns:
            删除结果字典
        """
        result = {
            'success': False,
            'message': ''
        }
        
        try:
            # 加载当前配置
            config = self._load_config()
            
            # 检查模型是否存在且为自定义模型
            if model_key not in config.get('yolo_models', {}):
                result['message'] = "模型不存在"
                return result
            
            model_info = config['yolo_models'][model_key]
            if not model_info.get('custom', False):
                result['message'] = "不能删除系统预设模型"
                return result
            
            # 删除模型文件
            model_file = self.custom_models_dir / model_info['file']
            if model_file.exists():
                model_file.unlink()
                logger.info(f"删除模型文件: {model_file}")
            
            # 从配置中移除
            del config['yolo_models'][model_key]
            
            # 保存配置
            success = self._save_config(config)
            if success:
                result['success'] = True
                result['message'] = f"模型 '{model_key}' 删除成功"
                logger.info(f"自定义模型删除成功: {model_key}")
            else:
                result['message'] = "更新配置文件失败"
                
        except Exception as e:
            result['message'] = f"删除模型时出错: {str(e)}"
            logger.error(f"删除模型失败: {e}")
        
        return result
    
    def get_custom_models(self) -> List[Dict]:
        """
        获取所有自定义模型列表
        
        Returns:
            自定义模型信息列表
        """
        try:
            config = self._load_config()
            custom_models = []
            
            for key, info in config.get('yolo_models', {}).items():
                if info.get('custom', False):
                    model_info = info.copy()
                    model_info['key'] = key
                    custom_models.append(model_info)
            
            return custom_models
            
        except Exception as e:
            logger.error(f"获取自定义模型列表失败: {e}")
            return []
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """计算文件SHA256哈希值"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()[:16]  # 返回前16位
    
    def _infer_model_type(self, filename: str) -> str:
        """从文件名推断模型类型"""
        filename_lower = filename.lower()
        
        if 'yolo11' in filename_lower or 'yolo-v11' in filename_lower:
            return 'YOLO11'
        elif 'yolo' in filename_lower:
            return 'YOLO'
        elif 'detect' in filename_lower:
            return '检测模型'
        elif 'segment' in filename_lower:
            return '分割模型'
        elif 'classify' in filename_lower:
            return '分类模型'
        else:
            return '自定义模型'
    
    def _sanitize_model_name(self, name: str) -> str:
        """清理模型名称，生成有效的键名"""
        # 移除特殊字符，只保留字母、数字、下划线和连字符
        import re
        sanitized = re.sub(r'[^\w\-]', '_', name)
        sanitized = re.sub(r'_+', '_', sanitized)  # 合并多个下划线
        sanitized = sanitized.strip('_')  # 移除首尾下划线
        
        # 确保不为空
        if not sanitized:
            sanitized = 'custom_model'
        
        return sanitized.lower()
    
    def _generate_model_key(self, base_name: str) -> str:
        """生成模型键名"""
        base_key = self._sanitize_model_name(base_name)
        
        # 添加时间戳确保唯一性
        timestamp = datetime.now().strftime("%m%d_%H%M")
        return f"custom_{base_key}_{timestamp}"
    
    def _load_config(self) -> Dict:
        """加载模型配置"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                return {'yolo_models': {}, 'default_model': 'yolo11n'}
        except Exception as e:
            logger.error(f"加载配置失败: {e}")
            return {'yolo_models': {}, 'default_model': 'yolo11n'}
    
    def _save_config(self, config: Dict) -> bool:
        """保存模型配置"""
        try:
            # 确保配置目录存在
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            logger.error(f"保存配置失败: {e}")
            return False
    
    def _update_model_config(self, model_key: str, model_info: Dict) -> bool:
        """更新模型配置"""
        try:
            config = self._load_config()
            config['yolo_models'][model_key] = model_info
            return self._save_config(config)
        except Exception as e:
            logger.error(f"更新模型配置失败: {e}")
            return False


    def _validate_and_cleanup_models(self):
        """验证和清理无效的自定义模型配置"""
        try:
            config = self._load_config()
            if not config or 'yolo_models' not in config:
                return
            
            models_to_remove = []
            
            for model_key, model_info in config['yolo_models'].items():
                # 只检查自定义模型
                if model_info.get('custom', False):
                    model_file = model_info.get('file', '')
                    model_path = self.custom_models_dir / model_file
                    
                    # 检查文件是否存在
                    if not model_path.exists():
                        logger.warning(f"自定义模型文件不存在: {model_path}，将从配置中移除")
                        models_to_remove.append(model_key)
            
            # 移除无效的模型配置
            if models_to_remove:
                for model_key in models_to_remove:
                    del config['yolo_models'][model_key]
                    logger.info(f"已移除无效的模型配置: {model_key}")
                
                # 保存更新后的配置
                self._save_config(config)
                
        except Exception as e:
            logger.error(f"验证和清理模型时出错: {e}")


def test_model_manager():
    """测试模型管理器功能"""
    print("=== 模型管理器测试 ===\n")
    
    # 创建模型管理器
    manager = ModelManager()
    
    # 显示当前自定义模型
    custom_models = manager.get_custom_models()
    print(f"当前自定义模型数量: {len(custom_models)}")
    
    for model in custom_models:
        print(f"  - {model['key']}: {model['name']} ({model['size']})")
    
    print("\n测试完成!")


if __name__ == "__main__":
    test_model_manager()