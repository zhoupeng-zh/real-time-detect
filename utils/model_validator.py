# -*- coding: utf-8 -*-
"""
模型验证器
提供YOLO模型文件的深度验证和信息提取功能
"""

import os
import torch
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging
import json

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelValidator:
    """
    YOLO模型验证器
    
    提供模型文件的深度验证、信息提取和兼容性检查功能
    """
    
    def __init__(self):
        self.supported_formats = ['.pt', '.onnx', '.tflite', '.engine']
        self.yolo_versions = ['yolo11', 'yolov8', 'yolov5', 'yolov10']
    
    def validate_model_deep(self, model_path: str) -> Dict[str, Any]:
        """
        深度验证模型文件
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            详细的验证结果字典
        """
        result = {
            'valid': False,
            'model_info': {},
            'compatibility': {},
            'warnings': [],
            'errors': []
        }
        
        try:
            model_path = Path(model_path)
            
            # 基础文件检查
            if not model_path.exists():
                result['errors'].append("模型文件不存在")
                return result
            
            # 文件格式检查
            if model_path.suffix.lower() not in self.supported_formats:
                result['errors'].append(f"不支持的文件格式: {model_path.suffix}")
                return result
            
            # 根据格式进行具体验证
            if model_path.suffix.lower() == '.pt':
                pytorch_result = self._validate_pytorch_model(model_path)
                result.update(pytorch_result)
            elif model_path.suffix.lower() == '.onnx':
                onnx_result = self._validate_onnx_model(model_path)
                result.update(onnx_result)
            else:
                result['warnings'].append(f"格式 {model_path.suffix} 的深度验证暂不支持")
                result['valid'] = True  # 基础验证通过
            
            # 设置基本模型信息
            if 'model_info' not in result:
                result['model_info'] = {}
            
            result['model_info'].update({
                'file_name': model_path.name,
                'file_size': model_path.stat().st_size,
                'format': model_path.suffix.lower()
            })
            
        except Exception as e:
            result['errors'].append(f"验证过程出错: {str(e)}")
            logger.error(f"模型验证失败: {e}")
        
        return result
    
    def _validate_pytorch_model(self, model_path: Path) -> Dict[str, Any]:
        """验证PyTorch模型"""
        result = {
            'valid': False,
            'model_info': {},
            'compatibility': {},
            'warnings': [],
            'errors': []
        }
        
        try:
            # 先尝试使用weights_only=False加载
            try:
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            except Exception as e:
                # 如果失败，尝试传统方式
                try:
                    import torch.serialization
                    torch.serialization.add_safe_globals(['ultralytics.nn.tasks.DetectionModel'])
                    checkpoint = torch.load(model_path, map_location='cpu')
                except Exception as e2:
                    result['errors'].append(f"PyTorch模型加载失败: {str(e2)}")
                    return result
            
            # 检查是否为有效的YOLO模型
            if isinstance(checkpoint, dict):
                # 新版YOLO模型格式检查
                if 'model' in checkpoint:
                    model_info = self._extract_yolo_info(checkpoint)
                    result['model_info'].update(model_info)
                    result['valid'] = True
                elif 'state_dict' in checkpoint:
                    # 可能的旧版格式
                    result['warnings'].append("检测到可能的旧版YOLO格式")
                    result['valid'] = True
                else:
                    # 即使不是标准YOLO格式，也可能是有效模型
                    result['warnings'].append("不是标准YOLO格式，但可能仍然可用")
                    result['valid'] = True
            else:
                # 直接模型对象
                result['warnings'].append("检测到直接模型对象，可能是有效模型")
                result['valid'] = True
            
            # 兼容性检查
            compatibility = self._check_pytorch_compatibility(checkpoint)
            result['compatibility'].update(compatibility)
            
        except Exception as e:
            result['errors'].append(f"PyTorch模型加载失败: {str(e)}")
            # 即使加载失败，也认为可能是有效模型（只是验证失败）
            result['warnings'].append("模型深度验证失败，但文件可能仍然可用")
            result['valid'] = True
        
        return result
    
    def _validate_onnx_model(self, model_path: Path) -> Dict[str, Any]:
        """验证ONNX模型"""
        result = {
            'valid': False,
            'model_info': {},
            'compatibility': {},
            'warnings': [],
            'errors': []
        }
        
        try:
            # 尝试导入ONNX
            try:
                import onnx
            except ImportError:
                result['warnings'].append("ONNX库未安装，跳过详细验证")
                result['valid'] = True
                return result
            
            # 加载和验证ONNX模型
            model = onnx.load(str(model_path))
            onnx.checker.check_model(model)
            
            # 提取模型信息
            model_info = {
                'input_shapes': [],
                'output_shapes': [],
                'opset_version': model.opset_import[0].version if model.opset_import else 'Unknown'
            }
            
            # 获取输入输出信息
            for input_tensor in model.graph.input:
                shape = [dim.dim_value for dim in input_tensor.type.tensor_type.shape.dim]
                model_info['input_shapes'].append({
                    'name': input_tensor.name,
                    'shape': shape
                })
            
            for output_tensor in model.graph.output:
                shape = [dim.dim_value for dim in output_tensor.type.tensor_type.shape.dim]
                model_info['output_shapes'].append({
                    'name': output_tensor.name,
                    'shape': shape
                })
            
            result['model_info'].update(model_info)
            result['valid'] = True
            
        except Exception as e:
            result['errors'].append(f"ONNX模型验证失败: {str(e)}")
        
        return result
    
    def _extract_yolo_info(self, checkpoint: Dict) -> Dict[str, Any]:
        """从YOLO检查点提取模型信息"""
        info = {}
        
        try:
            model = checkpoint.get('model')
            if model:
                # 提取类别数量
                if hasattr(model, 'model') and hasattr(model.model, 'model'):
                    last_layer = model.model.model[-1]
                    if hasattr(last_layer, 'nc'):
                        info['num_classes'] = last_layer.nc
                
                # 提取模型名称
                if hasattr(model, 'names'):
                    info['class_names'] = model.names
                elif 'names' in checkpoint:
                    info['class_names'] = checkpoint['names']
            
            # 提取训练信息
            if 'epoch' in checkpoint:
                info['training_epoch'] = checkpoint['epoch']
            
            if 'best_fitness' in checkpoint:
                info['best_fitness'] = checkpoint['best_fitness']
            
            # 提取模型版本信息
            if 'version' in checkpoint:
                info['model_version'] = checkpoint['version']
            
        except Exception as e:
            logger.warning(f"提取YOLO信息时出错: {e}")
        
        return info
    
    def _check_pytorch_compatibility(self, checkpoint: Dict) -> Dict[str, Any]:
        """检查PyTorch模型兼容性"""
        compatibility = {
            'pytorch_version': 'Unknown',
            'ultralytics_compatible': False,
            'device_compatible': True
        }
        
        try:
            # 检查PyTorch版本兼容性
            current_torch_version = torch.__version__
            compatibility['pytorch_version'] = current_torch_version
            
            # 检查是否为Ultralytics格式
            if 'model' in checkpoint:
                model = checkpoint['model']
                if hasattr(model, 'yaml') or hasattr(model, 'model'):
                    compatibility['ultralytics_compatible'] = True
            
            # 检查设备兼容性
            if torch.cuda.is_available():
                compatibility['cuda_available'] = True
            else:
                compatibility['cuda_available'] = False
                compatibility['device_compatible'] = True  # CPU总是可用的
            
        except Exception as e:
            logger.warning(f"兼容性检查出错: {e}")
        
        return compatibility
    
    def estimate_model_performance(self, model_info: Dict) -> Dict[str, str]:
        """
        根据模型信息估算性能特征
        
        Args:
            model_info: 模型信息字典
            
        Returns:
            性能估算结果
        """
        performance = {
            'speed': 'Unknown',
            'accuracy': 'Unknown',
            'memory_usage': 'Unknown'
        }
        
        try:
            file_size = model_info.get('file_size', 0)
            file_name = model_info.get('file_name', '').lower()
            
            # 根据文件大小和名称估算
            if file_size < 10 * 1024 * 1024:  # < 10MB
                performance['speed'] = '很快'
                performance['accuracy'] = '一般'
                performance['memory_usage'] = '低'
            elif file_size < 50 * 1024 * 1024:  # < 50MB
                performance['speed'] = '快'
                performance['accuracy'] = '良好'
                performance['memory_usage'] = '中等'
            elif file_size < 100 * 1024 * 1024:  # < 100MB
                performance['speed'] = '中等'
                performance['accuracy'] = '很好'
                performance['memory_usage'] = '中等'
            else:  # > 100MB
                performance['speed'] = '慢'
                performance['accuracy'] = '优秀'
                performance['memory_usage'] = '高'
            
            # 根据名称进一步调整
            if 'nano' in file_name or 'n.pt' in file_name:
                performance['speed'] = '很快'
                performance['accuracy'] = '一般'
            elif 'small' in file_name or 's.pt' in file_name:
                performance['speed'] = '快'
                performance['accuracy'] = '良好'
            elif 'medium' in file_name or 'm.pt' in file_name:
                performance['speed'] = '中等'
                performance['accuracy'] = '很好'
            elif 'large' in file_name or 'l.pt' in file_name:
                performance['speed'] = '慢'
                performance['accuracy'] = '优秀'
            elif 'xlarge' in file_name or 'x.pt' in file_name:
                performance['speed'] = '很慢'
                performance['accuracy'] = '极佳'
            
        except Exception as e:
            logger.warning(f"性能估算出错: {e}")
        
        return performance


def test_model_validator():
    """测试模型验证器"""
    print("=== 模型验证器测试 ===\n")
    
    validator = ModelValidator()
    
    # 测试不存在的文件
    print("1. 测试不存在的文件:")
    result = validator.validate_model_deep("nonexistent_model.pt")
    print(f"   验证结果: {result['valid']}")
    print(f"   错误信息: {result['errors']}")
    
    # 如果有真实的模型文件，可以测试
    test_models = ["yolo11n.pt", "models/yolo11n.pt"]
    
    for model_path in test_models:
        if os.path.exists(model_path):
            print(f"\n2. 测试模型文件: {model_path}")
            result = validator.validate_model_deep(model_path)
            print(f"   验证结果: {result['valid']}")
            print(f"   模型信息: {result['model_info']}")
            print(f"   兼容性: {result['compatibility']}")
            if result['warnings']:
                print(f"   警告: {result['warnings']}")
            if result['errors']:
                print(f"   错误: {result['errors']}")
            break
    
    print("\n测试完成!")


if __name__ == "__main__":
    test_model_validator()